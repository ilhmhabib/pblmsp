"""
TomatoSim Web Application - FastAPI Server
Model Simulasi Pertanian (PBL MSP - Tanaman Tomat)
Kelompok 4 - Departemen GFM, IPB University
"""

import io
import json
from functools import lru_cache
import os
import uvicorn
import pandas as pd
from datetime import datetime
from typing import Dict, Any, Optional, List
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import model_simulasi as ms

app = FastAPI(title="TomatoSim - Agro-Meteorological Crop Simulation")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXCEL_PATH = os.path.join(BASE_DIR, "DATA IKLIM  2016-2025.xlsx")

COLAB = pd.read_csv(os.path.join(BASE_DIR, "colab_harian.csv"), float_precision="round_trip")
with open(os.path.join(BASE_DIR, "colab_evaluasi.json"), encoding="utf8") as f:
    COLAB_EVALUATION = json.load(f)


def colab_season(site: str, year: int):
    df = COLAB[(COLAB.Lokasi == site.capitalize()) & (COLAB.Tahun == year)].copy()
    if df.empty:
        raise HTTPException(404, "Data Colab hanya tersedia untuk Bogor dan Garut, 2015–2024.")
    df["BuahSegar_ton_ha"] = df.ProdBuah_tonBK_ha / 0.06
    df["WUE_gL"] = df.Total.diff() / df.ETa.where(df.ETa > 0)
    last = df.iloc[-1]
    summary = {
        "hst_panen": int(last.HST), "tanggal_panen": last.Tanggal,
        "buah_segar_ton_ha": float(last.BuahSegar_ton_ha), "fraksi_bk_buah": 0.06,
        "lai_maks": float(df.LAI.max()), "total_eta_mm": float(df.ETa.sum()),
        "total_ch_mm": float(df.CH.sum()), "rata_suhu": float(df.Suhu.mean()),
        "rata_wdf": float(df.WDF.mean()), "rata_wue": float(df.WUE_gL.mean()),
    }
    for organ in ("Daun", "Batang", "Akar", "Buah", "Total"):
        summary[f"prod_{organ.lower()}_ton_ha"] = float(last[f"Prod{organ}_tonBK_ha"])
        summary[f"biomassa_{organ.lower()}_g"] = float(last[organ])
    return df, summary


@app.get("/api/colab/{site}/{year}")
async def get_colab(site: str, year: int):
    df, summary = colab_season(site, year)
    return {"status": "success", "site": site, "year": year, "summary": summary,
            "daily": df.astype(object).where(df.notna(), None).to_dict("list"),
            "baseline_daily": None, "baseline_summary": None}


# In-memory storage for datasets & last simulation
PRESET_DATASETS = {}
CUSTOM_DATASET = None
LAST_SIMULATION_RESULT = None
LAST_SUMMARY = None

def init_datasets():
    """Memuat dataset bawaan Garut dan Bogor ke memory saat aplikasi mulai."""
    global PRESET_DATASETS
    if os.path.exists(EXCEL_PATH):
        try:
            df_garut, _ = ms.siapkan_data(EXCEL_PATH, sheet_name="DATA IKLIM GARUT")
            PRESET_DATASETS["garut"] = df_garut
            df_bogor, _ = ms.siapkan_data(EXCEL_PATH, sheet_name="DATA IKLIM BOGOR")
            PRESET_DATASETS["bogor"] = df_bogor
            print("Berhasil memuat dataset Garut (", len(df_garut), "hari) dan Bogor (", len(df_bogor), "hari).")
        except Exception as e:
            print("Peringatan saat inisialisasi data:", e)

init_datasets()


class SimulationRequest(BaseModel):
    source: str = "garut"
    tgl_tanam: str = "2015-01-01"
    psuhu: float = 0.0
    prh: float = 0.0
    pch: float = 0.0
    pch_pct: Optional[float] = None
    params: Optional[Dict[str, Any]] = None
    climate_data: Optional[List[Dict[str, Any]]] = None


class ExportRequest(BaseModel):
    daily: Dict[str, List[Any]]
    summary: Dict[str, Any]


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    """Melayani antarmuka dashboard utama."""
    html_file = os.path.join(BASE_DIR, "templates", "index.html")
    if not os.path.exists(html_file):
        raise HTTPException(status_code=404, detail="File index.html tidak ditemukan")
    with open(html_file, "r", encoding="utf-8") as f:
        return f.read().replace("{{rue}}", str(ms.DEFAULT_PARAMS["rue"]))


@app.post("/api/simulate")
async def run_simulation_api(req: SimulationRequest):
    """Menjalankan simulasi biofisik model tomat."""
    global LAST_SIMULATION_RESULT, LAST_SUMMARY

    # Pilih sumber dataset
    if req.source == "custom":
        if req.climate_data:
            try:
                df_cuaca, _ = ms.siapkan_data(pd.DataFrame(req.climate_data))
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Dataset iklim tidak valid: {exc}")
        elif CUSTOM_DATASET is not None:
            df_cuaca = CUSTOM_DATASET
        else:
            raise HTTPException(status_code=400, detail="Belum ada dataset custom yang diunggah. Unggah ulang dataset iklim.")
    elif req.source == "bogor":
        df_cuaca = PRESET_DATASETS.get("bogor")
    else:
        df_cuaca = PRESET_DATASETS.get("garut")

    if df_cuaca is None:
        raise HTTPException(status_code=500, detail="Dataset cuaca tidak tersedia.")

    # Atur parameter
    user_params = dict(req.params or {})
    # Isi koordinat lokasi secara independen; jangan biarkan Alt terisi tetapi Lat kosong.
    location_defaults = {
        "bogor": {"Alt": 260.0, "Lat": -6.5950},
        "garut": {"Alt": 717.0, "Lat": -7.3895},
    }
    if req.source in location_defaults:
        for key, value in location_defaults[req.source].items():
            user_params.setdefault(key, value)

    try:
        df_hasil, summary = ms.simulasi_tomat(
            P=user_params,
            df_cuaca=df_cuaca,
            tgl_tanam=req.tgl_tanam,
            ps=req.psuhu,
            prh=req.prh,
            pch=req.pch,
            pch_pct=req.pch_pct
        )

        # Baseline komparasi jika ada skenario perubahan iklim
        baseline_summary = None
        baseline_daily = None
        if req.psuhu != 0.0 or req.prh != 0.0 or (req.pch if req.pch_pct is None else req.pch_pct) != 0.0:
            try:
                df_base, baseline_summary = ms.simulasi_tomat(
                    P=user_params,
                    df_cuaca=df_cuaca,
                    tgl_tanam=req.tgl_tanam,
                    ps=0.0,
                    prh=0.0,
                    pch=0.0
                )
                baseline_daily = {
                    "BuahSegar": df_base["BuahSegar_ton_ha"].tolist(),
                    "HST": df_base["HST"].tolist(),
                    "Buah": [None if pd.isna(x) else x for x in df_base["ProdBuah_tonBK_ha"].tolist()],
                    "Total": [None if pd.isna(x) else x for x in df_base["ProdTotal_tonBK_ha"].tolist()],
                    "LAI": [None if pd.isna(x) else x for x in df_base["LAI"].tolist()],
                    "ETa": [None if pd.isna(x) else x for x in df_base["ETa"].tolist()],
                }
            except Exception:
                baseline_summary = None
                baseline_daily = None

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    LAST_SIMULATION_RESULT = df_hasil
    LAST_SUMMARY = summary

    # Bersihkan NaN agar valid JSON
    clean_dict = {
        col: [None if pd.isna(x) else x for x in df_hasil[col].tolist()]
        for col in df_hasil.columns
    }
    clean_summary = {
        k: (None if pd.isna(v) else v)
        for k, v in summary.items()
    }
    clean_baseline = (
        {k: (None if pd.isna(v) else v) for k, v in baseline_summary.items()}
        if baseline_summary else None
    )

    return {
        "status": "success",
        "summary": clean_summary,
        "baseline_summary": clean_baseline,
        "baseline_daily": baseline_daily,
        "daily": clean_dict
    }


@app.post("/api/upload")
async def upload_custom_dataset(file: UploadFile = File(...)):
    """Menerima unggahan dataset iklim eksternal (1999 s.d. 2020 / bebas)."""
    global CUSTOM_DATASET

    contents = await file.read()
    if len(contents) > 20 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Ukuran file maksimum 20 MB.")
    filename = (file.filename or "").lower()

    try:
        if filename.endswith((".xlsx", ".xls")):
            raw_df = pd.read_excel(io.BytesIO(contents))
        elif filename.endswith(".csv"):
            raw_df = pd.read_csv(io.BytesIO(contents))
        else:
            raise HTTPException(status_code=400, detail="Format harus berupa Excel (.xlsx/.xls) atau CSV (.csv)")

        clean_df, imputed_info = ms.siapkan_data(raw_df)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Gagal memproses file: {str(e)}")

    CUSTOM_DATASET = clean_df

    date_min = clean_df["tgl"].min().strftime("%Y-%m-%d")
    date_max = clean_df["tgl"].max().strftime("%Y-%m-%d")

    return {
        "status": "success",
        "filename": file.filename,
        "rows": len(clean_df),
        "date_min": date_min,
        "date_max": date_max,
        "imputed": imputed_info,
        "climate_data": clean_df.assign(
            tgl=clean_df["tgl"].dt.strftime("%Y-%m-%d")
        ).to_dict(orient="records")
    }


@app.get("/api/validation")
@lru_cache(maxsize=1)
def get_validation_data():
    """Mengambil rentang acuan biomassa dan statistik produksi historis."""
    benchmarks = {}
    historical = []
    if os.path.exists(EXCEL_PATH):
        try:
            biomass = pd.read_excel(EXCEL_PATH, sheet_name="DATA BIOMASSA", usecols=[0, 1])
            for organ, value in biomass.dropna().itertuples(index=False, name=None):
                lower, _, upper = str(value).replace("–", "-").partition("-")
                try:
                    minimum = float(lower.strip().replace(",", "."))
                    maximum = float(upper.strip().replace(",", "."))
                except ValueError:
                    continue
                if 0 <= minimum <= maximum < float("inf"):
                    benchmarks[str(organ).strip()] = {"min": minimum, "max": maximum, "unit": "g"}
        except Exception as e:
            print("Gagal membaca acuan biomassa:", e)

        try:
            df_panen = pd.read_excel(EXCEL_PATH, sheet_name="LUAS PANEN ").dropna(subset=["Tahun"])
            df_prod = pd.read_excel(EXCEL_PATH, sheet_name="PRODUKSI").dropna(subset=["Tahun"])

            merged = pd.merge(df_panen, df_prod, on="Tahun")
            for _, r in merged[merged.Tahun.between(2015, 2024)].sort_values("Tahun").iterrows():
                historical.append({
                    "tahun": int(r["Tahun"]),
                    "garut_ha": float(r.get("Garut( ha)", 0)),
                    "garut_ton": float(r.get("Garut (ton)", 0)),
                    "bogor_ha": float(r.get("Bogor (ha)", 0)),
                    "bogor_ton": float(r.get("Bogor (ton)", 0)),
                })
        except Exception as e:
            print("Gagal membaca data historis:", e)

    return {"benchmarks": benchmarks, "historical": historical,
            "colab": COLAB_EVALUATION, "calibration": ms.CALIBRATION}


def export_data(site, year):
    if site is None and year is None:
        return LAST_SIMULATION_RESULT, LAST_SUMMARY
    if not site or not year:
        raise HTTPException(400, "Pilih lokasi dan tahun Colab.")
    return colab_season(site, year)


@app.post("/api/export/excel")
async def export_excel_payload(req: ExportRequest):
    """Ekspor hasil yang dikirim browser agar tidak bergantung pada memori instance."""
    output = io.BytesIO()
    daily = pd.DataFrame(req.daily)
    summary = pd.DataFrame(list(req.summary.items()), columns=["Parameter", "Nilai"])
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        daily.to_excel(writer, sheet_name="Hasil_Harian_HST", index=False)
        summary.to_excel(writer, sheet_name="Ringkasan_KPI", index=False)
    output.seek(0)
    filename = f"simulasi_tomat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    return StreamingResponse(
        output,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )


@app.post("/api/export/csv")
async def export_csv_payload(req: ExportRequest):
    """Ekspor CSV hasil yang dikirim browser tanpa state server."""
    csv_data = pd.DataFrame(req.daily).to_csv(index=False)
    filename = f"simulasi_tomat_harian_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    return StreamingResponse(
        io.StringIO(csv_data),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )


@app.get("/api/export/excel")
async def export_excel(site: Optional[str] = None, year: Optional[int] = None):
    df, summary = export_data(site, year)
    if df is None:
        raise HTTPException(status_code=400, detail="Belum ada simulasi yang dijalankan.")

    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Hasil_Harian_HST", index=False)
        if summary:
            df_sum = pd.DataFrame(list(summary.items()), columns=["Parameter", "Nilai"])
            df_sum.to_excel(writer, sheet_name="Ringkasan_KPI", index=False)

    output.seek(0)
    filename = f"simulasi_tomat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    return StreamingResponse(
        output,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )


@app.get("/api/export/csv")
async def export_csv(site: Optional[str] = None, year: Optional[int] = None):
    df, summary = export_data(site, year)
    if df is None:
        raise HTTPException(status_code=400, detail="Belum ada simulasi yang dijalankan.")

    csv_data = df.to_csv(index=False)
    filename = f"simulasi_tomat_harian_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    return StreamingResponse(
        io.StringIO(csv_data),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )


if __name__ == "__main__":
    print("[TomatoSim] Menjalankan Server di http://127.0.0.1:8000 ...")
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
