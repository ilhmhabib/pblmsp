"""
TomatoSim Web Application - FastAPI Server
Model Simulasi Pertanian (PBL MSP - Tanaman Tomat)
Kelompok 4 - Departemen GFM, IPB University
"""

import io
import os
import json
import uvicorn
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, Any, Optional, List
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query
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
BPS_PATH = os.path.join(BASE_DIR, "data_bps_tomat.csv")

# In-memory storage for datasets & last simulation
PRESET_DATASETS = {}
CUSTOM_DATASET = None
LAST_SIMULATION_RESULT = None
LAST_SUMMARY = None

def init_datasets():
    """Memuat dataset preset dengan pencarian nama sheet yang fleksibel."""
    global PRESET_DATASETS
    if not os.path.exists(EXCEL_PATH):
        print("Dataset preset tidak ditemukan:", EXCEL_PATH)
        return
    try:
        xls = pd.ExcelFile(EXCEL_PATH)
        for lokasi in ("bogor", "garut"):
            sheet = next((sh for sh in xls.sheet_names if lokasi in sh.lower()), None)
            if sheet:
                frame, _ = ms.siapkan_data(EXCEL_PATH, sheet_name=sheet)
                PRESET_DATASETS[lokasi] = frame
                print(f"Preset {lokasi}: {len(frame)} hari dari sheet {sheet}.")
    except Exception as exc:
        print("Peringatan saat inisialisasi data:", exc)

init_datasets()


class SimulationRequest(BaseModel):
    source: str = "garut"
    tgl_tanam: str = "2016-04-01"
    psuhu: float = 0.0
    prh: float = 0.0
    pch: float = 0.0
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
        return f.read()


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
            raise HTTPException(status_code=400, detail="Dataset custom tidak tersedia. Unggah ulang dataset iklim.")
    elif req.source == "bogor":
        df_cuaca = PRESET_DATASETS.get("bogor")
    else:
        df_cuaca = PRESET_DATASETS.get("garut")

    if df_cuaca is None:
        raise HTTPException(status_code=500, detail="Dataset cuaca tidak tersedia.")

    # Atur parameter
    user_params = dict(req.params or {})
    # Gunakan koordinat lokasi sebagai default; parameter eksplisit pengguna tetap dihormati.
    location_defaults = {
        "bogor": {"Alt": 260.0, "Lat": -6.700014},
        "garut": {"Alt": 717.0, "Lat": -7.389500},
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
            pch=req.pch
        )

        # Baseline komparasi jika ada skenario perubahan iklim
        baseline_summary = None
        baseline_daily = None
        if req.psuhu != 0.0 or req.prh != 0.0 or req.pch != 0.0:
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
    filename = file.filename.lower()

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

    records = clean_df.assign(tgl=clean_df["tgl"].dt.strftime("%Y-%m-%d")).to_dict(orient="records")
    return {
        "status": "success",
        "filename": file.filename,
        "rows": len(clean_df),
        "date_min": date_min,
        "date_max": date_max,
        "imputed": imputed_info,
        "climate_data": records
    }


def _validation_from_frames(climate_by_location, base_params=None):
    """Bandingkan simulasi dan BPS dengan parameter aktif serta koordinat tiap lokasi."""
    if not os.path.exists(BPS_PATH):
        raise HTTPException(status_code=500, detail="File data BPS tidak ditemukan.")
    bps = pd.read_csv(BPS_PATH)
    validation_rows = []
    metrics = []

    for lokasi in ("Bogor", "Garut"):
        iklim = climate_by_location.get(lokasi.lower())
        if iklim is None:
            continue
        for tahun in (2022, 2023, 2024):
            actual_row = bps[(bps["Lokasi"] == lokasi) & (bps["Tahun"] == tahun)]
            if actual_row.empty:
                continue
            try:
                params = dict(base_params or {})
                location_defaults = {
                    "Bogor": {"Alt": 260.0, "Lat": -6.700014},
                    "Garut": {"Alt": 717.0, "Lat": -7.389500},
                }
                # Validasi selalu memakai geografi lokasi yang benar.
                params.update(location_defaults[lokasi])
                _, summary = ms.simulasi_tomat(
                    P=params, df_cuaca=iklim, tgl_tanam=f"{tahun}-04-01",
                    ps=0.0, prh=0.0, pch=0.0
                )
                validation_rows.append({
                    "lokasi": lokasi, "tahun": tahun,
                    "tanggal_tanam": f"{tahun}-04-01",
                    "hst_panen": summary["hst_panen"],
                    "aktual_ton_ha": float(actual_row.iloc[0]["Produktivitas_BPS_ton_ha"]),
                    "simulasi_ton_ha": float(summary["prod_buah_ton_ha"])
                })
            except Exception as exc:
                validation_rows.append({"lokasi": lokasi, "tahun": tahun, "error": str(exc)})

    for lokasi in ("Bogor", "Garut"):
        rows = [r for r in validation_rows if r.get("lokasi") == lokasi and "error" not in r]
        if len(rows) >= 2:
            actual = np.asarray([r["aktual_ton_ha"] for r in rows], dtype=float)
            predicted = np.asarray([r["simulasi_ton_ha"] for r in rows], dtype=float)
            ss_res = float(np.sum((actual - predicted) ** 2))
            ss_tot = float(np.sum((actual - np.mean(actual)) ** 2))
            corr = float(np.corrcoef(actual, predicted)[0, 1]) if np.std(actual) > 0 and np.std(predicted) > 0 else None
            metrics.append({
                "lokasi": lokasi, "n": len(rows),
                "r2": (1.0 - ss_res / ss_tot) if ss_tot > 0 else None,
                "korelasi": corr,
                "rmse_ton_ha": float(np.sqrt(np.mean((actual - predicted) ** 2))),
                "mae_ton_ha": float(np.mean(np.abs(actual - predicted))),
                "bias_ton_ha": float(np.mean(predicted - actual)),
                "status_r2": ("dapat dihitung" if ss_tot > 0 else "tidak terdefinisi: variasi aktual nol")
            })

    return {
        "validation": validation_rows,
        "metrics": metrics,
        "method_note": "R² dihitung sebagai 1 − SSE/SST (koefisien determinasi); nilainya dapat negatif jika simulasi lebih buruk daripada prediksi rata-rata data aktual. Korelasi Pearson ditampilkan terpisah untuk membaca arah pola. Periode validasi 2022–2024 (n=3 per lokasi), tanam 1 April, parameter manual; hasil bukan bukti kalibrasi otomatis."
    }


@app.get("/api/validation")
async def get_validation_data():
    """Validasi cepat berbasis preset; untuk hasil setara notebook unggah dua data iklim pada tab validasi."""
    return _validation_from_frames(PRESET_DATASETS)


@app.post("/api/validation")
async def validate_uploaded_climate(
    bogor_file: UploadFile = File(...),
    garut_file: UploadFile = File(...),
    params_json: str = Form("{}")
):
    """Validasi dengan file iklim Bogor dan Garut yang dipakai pada notebook."""
    try:
        validation_params = json.loads(params_json or "{}")
        if not isinstance(validation_params, dict):
            raise ValueError("Parameter validasi harus berupa objek JSON.")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Parameter validasi tidak valid: {exc}")
    frames = {}
    for lokasi, upload in (("bogor", bogor_file), ("garut", garut_file)):
        contents = await upload.read()
        filename = (upload.filename or "").lower()
        try:
            if filename.endswith((".xlsx", ".xls")):
                raw = pd.read_excel(io.BytesIO(contents))
            elif filename.endswith(".csv"):
                raw = pd.read_csv(io.BytesIO(contents))
            else:
                raise ValueError("Format file harus Excel atau CSV.")
            frames[lokasi], _ = ms.siapkan_data(raw)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"File iklim {lokasi.title()} tidak valid: {exc}")
    return _validation_from_frames(frames, validation_params)


@app.post("/api/export/excel")
async def export_excel(req: ExportRequest):
    """Ekspor data yang dikirim browser; tidak bergantung pada memori serverless."""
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
async def export_csv(req: ExportRequest):
    """Ekspor CSV dari hasil yang dikirim browser."""
    csv_data = pd.DataFrame(req.daily).to_csv(index=False)
    filename = f"simulasi_tomat_harian_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    return StreamingResponse(
        io.StringIO(csv_data),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )


if __name__ == "__main__":
    print("[TomatoSim] Menjalankan Server di http://127.0.0.1:8000 ...")
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
