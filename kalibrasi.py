"""Reproduksi evaluasi TomatoSim. Jalankan python kalibrasi.py dari direktori proyek."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import model_simulasi as model

DATA = Path(__file__).with_name("DATA IKLIM  2016-2025.xlsx")
# Ringkasan_Simulasi, BuahSegar_ton_ha dari ZIP kelompok, 2022–2024.
COLAB = {
    "Bogor": [26.92603159535458, 25.24664447447233, 25.63489896350974],
    "Garut": [29.35084272945891, 30.43780138956298, 31.11193694545643],
}
SITES = {"Bogor": {"Alt": 260, "Lat": -6.595}, "Garut": {"Alt": 717, "Lat": -7.3895}}
TRAIN = range(2015, 2022)
TEST = range(2022, 2025)


def metrics(predicted, observed):
    predicted = np.asarray(predicted, dtype=float)
    observed = np.asarray(observed, dtype=float)
    if predicted.shape != observed.shape or predicted.size == 0:
        raise ValueError("Prediksi dan observasi harus memiliki ukuran sama dan tidak kosong.")
    if not np.isfinite(predicted).all() or not np.isfinite(observed).all():
        raise ValueError("Metrik tidak dapat dihitung dari nilai non-finite.")
    error = predicted - observed
    rmse = float(np.sqrt(np.mean(error ** 2)))
    ss_tot = float(np.sum((observed - np.mean(observed)) ** 2))
    r2 = float(1 - np.sum(error ** 2) / ss_tot) if ss_tot > 0 else None
    pearson = float(np.corrcoef(predicted, observed)[0, 1]) if (
        predicted.size >= 2 and np.std(predicted) > 0 and np.std(observed) > 0
    ) else None
    return dict(rmse=rmse, nrmse=float(100 * rmse / np.mean(observed)),
                mae=float(np.mean(np.abs(error))), bias=float(np.mean(error)),
                r2=r2, pearson_r=pearson, n=int(predicted.size))


def simulate(weather, site, year, params, month=4):
    daily, summary = model.simulasi_tomat(
        {**SITES[site], **params}, weather[site], f"{year}-{month:02d}-01"
    )
    if daily.ResiduBiomassa_gm2.abs().max() > 1e-5 or daily.ResiduAir_mm.abs().max() > 1e-5:
        raise ValueError(f"Neraca tidak menutup di {site} {year}")
    return daily, summary["buah_segar_ton_ha"]


def annual(weather, site, year, params):
    # Rata-rata empat kohor berdasarkan tahun tanam. Oktober bisa panen tahun berikutnya.
    return np.mean([simulate(weather, site, year, params, month)[1] for month in (1, 4, 7, 10)])


def fit(weather, targets):
    # Satu koefisien gabungan untuk kedua lokasi. Rentang pencarian numerik
    # dinyatakan sesudah Rg dan sebelum Rm, dalam g BK/MJ.
    def score(rate):
        params = {"rue": rate / (1 - model.DEFAULT_PARAMS["kg"])}
        errors = [annual(weather, site, year, params) - targets[site][year]
                  for site in SITES for year in TRAIN]
        return np.mean(np.square(errors))

    best = min(range(50, 111, 10), key=lambda n: score(n / 100))
    best = min(range(best - 6, best + 7, 3), key=lambda n: score(n / 100))
    return min(range(best - 2, best + 3), key=lambda n: score(n / 100)) / 100


def main():
    area = pd.read_excel(DATA, sheet_name="LUAS PANEN ").set_index("Tahun")
    production = pd.read_excel(DATA, sheet_name="PRODUKSI").set_index("Tahun")
    targets = {}
    weather = {}
    for site in SITES:
        hectares = area["Garut( ha)" if site == "Garut" else "Bogor (ha)"]
        targets[site] = production[f"{site} (ton)"] / hectares
        values = targets[site].loc[2015:2024]
        if len(values) != 10 or not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError(f"Produktivitas BPS tidak lengkap di {site}")
        weather[site], _ = model.siapkan_data(str(DATA), sheet_name=f"DATA IKLIM {site.upper()}")

    rate = fit(weather, targets)
    rue = round(rate / (1 - model.DEFAULT_PARAMS["kg"]), 6)
    print("Koefisien setelah Rg", rate, "RUE input", rue, flush=True)
    # Sebelum revisi, pematangan memakai baris partisi pembesaran buah.
    old_partition = model.DEFAULT_PARAMS["partisi"][:4]
    previous = dict(KATawal=0.13, p_deplesi=0, kg=0.70, rue=1.05, LAI_awal=1.2, wbatang_awal=112.2, wakar_awal=9.9,
                    partisi=old_partition + [old_partition[-1]])
    report = {"rue": rue, "sites": {}}
    for site in SITES:
        rows = []
        for year in [*TRAIN, *TEST]:
            old, old_yield = simulate(weather, site, year, previous)
            daily, revised = simulate(weather, site, year, {"rue": rue})
            row = dict(year=year, bps=targets[site][year], old=old_yield, new=revised,
                       annualOld=annual(weather, site, year, previous),
                       annualNew=annual(weather, site, year, {'rue': rue}))
            if year in TEST:
                row["colab"] = COLAB[site][year - 2022]
            rows.append(row)
            if year == 2024:
                for name, frame in [("lama", old), ("baru", daily)]:
                    print(site, name, frame.loc[[62, len(frame)-1], ["HST","LAI","Daun","Batang","Akar","Buah"]].to_dict("records"))
        table = pd.DataFrame(rows)
        results = {}
        for period, subset in [("train", table.iloc[:7]), ("test", table.iloc[7:])]:
            results[period] = {key: metrics(subset[key], subset.bps.to_numpy())
                               for key in ("old", "new", "annualOld", "annualNew", "colab") if subset[key].notna().all()}
        sensitivity = {}
        for key, value in [("k", model.DEFAULT_PARAMS["k"]), ("rue", rue)]:
            for factor, label in [(0.9, "-10%"), (1.1, "+10%")]:
                params = {"rue": rue, key: value * factor}
                yields = [simulate(weather, site, year, params)[1] for year in TEST]
                sensitivity[key + label] = 100 * (np.mean(yields) / table.new.iloc[7:].mean() - 1)
        report["sites"][site] = dict(rows=rows, metrics=results, sensitivity=sensitivity)
        print(site, table.round(3).to_string(index=False), results, sensitivity, flush=True)
    Path(__file__).with_name("kalibrasi.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
