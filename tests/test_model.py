from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import model_simulasi as ms


def weather_frame(days=220):
    dates = pd.date_range("2022-04-01", periods=days, freq="D")
    return pd.DataFrame({
        "Tanggal": dates,
        "Suhu (°C)": np.full(days, 25.0),
        "RH (%)": np.full(days, 75.0),
        "Curah Hujan (mm)": np.where(np.arange(days) % 7 == 0, 12.0, 1.0),
        "Radiasi Surya (MJ/m2)": np.full(days, 18.0),
        "Kecepatan Angin (m/s)": np.full(days, 2.0),
    })


def test_climate_aliases_and_missing_rows_are_handled_consistently():
    frame = weather_frame(10)
    frame.loc[2, "RH (%)"] = np.nan
    cleaned, info = ms.siapkan_data(frame)
    assert len(cleaned) == 9
    assert info["baris_dihapus"] == 1
    assert cleaned["rh"].notna().all()


def test_climate_values_outside_physical_check_ranges_are_rejected():
    frame = weather_frame(5)
    frame.loc[1, "RH (%)"] = 120.0
    with pytest.raises(ValueError, match="rh"):
        ms.siapkan_data(frame)


def test_ambiguous_wide_file_is_not_guessed_by_column_position():
    frame = weather_frame(5)
    frame.columns = [f"field_{i}" for i in range(frame.shape[1])]
    frame.insert(0, "row_id", np.arange(5))
    with pytest.raises(ValueError, match="Kolom iklim tidak dapat dikenali"):
        ms.siapkan_data(frame)


def test_invalid_soil_parameters_are_rejected():
    with pytest.raises(ValueError, match="TLP < KL"):
        ms.simulasi_tomat(
            P={"KL": 0.10, "TLP": 0.20},
            df_cuaca=weather_frame(),
            tgl_tanam="2022-04-01",
        )


def test_simulation_closes_water_and_biomass_balances():
    daily, summary = ms.simulasi_tomat(
        P={}, df_cuaca=ms.siapkan_data(weather_frame())[0],
        tgl_tanam="2022-04-01",
    )
    assert daily["HST"].iloc[0] == 1
    assert daily["Fase"].iloc[-1] == "Fase-5"
    assert daily["ResiduAir_mm"].abs().max() < 1e-5
    assert daily["ResiduBiomassa_gm2"].abs().max() < 1e-5
    assert (daily[["Daun", "Batang", "Akar", "Buah"]] >= 0).all().all()
    assert summary["buah_segar_ton_ha"] > 0
    assert daily["Intersepsi"].max() <= 0.2 * 3.0 + 1e-9
