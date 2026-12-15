import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import model_simulasi as ms


def weather_frame(days=220):
    dates = pd.date_range("2022-04-01", periods=days, freq="D")
    return pd.DataFrame({
        "tgl": dates,
        "suhu": np.full(days, 25.0),
        "rh": np.full(days, 75.0),
        "ch": np.where(np.arange(days) % 7 == 0, 12.0, 1.0),
        "Rs": np.full(days, 18.0),
        "angin": np.full(days, 2.0),
    })


def test_default_parameters_match_colab_reference():
    p = ms.DEFAULT_PARAMS
    assert p["k"] == 0.75
    assert p["sla"] == 223.61
    assert p["rue"] == 0.80
    assert p["km"] == 0.005
    assert p["LAI_awal"] == 5.21
    assert p["KATawal"] == 0.50
    assert p["KL"] == 0.5662
    assert p["TLP"] == 0.4267
    assert len(p["kc_fase"]) == 5
    assert len(p["partisi"]) == 5


def test_simulation_reaches_fifth_phase_and_fresh_dry_conversion():
    daily, summary = ms.simulasi_tomat(
        P={},
        df_cuaca=weather_frame(),
        tgl_tanam="2022-04-01",
    )
    assert "Fase-5" in set(daily["Fase"])
    assert daily["Fase"].iloc[-1] == "Fase-5"
    assert summary["prod_buah_ton_ha"] >= summary["prod_buah_tonBK_ha"]
    assert np.isclose(
        summary["prod_buah_ton_ha"] * 0.06,
        summary["prod_buah_tonBK_ha"],
        rtol=1e-4,
        atol=5e-4,
    )
    assert (daily[["Daun", "Batang", "Akar", "Buah"]] >= 0).all().all()


def test_data_cleaning_drops_incomplete_rows_like_colab():
    frame = weather_frame(10)
    frame.loc[2, "ch"] = np.nan
    cleaned, info = ms.siapkan_data(frame)
    assert len(cleaned) == 9
    assert info["baris_dihapus"] == 1



def test_climate_validation_rejects_out_of_range_humidity():
    frame = weather_frame(5)
    frame.loc[1, "rh"] = 120.0
    try:
        ms.siapkan_data(frame)
    except ValueError as exc:
        assert "rh" in str(exc).lower()
    else:
        raise AssertionError("RH di luar 0–100 harus ditolak")


def test_climate_parser_does_not_guess_columns_in_wide_file():
    frame = weather_frame(5)
    frame.columns = ["kolom_" + str(i) for i in range(frame.shape[1])]
    frame.insert(0, "nomor", np.arange(5))
    try:
        ms.siapkan_data(frame)
    except ValueError as exc:
        assert "Kolom iklim tidak teridentifikasi" in str(exc)
    else:
        raise AssertionError("File dengan kolom tambahan dan header tak cocok tidak boleh ditebak")


def test_invalid_soil_parameters_are_rejected():
    frame = weather_frame()
    try:
        ms.simulasi_tomat(
            P={"KL": 0.40, "TLP": 0.4267},
            df_cuaca=frame,
            tgl_tanam="2022-04-01",
        )
    except ValueError as exc:
        assert "TLP < KL" in str(exc)
    else:
        raise AssertionError("KL harus lebih besar daripada TLP")
