"""Run python import_colab.py DIRECTORY containing both workbooks and the original ZIP."""
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


def load(folder):
    daily = pd.read_excel(folder / 'LAI_Bobot_Kering_Neraca_Air_Harian_2015_2024.xlsx', sheet_name='Data_Harian')
    evaluation = pd.read_excel(folder / 'Evaluasi_RMSE_NRMSE_Validasi_2022_2024.xlsx', sheet_name=None)
    with zipfile.ZipFile(folder / 'ALL OUTPUT -20261214T131657Z-1-001.zip') as archive:
        name = next(t for t in archive.namelist() if t.endswith('Hasil_Simulasi_Tomat_Bogor_Garut_2015_2024.xlsx'))
        original = pd.read_excel(io.BytesIO(archive.read(name)), sheet_name='Data_Harian')

    names = {'Fase_Tanaman': 'Fase', 'CH_mm': 'CH', 'ETa_mm': 'ETa'}
    for organ in ['Daun', 'Batang', 'Akar', 'Buah', 'Total']:
        names['BK_' + organ + '_g_BK_m2'] = organ
        names[organ + '_tonBK_ha'] = 'Prod' + organ + '_tonBK_ha'
    keys = ['Lokasi', 'Tahun', 'Tanggal', 'HST']
    data = daily.rename(columns=names).set_index(keys).sort_index()
    ref = original.rename(columns={'TahunTanam': 'Tahun'}).set_index(keys).sort_index()
    ref['KAT_persen'] = ref.KAT * 100
    # Only supplement fields when every shared measurement and date matches.
    pd.testing.assert_frame_equal(data, ref[data.columns], check_dtype=False, atol=1e-10, rtol=1e-10)
    data = data.join(ref[['Radiasi', 'Qint', 'ETo', 'ETc', 'Suhu']], validate='one_to_one').reset_index()
    if data.isna().any().any():
        raise ValueError('Missing daily values')
    evaluation['Error_Per_Tahun'].columns = ['site','year','bps','colab','bias','rmse','nrmse']
    evaluation['Ringkasan_Lokasi'].columns = ['site','years','mean','rmse','nrmse','mae','bias']
    report = {}
    for site in ['Garut', 'Bogor']:
        yearly = evaluation['Error_Per_Tahun'].query('site == @site').sort_values('year')
        summary, = evaluation['Ringkasan_Lokasi'].query('site == @site').to_dict('records')
        observed = yearly.bps.to_numpy(dtype=float)
        predicted = yearly.colab.to_numpy(dtype=float)
        residual = predicted - observed
        ss_tot = float(np.sum((observed - observed.mean()) ** 2))
        summary['r2'] = float(1 - np.sum(residual ** 2) / ss_tot) if ss_tot > 0 else None
        summary['pearson_r'] = (
            float(np.corrcoef(predicted, observed)[0, 1])
            if len(observed) >= 2 and np.std(predicted) > 0 and np.std(observed) > 0
            else None
        )
        summary['n'] = int(len(observed))
        report[site] = dict(rows=yearly.to_dict('records'), summary=summary)
        for year in range(2015, 2025):
            season = data.query('Lokasi == @site and Tahun == @year')
            np.testing.assert_array_equal(season.HST, np.arange(1, len(season)+1))
            np.testing.assert_array_equal(season.Tanggal, pd.date_range(f'{year}-04-01', periods=len(season)))
            if year >= 2022:
                np.testing.assert_allclose(season.ProdBuah_tonBK_ha.iloc[-1]/0.06, yearly[yearly.year == year].colab.item())
        errors = yearly.colab - yearly.bps
        rmse = np.sqrt((errors**2).mean())
        np.testing.assert_allclose([rmse, 100*rmse/yearly.bps.mean(), errors.abs().mean(), errors.mean()],
                                   [summary[k] for k in ('rmse','nrmse','mae','bias')])
    return data, report


if __name__ == '__main__':
    data, report = load(Path(sys.argv[1]))
    dest = Path(__file__).parent
    data.to_csv(dest / 'colab_harian.csv', index=False, lineterminator='\n')
    (dest / 'colab_evaluasi.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf8')
    print(len(data), 'rows verified')
