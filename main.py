"""
EEM3146 Elektrik Piyasası Dersi — 2026-2027 Güz Dönemi Ara Sınav Ödevi
Akkuş RES (Ordu) İçin Gün Öncesi Piyasası (GÖP) Tahmin ve Teklif Optimizasyon Sistemi
Hazırlayan: Yusuf Hilmi Özgiray — Bandırma Onyedi Eylül Üniversitesi
"""

import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


def parse_tr_float(series: pd.Series) -> pd.Series:
    if series.dtype == object:
        return (
            series.astype(str)
            .str.replace(".", "", regex=False)
            .str.replace(",", ".", regex=False)
            .replace("-", np.nan)
            .astype(float)
        )
    return series.astype(float)


def load_data():
    """Birleşik EPİAŞ CSV dosyalarını yükler."""
    uretim = pd.read_csv("akkus_res_uretim_2024_2025.csv", parse_dates=["datetime"])
    fiyat = pd.read_csv("epias_2025_ptf_smf_pdf_ndf.csv", parse_dates=["datetime"])
    return uretim, fiyat


def calc_epias_2025(actual, bid, ptf, smf, pdf, ndf, m_kupst=0.17, n_kupst=0.03):
    """2025 yılı EPİAŞ GÖP Geliri, Dengesizlik ve KÜPST (%17 tolerans, %3 ceza) hesabı."""
    actual = np.asarray(actual, dtype=float)
    bid = np.clip(np.asarray(bid, dtype=float), 0.0, 12.0)
    ptf, smf, pdf, ndf = map(lambda x: np.asarray(x, dtype=float), (ptf, smf, pdf, ndf))

    gop_rev = bid * ptf
    imb = actual - bid
    imb_cash = np.where(imb >= 0, imb * pdf, imb * ndf)

    kupsm = np.maximum(0.0, np.abs(actual - bid) - m_kupst * bid)
    kupst = kupsm * np.maximum(ptf, smf) * n_kupst

    net_rev = gop_rev + imb_cash - kupst
    oracle_rev = actual * ptf
    return {
        "Brut_GOP_TL": gop_rev.sum(),
        "Dengesizlik_Nakit_TL": imb_cash.sum(),
        "KUPST_TL": kupst.sum(),
        "Net_Gelir_TL": net_rev.sum(),
        "Ideal_Oracle_TL": oracle_rev.sum(),
        "Toplam_Kayip_TL": (oracle_rev - net_rev).sum(),
        "Verimlilik_%": (net_rev.sum() / oracle_rev.sum()) * 100.0,
        "hourly_net_rev": net_rev,
    }


def build_features(uretim: pd.DataFrame) -> pd.DataFrame:
    """GÖP D-1 12:30 kapanışına uygun veri sızıntısız özellik mühendisliği."""
    full_idx = pd.date_range("2024-01-01 00:00:00", "2025-12-31 23:00:00", freq="h")
    df = uretim.set_index("datetime").reindex(full_idx).rename_axis("datetime").reset_index()
    df["uretim"] = df["uretim"].interpolate(method="linear")

    vals = df["uretim"].values
    n = len(df)
    hours = df["datetime"].dt.hour.values

    # Her saat h için D-1 11:00'de bilinen en güncel üretim (13 + h saat öncesi)
    for k_back, name in [(0, "last_known_0"), (1, "last_known_1"), (2, "last_known_2"),
                         (6, "last_known_6"), (12, "last_known_12"), (24, "last_known_24")]:
        arr = np.full(n, np.nan)
        for i in range(n):
            idx = i - (13 + hours[i] + k_back)
            if idx >= 0:
                arr[i] = vals[idx]
        df[name] = arr

    arr_mean24, arr_std24, arr_mean6 = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    for i in range(n):
        end_idx = i - (13 + hours[i])
        if end_idx >= 24:
            arr_mean24[i] = vals[end_idx-23:end_idx+1].mean()
            arr_std24[i] = vals[end_idx-23:end_idx+1].std()
            arr_mean6[i] = vals[end_idx-5:end_idx+1].mean()
    df["lk_mean_24"] = arr_mean24
    df["lk_std_24"] = arr_std24
    df["lk_mean_6"] = arr_mean6
    df["lk_trend_6"] = df["last_known_0"] - df["last_known_6"]

    df["hour"] = hours
    df["month"] = df["datetime"].dt.month
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["lag_48"] = df["uretim"].shift(48)
    df["lag_72"] = df["uretim"].shift(72)
    df["lag_168"] = df["uretim"].shift(168)
    return df.dropna().reset_index(drop=True)


def walk_forward_predict(df, test_df, feature_cols, loss="squared_error", quantile=None):
    """2025 yılı boyunca aylık genişleyen pencere (walk-forward) ile tahmin üretir."""
    preds = np.zeros(len(test_df))
    for m in range(1, 13):
        cutoff = pd.Timestamp(f"2025-{m:02d}-01 00:00:00")
        tr = df[df["datetime"] < cutoff]
        te_mask = (test_df["datetime"].dt.month == m)
        kwargs = dict(loss=loss, max_iter=250, learning_rate=0.04, max_leaf_nodes=25,
                      min_samples_leaf=30, l2_regularization=2.0, random_state=42)
        if quantile is not None:
            kwargs["quantile"] = quantile
        model = HistGradientBoostingRegressor(**kwargs)
        model.fit(tr[feature_cols], tr["uretim"])
        preds[te_mask] = np.clip(model.predict(test_df.loc[te_mask, feature_cols]), 0.0, 12.0)
    return preds


def main():
    uretim, fiyat = load_data()
    df = build_features(uretim)
    feature_cols = [c for c in df.columns if c not in ["datetime", "uretim"]]
    test_df = df[df["datetime"].dt.year == 2025].copy().merge(fiyat, on="datetime", how="inner")

    strategies = {
        "Referans (48s Persistence)": test_df["lag_48"].clip(0, 12.0),
        "Haftalik Referans (168s)": test_df["lag_168"].clip(0, 12.0),
        "D-1 11:00 Son Bilinen": test_df["last_known_0"].clip(0, 12.0),
        "Yuruyen ML (HGB - L2)": walk_forward_predict(df, test_df, feature_cols, "squared_error"),
        "Onerilen Sistem (Quantile q=0.55)": walk_forward_predict(df, test_df, feature_cols, "quantile", 0.55),
        "Ideal / Kusursuz (Oracle)": test_df["uretim"],
    }

    rows = []
    for name, bids in strategies.items():
        fin = calc_epias_2025(test_df["uretim"], bids, test_df["PTF"], test_df["SMF"], test_df["PDF"], test_df["NDF"])
        rows.append({
            "Strateji": name,
            "MAE (MWh)": round(mean_absolute_error(test_df["uretim"], bids), 3),
            "RMSE (MWh)": round(root_mean_squared_error(test_df["uretim"], bids), 3),
            "KUPST (TL)": round(fin["KUPST_TL"], 2),
            "Net Gelir (TL)": round(fin["Net_Gelir_TL"], 2),
            "Toplam Kayip (TL)": round(fin["Toplam_Kayip_TL"], 2),
            "Verimlilik (%)": round(fin["Verimlilik_%"], 2),
        })

    res_df = pd.DataFrame(rows)
    print(res_df.to_string(index=False))
    res_df.to_csv("2025_sonuc_ozeti.csv", index=False)


if __name__ == "__main__":
    main()
