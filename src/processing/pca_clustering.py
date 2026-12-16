"""
giam chieu pca 2d va phan cum k-means (k=4) cho 30 ma vn30 (bai l4).
chi tinh tren tap lich su split in ('train', 'validation') de chong look-ahead bias.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_SEED, SECTOR_MAP, VN30_TICKERS
from src.processing.constants import (
    CLUSTERS_SCHEMA_COLS,
    EPS,
    N_CLUSTERS,
    TRADING_DAYS_PER_YEAR,
)

logger = logging.getLogger(__name__)

_FEATURE_METRIC_COLS: list[str] = [
    "mean_annual_return",
    "annual_volatility",
    "sharpe_hist",
    "beta_vs_vnindex",
    "avg_ln_volume",
]


def _compute_ticker_stats(hist: pd.DataFrame) -> pd.DataFrame:
    """tinh 5 chi tieu rui ro - loi nhuan - thanh khoan cho tung ma tren du lieu lich su."""
    rows: list[dict[str, object]] = []
    for ticker in VN30_TICKERS:
        sub = hist[hist["ticker"] == ticker]
        if sub.empty:
            continue
        ret = sub["return_1d"].to_numpy(dtype=float)
        vni = sub["vnindex_return_1d"].to_numpy(dtype=float)
        mean_ret = float(np.mean(ret) * TRADING_DAYS_PER_YEAR)
        vol = float(np.std(ret, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)) if len(ret) > 1 else 0.0
        rf_annual = float(sub["sbv_policy_rate"].mean() / 100.0)
        sharpe = (mean_ret - rf_annual) / (vol + EPS)

        vni_var = float(np.var(vni, ddof=1)) if len(vni) > 1 else 0.0
        beta = float(np.cov(ret, vni, ddof=1)[0, 1] / (vni_var + EPS)) if len(ret) > 1 else 1.0
        avg_ln_vol = float(sub["ln_volume"].mean())

        sector = str(sub["sector"].iloc[0]) if "sector" in sub.columns else SECTOR_MAP.get(ticker, "Unknown")
        rows.append(
            {
                "ticker": ticker,
                "sector": sector,
                "mean_annual_return": round(mean_ret, 6),
                "annual_volatility": round(vol, 6),
                "sharpe_hist": round(sharpe, 6),
                "beta_vs_vnindex": round(beta, 6),
                "avg_ln_volume": round(avg_ln_vol, 6),
            }
        )
    return pd.DataFrame(rows)


def _assign_cluster_names(stats: pd.DataFrame) -> pd.Series:
    """dat ten cum co y nghia kinh te theo tam cum (loi nhuan va do bien dong)."""
    centroids = stats.groupby("cluster_id")[["mean_annual_return", "annual_volatility"]].mean()
    # sap xep 4 cum theo ty le loi nhuan giam dan de gan nhan nhat quan
    ordered_ids = centroids.sort_values(
        by=["mean_annual_return", "annual_volatility"], ascending=[False, True]
    ).index.tolist()
    labels = [
        "Cụm Tăng trưởng cao",
        "Cụm Dẫn dắt thanh khoản",
        "Cụm Phòng thủ ổn định",
        "Cụm Biến động & Tích lũy",
    ]
    name_map = {cid: labels[idx] if idx < len(labels) else f"Cụm {cid}" for idx, cid in enumerate(ordered_ids)}
    return stats["cluster_id"].map(name_map).astype(str)


def build_pca_clusters(df_features: pd.DataFrame, processed_dir: Path) -> pd.DataFrame:
    """giam chieu pca 2d va phan cum k-means 4 cum tren split train + validation."""
    hist = df_features[df_features["split"].isin(["train", "validation"])].copy()
    if hist.empty:
        raise ValueError("Historical train/validation rows required for PCA clustering")

    stats = _compute_ticker_stats(hist)
    x_scaled = StandardScaler().fit_transform(stats[_FEATURE_METRIC_COLS].to_numpy(dtype=float))

    pca_coords = PCA(n_components=2, random_state=RANDOM_SEED).fit_transform(x_scaled)
    stats["pca_1"] = np.round(pca_coords[:, 0], 6)
    stats["pca_2"] = np.round(pca_coords[:, 1], 6)

    n_clusters = min(N_CLUSTERS, len(stats))
    kmeans = KMeans(n_clusters=n_clusters, random_state=RANDOM_SEED, n_init=10)
    stats["cluster_id"] = kmeans.fit_predict(x_scaled).astype(int)
    stats["cluster_name"] = _assign_cluster_names(stats)

    out = stats[CLUSTERS_SCHEMA_COLS].sort_values("ticker").reset_index(drop=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(processed_dir / "clusters_pca.csv", index=False)
    logger.info("[PROCESSING] Exported clusters_pca.csv shape=%s", out.shape)
    return out
