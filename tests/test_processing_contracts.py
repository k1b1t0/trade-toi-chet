"""
bo kiem thu hop dong du lieu (data contract tests) cho phan he 02.
kiem tra pca/pagerank khong nhin tap test va 3 file dau ra that khop API_CONTRACTS.md.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import DATA_RAW_DIR, VN30_TICKERS
from src.processing import build_feature_dataset, run_eda_and_graph_analysis
from src.processing.constants import (
    CLUSTERS_SCHEMA_COLS,
    FEATURES_SCHEMA_COLS,
    PAGERANK_SCHEMA_COLS,
    TARGET_COLS,
)
from src.processing.graph_pagerank import build_graph_pagerank
from src.processing.pca_clustering import build_pca_clusters


def test_pca_and_graph_exclude_test_split(tmp_path: Path) -> None:
    """thay doi du lieu split='test' khong duoc lam thay doi clusters_pca va graph_pagerank."""
    dates = pd.bdate_range("2024-11-01", periods=60)
    rows: list[dict[str, object]] = []
    for idx_t, ticker in enumerate(VN30_TICKERS[:6]):
        for i, dt in enumerate(dates):
            split = "train" if i < 20 else ("validation" if i < 40 else "test")
            rows.append({
                "date": dt, "ticker": ticker, "sector": "Banking", "split": split,
                "return_1d": 0.01 * np.sin(i + idx_t * 0.1),
                "vnindex_return_1d": 0.008 * np.sin(i),
                "sbv_policy_rate": 4.5, "ln_volume": 14.0 + idx_t * 0.2,
            })
    df_a = pd.DataFrame(rows)
    df_b = df_a.copy()
    df_b.loc[df_b["split"] == "test", "return_1d"] = -0.14

    c1 = build_pca_clusters(df_a, tmp_path / "a")
    c2 = build_pca_clusters(df_b, tmp_path / "b")
    g1 = build_graph_pagerank(df_a, tmp_path / "a")
    g2 = build_graph_pagerank(df_b, tmp_path / "b")

    pd.testing.assert_frame_equal(c1, c2)
    pd.testing.assert_frame_equal(g1, g2)


def test_processing_real_data_contracts(tmp_path: Path) -> None:
    """chay phan he 02 tren data/raw that va xac thuc 100% schema API_CONTRACTS.md."""
    features = build_feature_dataset(DATA_RAW_DIR, tmp_path)
    run_eda_and_graph_analysis(tmp_path / "features_all.parquet", tmp_path)

    assert features.columns.tolist() == FEATURES_SCHEMA_COLS
    assert set(features["ticker"].unique()) == set(VN30_TICKERS)
    assert set(features["split"].unique()) == {"train", "validation", "test", "live"}
    assert len(features[features["split"] == "live"]) == 10 * len(VN30_TICKERS)
    assert str(features["target_class"].dtype) == "Int32"

    feat_only = [c for c in FEATURES_SCHEMA_COLS if c not in TARGET_COLS]
    assert int(features[feat_only].isna().sum().sum()) == 0
    assert int(features[features["split"] != "live"][TARGET_COLS].isna().sum().sum()) == 0
    assert features[features["split"] == "live"][TARGET_COLS].isna().all().all()

    clusters = pd.read_csv(tmp_path / "clusters_pca.csv")
    assert clusters.columns.tolist() == CLUSTERS_SCHEMA_COLS
    assert len(clusters) == len(VN30_TICKERS)
    assert set(clusters["cluster_id"]) == {0, 1, 2, 3}

    pagerank = pd.read_csv(tmp_path / "graph_pagerank.csv")
    assert pagerank.columns.tolist() == PAGERANK_SCHEMA_COLS
    assert len(pagerank) == len(VN30_TICKERS)
    assert pagerank["pagerank_score"].sum() == pytest.approx(1.0, abs=1e-4)
