"""
bo kiem thu hop dong du lieu (data contract tests) cho du lieu mau cua phan he 05.
dam bao 9 file mock khop 100% schema trong docs/architecture/api_contracts.md.
"""

from pathlib import Path

import pandas as pd
import pytest

from scripts.generate_mock_data import build_all
from scripts.mock_features import build_mock_features
from src.backtesting.constants import (
    BACKTEST_SUMMARY_COLS,
    EQUITY_CURVE_COLS,
    STRATEGY_NAMES,
    THRESHOLD_GRID,
    THRESHOLD_TUNING_COLS,
)
from src.config import DATA_RAW_DIR, VN30_TICKERS
from src.modeling.constants import FEATURE_COLS
from src.modeling.exporter import BENCHMARK_COLS

CLUSTER_SCHEMA_COLS: list[str] = [
    "ticker", "sector", "mean_annual_return", "annual_volatility",
    "sharpe_hist", "pca_1", "pca_2", "cluster_id", "cluster_name",
]
PAGERANK_SCHEMA_COLS: list[str] = [
    "ticker", "sector", "pagerank_score", "degree_centrality", "connected_peers",
]


def test_mock_features_contract(tmp_path: Path) -> None:
    """features_all.parquet gia lap phai khop 100% schema muc 3.1 api_contracts."""
    features = build_mock_features(DATA_RAW_DIR, tmp_path)

    assert features["ticker"].isin(VN30_TICKERS).all()
    assert not features.duplicated(["ticker", "date"]).any()
    assert pd.api.types.is_datetime64_ns_dtype(features["date"])
    assert str(features["month"].dtype) == "int32"
    assert str(features["quarter"].dtype) == "int32"
    assert str(features["news_count"].dtype) == "int64"

    splits = features["split"].value_counts().to_dict()
    assert set(splits) == {"train", "validation", "test", "live"}
    assert splits["live"] == 10 * len(VN30_TICKERS)

    live = features[features["split"] == "live"]
    target_cols = ["target_return_10d", "target_class", "max_high_next_10d", "min_low_next_10d"]
    assert live[target_cols].isna().all().all()

    non_live = features[features["split"] != "live"]
    assert non_live["target_class"].isin([0.0, 1.0]).all()
    assert non_live["target_return_10d"].notna().all()
    assert non_live["max_high_next_10d"].notna().all()


def test_mock_graph_outputs_contract(tmp_path: Path) -> None:
    """clusters_pca.csv va graph_pagerank.csv khop schema muc 3.2-3.3, dung 30 ma."""
    from scripts.mock_graph_outputs import build_mock_graph_outputs

    features = build_mock_features(DATA_RAW_DIR, tmp_path)
    build_mock_graph_outputs(features, tmp_path)

    clusters = pd.read_csv(tmp_path / "clusters_pca.csv")
    assert clusters.columns.tolist() == CLUSTER_SCHEMA_COLS
    assert len(clusters) == len(VN30_TICKERS)
    assert set(clusters["cluster_id"]) == {0, 1, 2, 3}
    assert clusters["cluster_name"].notna().all()
    assert clusters["pca_1"].notna().all() and clusters["pca_2"].notna().all()

    pagerank = pd.read_csv(tmp_path / "graph_pagerank.csv")
    assert pagerank.columns.tolist() == PAGERANK_SCHEMA_COLS
    assert len(pagerank) == len(VN30_TICKERS)
    assert (pagerank["pagerank_score"] > 0).all()
    assert pagerank["degree_centrality"].between(0.0, 1.0).all()


def test_mock_model_outputs_contract(tmp_path: Path) -> None:
    """predictions + benchmark + importance khop schema muc 4 cua nguoi c that."""
    from scripts.mock_model_outputs import (
        PRED_PROBA_COLS,
        PREDICTION_SCHEMA_COLS,
        build_mock_model_outputs,
    )

    features = build_mock_features(DATA_RAW_DIR, tmp_path)
    build_mock_model_outputs(features, tmp_path)

    pred = pd.read_parquet(tmp_path / "predictions.parquet")
    assert pred.columns.tolist() == PREDICTION_SCHEMA_COLS
    assert set(pred["split"]) == {"validation", "test", "live"}
    for col in PRED_PROBA_COLS:
        assert pred[col].between(0.0, 1.0).all()

    bench = pd.read_csv(tmp_path / "sota_benchmark.csv")
    assert bench.columns.tolist() == BENCHMARK_COLS
    assert len(bench) == 8
    assert (bench["task_type"] == "Regression").sum() == 3
    assert (bench["task_type"] == "Classification").sum() == 5

    fi = pd.read_csv(tmp_path / "feature_importance.csv")
    assert fi.columns.tolist() == ["feature_name", "importance_rf", "importance_lgbm", "feature_group"]
    assert len(fi) == len(FEATURE_COLS)
    assert fi["importance_rf"].sum() == pytest.approx(1.0, rel=1e-6)


def test_mock_backtest_outputs_contract(tmp_path: Path) -> None:
    """3 file dau ra tang 4 khop schema muc 5 va co quy luat hop ly."""
    paths = build_all(DATA_RAW_DIR, tmp_path)

    tuning = pd.read_csv(paths["threshold_tuning.csv"])
    assert tuning.columns.tolist() == THRESHOLD_TUNING_COLS
    assert len(tuning) == 2 * len(THRESHOLD_GRID)
    assert not tuning.isna().any().any()
    for model_col in ("proba_rf", "proba_lgbm"):
        sub = tuning[tuning["model_col"] == model_col].sort_values("threshold")
        assert sub["total_trades"].is_monotonic_decreasing
        assert sub["precision"].is_monotonic_increasing

    summary = pd.read_csv(paths["backtest_summary.csv"])
    assert summary.columns.tolist() == BACKTEST_SUMMARY_COLS
    assert summary["strategy_id"].tolist() == list(STRATEGY_NAMES)
    sbv_dd = float(summary.loc[summary["strategy_id"] == "sbv_savings", "max_drawdown_pct"].iloc[0])
    assert sbv_dd == 0.0

    equity = pd.read_parquet(paths["equity_curve.parquet"])
    assert equity.columns.tolist() == EQUITY_CURVE_COLS
    assert (equity["best_model_drawdown_pct"] <= 0.0).all()
    assert (equity["vnindex_drawdown_pct"] <= 0.0).all()
    nav_cols = [c for c in EQUITY_CURVE_COLS if c.endswith("_nav")]
    assert (equity[nav_cols] > 0.0).all().all()
