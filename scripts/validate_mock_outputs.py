"""
kiem tra 9 file du lieu mau khop 100% ten cot va so dong toi thieu theo hop dong.
dung chung cho main.py --mode mock va cac thanh vien kiem tra nhanh schema.
"""

from pathlib import Path

import pandas as pd

from scripts.mock_indicators import FEATURES_SCHEMA_COLS
from scripts.mock_model_outputs import PREDICTION_SCHEMA_COLS
from src.backtesting.constants import (
    BACKTEST_SUMMARY_COLS,
    EQUITY_CURVE_COLS,
    THRESHOLD_TUNING_COLS,
)
from src.modeling.exporter import BENCHMARK_COLS

# (ten file, danh sach cot chuan, so dong toi thieu) dung kiem tra hop dong du lieu mau
MOCK_CONTRACTS: dict[str, tuple[list[str], int]] = {
    "features_all.parquet": (FEATURES_SCHEMA_COLS, 1_000),
    "clusters_pca.csv": (
        ["ticker", "sector", "mean_annual_return", "annual_volatility", "sharpe_hist",
         "pca_1", "pca_2", "cluster_id", "cluster_name"], 30,
    ),
    "graph_pagerank.csv": (
        ["ticker", "sector", "pagerank_score", "degree_centrality", "connected_peers"], 30,
    ),
    "predictions.parquet": (PREDICTION_SCHEMA_COLS, 1_000),
    "sota_benchmark.csv": (BENCHMARK_COLS, 8),
    "feature_importance.csv": (
        ["feature_name", "importance_rf", "importance_lgbm", "feature_group"], 30,
    ),
    "threshold_tuning.csv": (THRESHOLD_TUNING_COLS, 20),
    "backtest_summary.csv": (BACKTEST_SUMMARY_COLS, 6),
    "equity_curve.parquet": (EQUITY_CURVE_COLS, 100),
}


def read_frame(path: Path) -> pd.DataFrame:
    """doc file parquet hoac csv theo duoi mo rong."""
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def validate_mock_outputs(processed_dir: Path) -> bool:
    """kiem tra 9 file mau khop ten cot va so dong toi thieu, in ket qua tung file."""
    all_ok = True
    for name, (columns, min_rows) in MOCK_CONTRACTS.items():
        path = processed_dir / name
        try:
            frame = read_frame(path)
            assert frame.columns.tolist() == columns, "column mismatch"
            assert len(frame) >= min_rows, "not enough rows"
        except (AssertionError, FileNotFoundError) as exc:
            all_ok = False
            print(f"  [FAIL] {name}: {exc}")
            continue
        print(f"  [PASS] {name}: {frame.shape[0]} rows x {frame.shape[1]} cols")
    return all_ok
