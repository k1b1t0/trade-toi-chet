"""
bo kiem thu hop dong du lieu (data contract tests) cho 3 file mock dau ra tang 4 (backtesting).
dam bao khop 100% schema trong docs/architecture/API_CONTRACTS.md (muc 5).
"""

from pathlib import Path

import pandas as pd

from scripts.generate_mock_data import build_all
from src.backtesting.constants import (
    BACKTEST_SUMMARY_COLS,
    EQUITY_CURVE_COLS,
    STRATEGY_NAMES,
    THRESHOLD_GRID,
    THRESHOLD_TUNING_COLS,
)
from src.config import DATA_RAW_DIR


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
