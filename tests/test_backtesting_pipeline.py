"""
bo kiem thu tich hop & hop dong du lieu (data contract tests) cho phan he backtesting.
dam bao 3 file dau ra khop 100% schema trong docs/architecture/API_CONTRACTS.md (muc 5).
"""

from pathlib import Path

import pandas as pd

from src.backtesting.constants import (
    BACKTEST_SUMMARY_COLS,
    EQUITY_CURVE_COLS,
    STRATEGY_NAMES,
    THRESHOLD_GRID,
    THRESHOLD_TUNING_COLS,
)
from src.backtesting.pipeline import run_backtest_simulations
from tests.backtest_fixtures import create_synthetic_backtest_inputs


def test_run_backtest_simulations_contract(tmp_path: Path) -> None:
    """kiem tra pipeline chay end-to-end va xuat dung 3 file hop dong API_CONTRACTS.md."""
    pred_path, raw_dir, processed_dir = create_synthetic_backtest_inputs(tmp_path)
    run_backtest_simulations(pred_path, raw_dir, processed_dir)

    tt = pd.read_csv(processed_dir / "threshold_tuning.csv")
    bt = pd.read_csv(processed_dir / "backtest_summary.csv")
    eq = pd.read_parquet(processed_dir / "equity_curve.parquet")

    # 1. hop dong threshold_tuning.csv
    assert tt.columns.tolist() == THRESHOLD_TUNING_COLS
    assert len(tt) == 2 * len(THRESHOLD_GRID)
    assert not tt.isna().any().any()

    # 2. hop dong backtest_summary.csv
    assert bt.columns.tolist() == BACKTEST_SUMMARY_COLS
    assert len(bt) == 6
    assert bt["strategy_id"].tolist() == list(STRATEGY_NAMES.keys())
    assert float(bt.loc[bt["strategy_id"] == "sbv_savings", "max_drawdown_pct"].iloc[0]) == 0.0
    assert not bt.isna().any().any()

    # 3. hop dong equity_curve.parquet
    assert eq.columns.tolist() == EQUITY_CURVE_COLS
    assert len(eq) == 45
    assert pd.api.types.is_datetime64_any_dtype(eq["date"])
    assert (eq["best_model_drawdown_pct"] <= 0.0).all()
    assert (eq["vnindex_drawdown_pct"] <= 0.0).all()
    assert not eq.isna().any().any()
