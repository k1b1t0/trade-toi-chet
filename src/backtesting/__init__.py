"""
package mo phong giao dich dinh luong va tinh chinh nguong xac suat (phan he 04).
export cac entrypoint chuan hop dong cho main.py va tab 4 streamlit dashboard.
"""

from src.backtesting.benchmarks import (
    simulate_equal_weight_vn30,
    simulate_sbv_savings,
    simulate_vnindex_buy_hold,
)
from src.backtesting.constants import (
    BACKTEST_SUMMARY_COLS,
    DEFAULT_INITIAL_CAPITAL_VND,
    EQUITY_CURVE_COLS,
    STRATEGY_NAMES,
    THRESHOLD_GRID,
    THRESHOLD_TUNING_COLS,
)
from src.backtesting.engine import simulate_strategy
from src.backtesting.metrics import (
    build_daily_rf_series,
    compute_cagr_pct,
    compute_drawdown_series,
    compute_sharpe_and_sortino,
)
from src.backtesting.pipeline import run_backtest_simulations
from src.backtesting.tuning import (
    purge_validation_tail,
    run_threshold_tuning,
    select_optimal_model_and_threshold,
)

__all__ = [
    "BACKTEST_SUMMARY_COLS",
    "DEFAULT_INITIAL_CAPITAL_VND",
    "EQUITY_CURVE_COLS",
    "STRATEGY_NAMES",
    "THRESHOLD_GRID",
    "THRESHOLD_TUNING_COLS",
    "build_daily_rf_series",
    "compute_cagr_pct",
    "compute_drawdown_series",
    "compute_sharpe_and_sortino",
    "purge_validation_tail",
    "run_backtest_simulations",
    "run_threshold_tuning",
    "select_optimal_model_and_threshold",
    "simulate_equal_weight_vn30",
    "simulate_sbv_savings",
    "simulate_strategy",
    "simulate_vnindex_buy_hold",
]
