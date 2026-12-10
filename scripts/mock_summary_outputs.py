"""
sinh backtest_summary.csv gia lap: tinh lai chi so 6 chien luoc tu equity curve.
"""

import pandas as pd

from src.backtesting.constants import (
    BACKTEST_SUMMARY_COLS,
    DEFAULT_INITIAL_CAPITAL_VND,
    ROUND_TRIP_COST_RATE,
    STRATEGY_NAMES,
)
from src.backtesting.metrics import (
    build_daily_rf_series,
    compute_cagr_pct,
    compute_drawdown_series,
    compute_sharpe_and_sortino,
)

# (so lenh, win rate %) cho 3 chien luoc model; benchmark khong co lenh
_STRATEGY_TRADES: dict[str, tuple[int, float]] = {
    "rf_rule": (46, 54.8),
    "mlp_sota": (58, 51.6),
    "best_model_top3": (39, 58.9),
}

# anh xa strategy_id -> cot nav trong equity_curve.parquet
_STRATEGY_NAV_COLS: dict[str, str] = {
    "sbv_savings": "sbv_savings_nav",
    "vnindex_bh": "vnindex_nav",
    "equal_weight_vn30": "equal_weight_vn30_nav",
    "rf_rule": "rf_rule_nav",
    "mlp_sota": "mlp_sota_nav",
    "best_model_top3": "best_model_top3_nav",
}


def _summarize_nav(
    nav: pd.Series,
    daily_rf: pd.Series,
    initial_capital_vnd: float,
    total_trades: int,
    win_rate_pct: float,
    total_fees_vnd: float,
) -> dict[str, object]:
    """tinh day du chi so tai chinh tu chuoi nav, dung lai ham metric cua phan he 04."""
    final = float(nav.iloc[-1])
    daily_returns = nav.pct_change().dropna()
    sharpe, sortino = compute_sharpe_and_sortino(
        daily_returns, daily_rf.reindex(daily_returns.index).fillna(0.0)
    )
    return {
        "initial_capital_vnd": float(initial_capital_vnd),
        "final_capital_vnd": round(final, 2),
        "total_return_pct": round((final / initial_capital_vnd - 1.0) * 100.0, 4),
        "cagr_pct": round(compute_cagr_pct(initial_capital_vnd, final, len(nav)), 4),
        "sharpe_ratio": round(float(sharpe), 4),
        "sortino_ratio": round(float(sortino), 4),
        "max_drawdown_pct": round(float(compute_drawdown_series(nav).min()), 4),
        "total_trades": int(total_trades),
        "win_rate_pct": round(float(win_rate_pct), 4),
        "total_fees_and_tax_vnd": round(float(total_fees_vnd), 2),
    }


def build_mock_backtest_summary(
    equity: pd.DataFrame,
    initial_capital_vnd: float = DEFAULT_INITIAL_CAPITAL_VND,
) -> pd.DataFrame:
    """tinh lai bang so sanh 6 chien luoc tu equity curve gia lap."""
    daily_rf = build_daily_rf_series(pd.DatetimeIndex(equity["date"]))
    rows: list[dict[str, object]] = []
    for sid, name in STRATEGY_NAMES.items():
        trades, win_rate, fees = 0, 0.0, 0.0
        if sid in _STRATEGY_TRADES:
            trades, win_rate = _STRATEGY_TRADES[sid]
            fees = trades * (initial_capital_vnd / 10.0) * ROUND_TRIP_COST_RATE
        nav = pd.Series(equity[_STRATEGY_NAV_COLS[sid]].to_numpy(dtype=float))
        metrics = _summarize_nav(nav, daily_rf, initial_capital_vnd, trades, win_rate, fees)
        rows.append({"strategy_id": sid, "strategy_name": name, **metrics})
    return pd.DataFrame(rows, columns=BACKTEST_SUMMARY_COLS)
