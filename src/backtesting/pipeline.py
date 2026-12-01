"""
dieu phoi toan bo pipeline tang 4 (backtesting & t+3 simulation).
doc predictions.parquet, prices.parquet, macro.parquet va xuat 3 file chuan hop dong.
"""

import logging
from pathlib import Path

import pandas as pd

from src.backtesting.benchmarks import (
    simulate_equal_weight_vn30,
    simulate_sbv_savings,
    simulate_vnindex_buy_hold,
)
from src.backtesting.constants import (
    BACKTEST_SUMMARY_COLS,
    DEFAULT_INITIAL_CAPITAL_VND,
    DEFAULT_MAX_SLOTS,
    DEFAULT_STOP_LOSS,
    DEFAULT_TAKE_PROFIT,
    DEFAULT_TOP_K,
    EQUITY_CURVE_COLS,
    STRATEGY_NAMES,
)
from src.backtesting.engine import simulate_strategy
from src.backtesting.tuning import (
    run_threshold_tuning,
    select_optimal_model_and_threshold,
)

logger = logging.getLogger(__name__)


def _to_summary_row(strategy_id: str, metrics: dict[str, float]) -> dict[str, object]:
    """chuyen dict chi so thanh mot dong chuan schema backtest_summary.csv."""
    return {
        "strategy_id": strategy_id,
        "strategy_name": STRATEGY_NAMES[strategy_id],
        "initial_capital_vnd": float(metrics["initial_capital_vnd"]),
        "final_capital_vnd": float(metrics["final_capital_vnd"]),
        "total_return_pct": float(metrics["total_return_pct"]),
        "cagr_pct": float(metrics["cagr_pct"]),
        "sharpe_ratio": float(metrics["sharpe_ratio"]),
        "sortino_ratio": float(metrics["sortino_ratio"]),
        "max_drawdown_pct": float(metrics["max_drawdown_pct"]),
        "total_trades": int(metrics["total_trades"]),
        "win_rate_pct": float(metrics["win_rate_pct"]),
        "total_fees_and_tax_vnd": float(metrics["total_fees_and_tax_vnd"]),
    }


def run_backtest_simulations(
    predictions_path: Path,
    raw_dir: Path,
    processed_dir: Path,
    initial_capital_vnd: float = DEFAULT_INITIAL_CAPITAL_VND,
) -> None:
    """quet nguong tren validation (da purge), mo phong 6 chien luoc tren test va xuat ket qua."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    df_pred = pd.read_parquet(predictions_path)
    df_prices = pd.read_parquet(raw_dir / "prices.parquet")
    df_macro = pd.read_parquet(raw_dir / "macro.parquet")
    for df in (df_pred, df_prices, df_macro):
        df["date"] = pd.to_datetime(df["date"])

    # buoc 1: quet nguong tren tap validation (da purge 10 phien cuoi)
    tuning_df = run_threshold_tuning(
        df_pred, df_prices, df_macro=df_macro, initial_capital_vnd=initial_capital_vnd
    )
    tuning_df.to_csv(processed_dir / "threshold_tuning.csv", index=False)

    best_model_col, best_tau = select_optimal_model_and_threshold(tuning_df)
    _, rf_tau = select_optimal_model_and_threshold(tuning_df, model_col="proba_rf")
    logger.info("[BACKTESTING] best_model=%s, best_tau=%.2f, rf_tau=%.2f", best_model_col, best_tau, rf_tau)

    # buoc 2: mo phong 6 chien luoc tren tap test (>= 2025-01-01)
    df_test = df_pred[df_pred["split"] == "test"].copy()
    test_dates = pd.DatetimeIndex(sorted(df_test["date"].unique()))

    sbv_m, sbv_eq = simulate_sbv_savings(test_dates, df_macro, initial_capital_vnd)
    vni_m, vni_eq = simulate_vnindex_buy_hold(test_dates, df_prices, df_macro, initial_capital_vnd)
    ew_m, ew_eq = simulate_equal_weight_vn30(test_dates, df_prices, df_macro, initial_capital_vnd)

    rf_m, rf_eq = simulate_strategy(
        df_test, df_prices, "proba_rf", rf_tau, initial_capital_vnd,
        top_k=DEFAULT_MAX_SLOTS, max_slots=DEFAULT_MAX_SLOTS,
        stop_loss=None, take_profit=None, df_macro=df_macro,
    )
    mlp_m, mlp_eq = simulate_strategy(
        df_test, df_prices, "proba_mlp_sota", best_tau, initial_capital_vnd,
        top_k=DEFAULT_MAX_SLOTS, max_slots=DEFAULT_MAX_SLOTS,
        stop_loss=None, take_profit=None, df_macro=df_macro,
    )
    best_m, best_eq = simulate_strategy(
        df_test, df_prices, best_model_col, best_tau, initial_capital_vnd,
        top_k=DEFAULT_TOP_K, max_slots=DEFAULT_MAX_SLOTS,
        stop_loss=DEFAULT_STOP_LOSS, take_profit=DEFAULT_TAKE_PROFIT, df_macro=df_macro,
    )

    # buoc 3: xuat backtest_summary.csv va equity_curve.parquet chuan hop dong
    summary_rows = [
        _to_summary_row("sbv_savings", sbv_m),
        _to_summary_row("vnindex_bh", vni_m),
        _to_summary_row("equal_weight_vn30", ew_m),
        _to_summary_row("rf_rule", rf_m),
        _to_summary_row("mlp_sota", mlp_m),
        _to_summary_row("best_model_top3", best_m),
    ]
    summary_df = pd.DataFrame(summary_rows, columns=BACKTEST_SUMMARY_COLS)
    summary_df.to_csv(processed_dir / "backtest_summary.csv", index=False)

    equity_df = pd.DataFrame(
        {
            "date": test_dates,
            "sbv_savings_nav": sbv_eq["nav"].astype("float64").to_numpy(),
            "vnindex_nav": vni_eq["nav"].astype("float64").to_numpy(),
            "equal_weight_vn30_nav": ew_eq["nav"].astype("float64").to_numpy(),
            "rf_rule_nav": rf_eq["nav"].astype("float64").to_numpy(),
            "mlp_sota_nav": mlp_eq["nav"].astype("float64").to_numpy(),
            "best_model_top3_nav": best_eq["nav"].astype("float64").to_numpy(),
            "best_model_drawdown_pct": best_eq["drawdown_pct"].astype("float64").to_numpy(),
            "vnindex_drawdown_pct": vni_eq["drawdown_pct"].astype("float64").to_numpy(),
        },
        columns=EQUITY_CURVE_COLS,
    )
    equity_df.to_parquet(processed_dir / "equity_curve.parquet", index=False)
