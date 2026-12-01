"""
quet nguong xac suat (threshold tuning) tren tap validation (nam 2024).
purge 10 phien cuoi nam 2024 truoc khi quet de chong ro ri cua so nam giu sang tap test.
"""

import pandas as pd

from src.backtesting.constants import (
    DEFAULT_INITIAL_CAPITAL_VND,
    DEFAULT_MAX_SLOTS,
    DEFAULT_STOP_LOSS,
    DEFAULT_TAKE_PROFIT,
    DEFAULT_THRESHOLD,
    DEFAULT_TOP_K,
    MIN_TRADES_FOR_SELECTION,
    THRESHOLD_GRID,
    THRESHOLD_TUNING_COLS,
    TUNING_CANDIDATE_COLS,
)
from src.backtesting.engine import simulate_strategy
from src.config import HOLDING_DAYS


def purge_validation_tail(
    df_val: pd.DataFrame,
    purge_window: int = HOLDING_DAYS,
) -> pd.DataFrame:
    """loai bo purge_window phien cuoi cung cua tung ma trong tap validation de chong data leak."""
    if df_val.empty or purge_window <= 0:
        return df_val.copy()

    ordered = df_val.sort_values(["ticker", "date"]).copy()
    reverse_rank = ordered.groupby("ticker").cumcount(ascending=False)
    return ordered[reverse_rank >= purge_window].reset_index(drop=True)


def run_threshold_tuning(
    df_pred: pd.DataFrame,
    df_prices: pd.DataFrame,
    df_macro: pd.DataFrame | None = None,
    candidate_cols: list[str] | None = None,
    thresholds: list[float] | None = None,
    initial_capital_vnd: float = DEFAULT_INITIAL_CAPITAL_VND,
) -> pd.DataFrame:
    """quet luoi nguong xac suat 0.50..0.70 tren tap validation da purge cho cac mo hinh chinh."""
    val_raw = df_pred[df_pred["split"] == "validation"].copy()
    val_purged = purge_validation_tail(val_raw, purge_window=HOLDING_DAYS)
    if val_purged.empty:
        return pd.DataFrame(columns=THRESHOLD_TUNING_COLS)

    models = [c for c in (candidate_cols or TUNING_CANDIDATE_COLS) if c in val_purged.columns]
    grid = thresholds or THRESHOLD_GRID
    n_trading_days = max(int(val_purged["date"].nunique()), 1)

    rows: list[dict[str, object]] = []
    for model_col in models:
        for tau in grid:
            metrics, _ = simulate_strategy(
                df_pred=val_purged,
                df_prices=df_prices,
                proba_col=model_col,
                threshold=float(tau),
                initial_capital_vnd=initial_capital_vnd,
                top_k=DEFAULT_TOP_K,
                max_slots=DEFAULT_MAX_SLOTS,
                stop_loss=DEFAULT_STOP_LOSS,
                take_profit=DEFAULT_TAKE_PROFIT,
                df_macro=df_macro,
            )
            total_trades = int(metrics["total_trades"])
            rows.append(
                {
                    "model_col": model_col,
                    "threshold": round(float(tau), 2),
                    "total_trades": total_trades,
                    "avg_trades_per_day": round(total_trades / float(n_trading_days), 4),
                    "precision": round(float(metrics["precision"]), 4),
                    "win_rate_pct": round(float(metrics["win_rate_pct"]), 4),
                    "net_return_pct": round(float(metrics["total_return_pct"]), 4),
                    "cagr_pct": round(float(metrics["cagr_pct"]), 4),
                    "sharpe_ratio": round(float(metrics["sharpe_ratio"]), 4),
                    "max_drawdown_pct": round(float(metrics["max_drawdown_pct"]), 4),
                }
            )
    return pd.DataFrame(rows, columns=THRESHOLD_TUNING_COLS)


def select_optimal_model_and_threshold(
    tuning_df: pd.DataFrame,
    model_col: str | None = None,
) -> tuple[str, float]:
    """chon mo hinh quan quan va nguong tau* toi uu tu ket qua validation theo sharpe va cagr."""
    if tuning_df.empty:
        return (model_col or "proba_lgbm"), DEFAULT_THRESHOLD

    sub = tuning_df[tuning_df["model_col"] == model_col].copy() if model_col else tuning_df.copy()
    if sub.empty:
        return (model_col or "proba_lgbm"), DEFAULT_THRESHOLD

    eligible = sub[sub["total_trades"] >= MIN_TRADES_FOR_SELECTION]
    if eligible.empty:
        eligible = sub[sub["total_trades"] > 0]
    if eligible.empty:
        return str(sub.iloc[0]["model_col"]), DEFAULT_THRESHOLD

    best_row = eligible.sort_values(
        by=["sharpe_ratio", "cagr_pct", "precision", "threshold"],
        ascending=[False, False, False, True],
    ).iloc[0]
    return str(best_row["model_col"]), float(best_row["threshold"])
