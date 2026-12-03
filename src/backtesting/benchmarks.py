"""
mo phong 3 chien luoc doi chung (benchmarks) tren tap test:
1. gui tiet kiem lai kep theo lai suat dieu hanh sbv (sbv_policy_rate)
2. mua va nam giu chi so vn-index (buy & hold)
3. phan bo deu 30 ma co phieu vn30 (equal-weight vn30)
"""

import pandas as pd

from src.backtesting.constants import DEFAULT_INITIAL_CAPITAL_VND
from src.backtesting.metrics import (
    build_daily_rf_series,
    compute_drawdown_series,
    summarize_nav_performance,
)
from src.config import BENCHMARK_TICKER, VN30_TICKERS


def simulate_sbv_savings(
    test_dates: pd.DatetimeIndex,
    df_macro: pd.DataFrame,
    initial_capital_vnd: float = DEFAULT_INITIAL_CAPITAL_VND,
) -> tuple[dict[str, float], pd.DataFrame]:
    """mo phong lai kep hang ngay tu sbv_policy_rate, drawdown luon bang 0%."""
    daily_rf = build_daily_rf_series(test_dates, df_macro=df_macro)
    growth_factors = (1.0 + daily_rf).cumprod()
    if not growth_factors.empty:
        growth_factors = growth_factors / float(growth_factors.iloc[0])

    nav_values = (initial_capital_vnd * growth_factors).astype("float64")
    equity_df = pd.DataFrame({"date": test_dates, "nav": nav_values.to_numpy(), "drawdown_pct": 0.0})
    metrics = summarize_nav_performance(
        equity_df, initial_capital_vnd, 0, 0.0, 0.0, 0.0, df_macro=df_macro
    )
    metrics["max_drawdown_pct"] = 0.0
    return metrics, equity_df


def simulate_vnindex_buy_hold(
    test_dates: pd.DatetimeIndex,
    df_prices: pd.DataFrame,
    df_macro: pd.DataFrame,
    initial_capital_vnd: float = DEFAULT_INITIAL_CAPITAL_VND,
) -> tuple[dict[str, float], pd.DataFrame]:
    """mo phong mua va nam giu chi so vn-index tu dau den cuoi ky test."""
    vni = df_prices[df_prices["ticker"] == BENCHMARK_TICKER][["date", "close"]].copy()
    if vni.empty and "vnindex_close" in df_macro.columns:
        vni = df_macro[["date", "vnindex_close"]].rename(columns={"vnindex_close": "close"}).copy()

    vni["date"] = pd.to_datetime(vni["date"])
    vni_s = vni.drop_duplicates(subset=["date"], keep="last").set_index("date")["close"].sort_index()
    aligned = vni_s.reindex(test_dates).ffill().bfill().astype("float64")
    base_price = float(aligned.iloc[0]) if not aligned.empty else 1.0
    nav_series = (initial_capital_vnd * (aligned / base_price)).astype("float64")

    equity_df = pd.DataFrame(
        {
            "date": test_dates,
            "nav": nav_series.to_numpy(),
            "drawdown_pct": compute_drawdown_series(nav_series).to_numpy(),
        }
    )
    win_rate = 100.0 if float(nav_series.iloc[-1]) > initial_capital_vnd else 0.0
    metrics = summarize_nav_performance(
        equity_df, initial_capital_vnd, 1, win_rate, 1.0 if win_rate > 0.0 else 0.0, 0.0, df_macro=df_macro
    )
    return metrics, equity_df


def simulate_equal_weight_vn30(
    test_dates: pd.DatetimeIndex,
    df_prices: pd.DataFrame,
    df_macro: pd.DataFrame,
    initial_capital_vnd: float = DEFAULT_INITIAL_CAPITAL_VND,
) -> tuple[dict[str, float], pd.DataFrame]:
    """mo phong phan bo von deu cho toan bo 30 ma vn30 va nam giu den cuoi ky test."""
    sub = df_prices[df_prices["ticker"].isin(VN30_TICKERS)][["date", "ticker", "close"]].copy()
    sub["date"] = pd.to_datetime(sub["date"])
    pivot = (
        sub.pivot_table(index="date", columns="ticker", values="close", aggfunc="last")
        .sort_index()
        .reindex(test_dates)
        .ffill()
        .bfill()
    )
    valid_cols = [c for c in pivot.columns if pd.notna(pivot[c].iloc[0]) and float(pivot[c].iloc[0]) > 0.0]
    pivot = pivot[valid_cols]

    n_tickers = len(valid_cols)
    alloc_per_ticker = initial_capital_vnd / float(max(n_tickers, 1))
    shares = alloc_per_ticker / pivot.iloc[0]
    nav_series = (pivot * shares).sum(axis=1).astype("float64")

    equity_df = pd.DataFrame(
        {
            "date": test_dates,
            "nav": nav_series.to_numpy(),
            "drawdown_pct": compute_drawdown_series(nav_series).to_numpy(),
        }
    )
    wins = int((pivot.iloc[-1] > pivot.iloc[0]).sum()) if n_tickers > 0 else 0
    win_rate = (wins / float(n_tickers) * 100.0) if n_tickers > 0 else 0.0
    precision = (wins / float(n_tickers)) if n_tickers > 0 else 0.0
    metrics = summarize_nav_performance(
        equity_df, initial_capital_vnd, n_tickers, win_rate, precision, 0.0, df_macro=df_macro
    )
    return metrics, equity_df
