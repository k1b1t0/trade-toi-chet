"""
bo ham tinh chi so hieu qua tai chinh cho mo phong danh muc.
bao gom cagr, sharpe ratio, sortino ratio (dung lai suat dong sbv) va max drawdown.
"""

import numpy as np
import pandas as pd

from src.backtesting.constants import DEFAULT_RF_ANNUAL_RATE, TRADING_DAYS_PER_YEAR


def compute_drawdown_series(nav: pd.Series) -> pd.Series:
    """tinh chuoi sut giam tu dinh (drawdown %) theo tung phien giao dich."""
    if nav.empty:
        return pd.Series(dtype="float64")
    running_max = nav.cummax().replace(0.0, np.nan)
    drawdown_pct = ((nav - running_max) / running_max) * 100.0
    return drawdown_pct.fillna(0.0).astype("float64")


def compute_cagr_pct(initial_nav: float, final_nav: float, n_days: int) -> float:
    """tinh ty suat sinh loi kep hang nam (cagr %) quy chuan 252 phien/nam."""
    if initial_nav <= 0.0 or final_nav <= 0.0 or n_days <= 0:
        return 0.0
    years = n_days / float(TRADING_DAYS_PER_YEAR)
    return float(((final_nav / initial_nav) ** (1.0 / years) - 1.0) * 100.0)


def build_daily_rf_series(
    dates: pd.DatetimeIndex,
    df_macro: pd.DataFrame | None = None,
    default_annual_rate: float = DEFAULT_RF_ANNUAL_RATE,
) -> pd.Series:
    """quy doi lai suat sbv_policy_rate (%/nam) sang lai suat kep theo ngay giao dich."""
    if len(dates) == 0:
        return pd.Series(dtype="float64")

    if df_macro is None or df_macro.empty or "sbv_policy_rate" not in df_macro.columns:
        daily_val = (1.0 + default_annual_rate) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
        return pd.Series(daily_val, index=dates, dtype="float64")

    macro_df = df_macro[["date", "sbv_policy_rate"]].copy()
    macro_df["date"] = pd.to_datetime(macro_df["date"])
    macro_s = (
        macro_df.drop_duplicates(subset=["date"], keep="last")
        .set_index("date")["sbv_policy_rate"]
        .sort_index()
    )
    aligned = macro_s.reindex(dates, method="ffill").bfill()
    annual_decimal = aligned.fillna(default_annual_rate * 100.0).astype("float64") / 100.0
    return ((1.0 + annual_decimal) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0).astype("float64")


def compute_sharpe_and_sortino(
    daily_returns: pd.Series,
    daily_rf: pd.Series,
) -> tuple[float, float]:
    """tinh ty so sharpe va sortino quy nam tu chuoi loi nhuan ngay va lai suat phi rui ro."""
    if len(daily_returns) < 2:
        return 0.0, 0.0

    aligned_rf = daily_rf.reindex(daily_returns.index).fillna(0.0)
    excess = daily_returns - aligned_rf
    mean_excess = float(excess.mean())

    std_all = float(daily_returns.std(ddof=1))
    sharpe = (mean_excess / std_all) * np.sqrt(TRADING_DAYS_PER_YEAR) if std_all > 1e-12 else 0.0

    downside = daily_returns[daily_returns < 0.0]
    std_down = float(downside.std(ddof=1)) if len(downside) >= 2 else 0.0
    sortino = (
        (mean_excess / std_down) * np.sqrt(TRADING_DAYS_PER_YEAR) if std_down > 1e-12 else 0.0
    )
    return float(sharpe), float(sortino)


def summarize_nav_performance(
    equity_df: pd.DataFrame,
    initial_capital_vnd: float,
    total_trades: int,
    win_rate_pct: float,
    precision: float,
    total_fees_and_tax_vnd: float,
    df_macro: pd.DataFrame | None = None,
) -> dict[str, float]:
    """tong hop day du bo chi so tai chinh tu bang nav hang ngay."""
    if equity_df.empty:
        return {
            "initial_capital_vnd": float(initial_capital_vnd),
            "final_capital_vnd": float(initial_capital_vnd),
            "total_return_pct": 0.0,
            "cagr_pct": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "max_drawdown_pct": 0.0,
            "total_trades": float(total_trades),
            "win_rate_pct": float(win_rate_pct),
            "precision": float(precision),
            "total_fees_and_tax_vnd": float(total_fees_and_tax_vnd),
        }

    nav_series = equity_df.set_index(pd.to_datetime(equity_df["date"]))["nav"].astype("float64")
    final_nav = float(nav_series.iloc[-1])
    total_return_pct = ((final_nav / initial_capital_vnd) - 1.0) * 100.0
    cagr_pct = compute_cagr_pct(initial_capital_vnd, final_nav, len(nav_series))

    daily_returns = nav_series.pct_change().dropna()
    daily_rf = build_daily_rf_series(nav_series.index, df_macro=df_macro)
    sharpe, sortino = compute_sharpe_and_sortino(daily_returns, daily_rf)

    drawdowns = compute_drawdown_series(nav_series)
    max_dd_pct = float(drawdowns.min()) if not drawdowns.empty else 0.0

    return {
        "initial_capital_vnd": float(initial_capital_vnd),
        "final_capital_vnd": round(final_nav, 2),
        "total_return_pct": round(total_return_pct, 4),
        "cagr_pct": round(cagr_pct, 4),
        "sharpe_ratio": round(sharpe, 4),
        "sortino_ratio": round(sortino, 4),
        "max_drawdown_pct": round(max_dd_pct, 4),
        "total_trades": float(total_trades),
        "win_rate_pct": round(float(win_rate_pct), 4),
        "precision": round(float(precision), 4),
        "total_fees_and_tax_vnd": round(float(total_fees_and_tax_vnd), 2),
    }
