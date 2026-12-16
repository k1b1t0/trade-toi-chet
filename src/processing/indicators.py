"""
tinh toan 25+ chi bao ky thuat, dong tien, cam xuc va mua vu thuan pandas/numpy.
toan bo phep tinh chay trong groupby('ticker') de chong ro ri cheo giua cac ma.
"""

import numpy as np
import pandas as pd

from src.processing.constants import EPS, RETURN_1D_CLIP


def _add_return_and_trend(df: pd.DataFrame) -> None:
    """tinh loi nhuan tre (chi clip return_1d +-15%) va cac chi bao xu huong."""
    grp = df.groupby("ticker", sort=False)
    df["return_1d"] = grp["close"].pct_change(1, fill_method=None).clip(
        -RETURN_1D_CLIP, RETURN_1D_CLIP
    )
    for k in (3, 5, 10, 20, 60):
        df[f"return_{k}d"] = grp["close"].pct_change(k, fill_method=None)

    for k in (10, 20, 50):
        df[f"sma_{k}"] = grp["close"].transform(lambda s, w=k: s.rolling(w, min_periods=w).mean())
    for k in (12, 26):
        df[f"ema_{k}"] = grp["close"].transform(lambda s, w=k: s.ewm(span=w, adjust=False).mean())

    df["price_to_sma20"] = df["close"] / (df["sma_20"] + EPS) - 1.0
    df["sma10_to_sma50"] = df["sma_10"] / (df["sma_50"] + EPS) - 1.0

    df["macd"] = df["ema_12"] - df["ema_26"]
    df["macd_signal"] = grp["macd"].transform(lambda s: s.ewm(span=9, adjust=False).mean())
    df["macd_hist"] = df["macd"] - df["macd_signal"]
    df["macd_norm"] = df["macd"] / (df["close"] + EPS)
    df["macd_hist_norm"] = df["macd_hist"] / (df["close"] + EPS)


def _add_momentum_and_volatility(df: pd.DataFrame) -> None:
    """tinh wilder rsi 14, stochastic k/d, bollinger ratios, true range atr 14 va bien dong."""
    grp = df.groupby("ticker", sort=False)
    tickers = df["ticker"]

    diff = grp["close"].diff()
    gain = diff.clip(lower=0.0)
    loss = (-diff).clip(lower=0.0)
    avg_gain = gain.groupby(tickers, sort=False).transform(
        lambda s: s.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    )
    avg_loss = loss.groupby(tickers, sort=False).transform(
        lambda s: s.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    )
    rs = avg_gain / (avg_loss + EPS)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    flat_mask = avg_gain.notna() & (avg_gain == 0.0) & (avg_loss == 0.0)
    df["rsi_14"] = np.where(flat_mask, 50.0, rsi)

    low14 = grp["low"].transform(lambda s: s.rolling(14, min_periods=14).min())
    high14 = grp["high"].transform(lambda s: s.rolling(14, min_periods=14).max())
    denom = high14 - low14
    stoch_k = np.where(
        denom.isna(),
        np.nan,
        np.where(denom > EPS, 100.0 * (df["close"] - low14) / np.maximum(denom, EPS), 50.0),
    )
    df["stoch_k"] = stoch_k
    df["stoch_d"] = (
        pd.Series(stoch_k, index=df.index)
        .groupby(tickers, sort=False)
        .transform(lambda s: s.rolling(3, min_periods=3).mean())
    )

    std20 = grp["close"].transform(lambda s: s.rolling(20, min_periods=20).std())
    bb_upper = df["sma_20"] + 2.0 * std20
    bb_lower = df["sma_20"] - 2.0 * std20
    df["bb_upper_ratio"] = (df["close"] - bb_upper) / (df["close"] + EPS)
    df["bb_lower_ratio"] = (df["close"] - bb_lower) / (df["close"] + EPS)
    df["bb_width"] = (bb_upper - bb_lower) / (df["sma_20"] + EPS)

    prev_close = grp["close"].shift(1)
    true_range = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr_14"] = true_range.groupby(tickers, sort=False).transform(
        lambda s: s.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    )
    df["natr_14"] = df["atr_14"] / (df["close"] + EPS)

    for k in (10, 20):
        df[f"volatility_{k}d"] = grp["return_1d"].transform(
            lambda s, w=k: s.rolling(w, min_periods=w).std()
        )


def _add_volume_macro_and_seasonality(df: pd.DataFrame) -> None:
    """tinh dac trung khoi luong, obv_slope_5d nhan qua, sentiment_ma5, rs va mua vu."""
    grp = df.groupby("ticker", sort=False)
    tickers = df["ticker"]

    df["ln_volume"] = np.log1p(df["volume"].clip(lower=0.0))
    vol_sma20 = grp["volume"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    df["volume_to_sma20"] = df["volume"] / (vol_sma20 + EPS)

    close_diff = grp["close"].diff().fillna(0.0)
    obv = (np.sign(close_diff) * df["volume"]).groupby(tickers, sort=False).cumsum()
    obv_shift5 = obv.groupby(tickers, sort=False).shift(5)
    df["obv_slope_5d"] = (obv - obv_shift5) / (5.0 * vol_sma20 + EPS)

    df["sentiment_ma5"] = grp["sentiment_score"].transform(
        lambda s: s.rolling(5, min_periods=1).mean()
    )
    df["relative_strength_vs_vnindex"] = df["return_10d"] - df["vnindex_return_10d"]

    dates = pd.to_datetime(df["date"])
    df["month"] = dates.dt.month.astype("int32")
    df["weekday"] = dates.dt.day_of_week.astype("int32")
    df["quarter"] = dates.dt.quarter.astype("int32")


def compute_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """tinh toan tron bo dac trung ky thuat, dong tien, vi mo va mua vu theo tung ma."""
    out = df.sort_values(["ticker", "date"]).reset_index(drop=True).copy()
    _add_return_and_trend(out)
    _add_momentum_and_volatility(out)
    _add_volume_macro_and_seasonality(out)
    return out
