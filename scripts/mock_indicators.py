"""
tinh day du chi bao ky thuat gia lap vector hoa theo tung nhom ticker.
giu dung 100% ten cot theo docs/architecture/api_contracts.md muc 3.1.
"""

import numpy as np
import pandas as pd

RETURN_CLIP: float = 0.15

FEATURES_SCHEMA_COLS: list[str] = [
    "date", "ticker", "sector", "split",
    "open", "high", "low", "close", "volume",
    "return_1d", "return_3d", "return_5d", "return_10d", "return_20d", "return_60d",
    "sma_10", "sma_20", "sma_50", "ema_12", "ema_26", "price_to_sma20", "sma10_to_sma50",
    "macd", "macd_signal", "macd_hist", "macd_norm", "macd_hist_norm",
    "rsi_14", "stoch_k", "stoch_d", "bb_upper_ratio", "bb_lower_ratio", "bb_width",
    "atr_14", "natr_14", "volatility_10d", "volatility_20d",
    "ln_volume", "volume_to_sma20", "obv_slope_5d",
    "sentiment_score", "sentiment_ma5", "news_count",
    "vnindex_return_1d", "vnindex_return_10d", "vnindex_volatility_20d",
    "relative_strength_vs_vnindex", "usd_vnd_rate", "sbv_policy_rate",
    "month", "weekday", "quarter",
    "target_return_10d", "target_class", "max_high_next_10d", "min_low_next_10d",
]


def roll_stat(s: pd.Series, window: int, how: str) -> pd.Series:
    """tro viet gon cho rolling transform trong tung nhom ticker."""
    roller = s.rolling(window, min_periods=1)
    if how == "max":
        return roller.max()
    if how == "min":
        return roller.min()
    return roller.mean()


def build_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """tinh day du chi bao ky thuat cho tung ma, khong tao NaN o dau chuoi."""
    grp = df.groupby("ticker", sort=False)

    for k in (1, 3, 5, 10, 20, 60):
        df[f"return_{k}d"] = (
            grp["close"].pct_change(k, fill_method=None).clip(-RETURN_CLIP, RETURN_CLIP).fillna(0.0)
        )
    for k in (10, 20, 50):
        df[f"sma_{k}"] = grp["close"].transform(lambda s, k=k: roll_stat(s, k, "mean"))
    for k in (12, 26):
        df[f"ema_{k}"] = grp["close"].transform(
            lambda s, k=k: s.ewm(span=k, min_periods=1).mean()
        )
    df["price_to_sma20"] = df["close"] / df["sma_20"] - 1.0
    df["sma10_to_sma50"] = df["sma_10"] / df["sma_50"] - 1.0

    df["macd"] = df["ema_12"] - df["ema_26"]
    df["macd_signal"] = grp["macd"].transform(lambda s: s.ewm(span=9, min_periods=1).mean())
    df["macd_hist"] = df["macd"] - df["macd_signal"]
    df["macd_norm"] = df["macd"] / df["close"]
    df["macd_hist_norm"] = df["macd_hist"] / df["close"]

    tickers = df["ticker"]
    gain = grp["close"].diff().clip(lower=0.0)
    loss = (-grp["close"].diff()).clip(lower=0.0)
    avg_gain = gain.groupby(tickers, sort=False).transform(
        lambda s: s.ewm(alpha=1.0 / 14.0, min_periods=1).mean()
    )
    avg_loss = loss.groupby(tickers, sort=False).transform(
        lambda s: s.ewm(alpha=1.0 / 14.0, min_periods=1).mean()
    )
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    df["rsi_14"] = (100.0 - 100.0 / (1.0 + rs)).fillna(100.0).clip(0.0, 100.0).fillna(50.0)

    low14 = grp["low"].transform(lambda s: roll_stat(s, 14, "min"))
    high14 = grp["high"].transform(lambda s: roll_stat(s, 14, "max"))
    denom = (high14 - low14).to_numpy(dtype=float)
    stoch_k = np.where(
        denom > 1e-9, 100.0 * (df["close"].to_numpy() - low14) / np.maximum(denom, 1e-9), 50.0
    )
    df["stoch_k"] = stoch_k
    df["stoch_d"] = pd.Series(stoch_k, index=df.index).groupby(tickers, sort=False).transform(
        lambda s: roll_stat(s, 3, "mean")
    )

    std20 = grp["close"].transform(lambda s: s.rolling(20, min_periods=1).std()).fillna(0.0)
    bb_upper = df["sma_20"] + 2.0 * std20
    bb_lower = df["sma_20"] - 2.0 * std20
    df["bb_upper_ratio"] = (df["close"] - bb_upper) / df["close"]
    df["bb_lower_ratio"] = (df["close"] - bb_lower) / df["close"]
    df["bb_width"] = (bb_upper - bb_lower) / df["sma_20"]

    df["atr_14"] = (df["high"] - df["low"]).groupby(tickers, sort=False).transform(
        lambda s: roll_stat(s, 14, "mean")
    )
    df["natr_14"] = df["atr_14"] / df["close"]
    for k in (10, 20):
        df[f"volatility_{k}d"] = grp["return_1d"].transform(
            lambda s, k=k: s.rolling(k, min_periods=1).std()
        ).fillna(0.0)

    df["ln_volume"] = np.log1p(df["volume"].clip(lower=0.0))
    vol_sma20 = grp["volume"].transform(lambda s: roll_stat(s, 20, "mean"))
    df["volume_to_sma20"] = (df["volume"] / vol_sma20.replace(0.0, np.nan) - 1.0).fillna(0.0)

    obv = (np.sign(df["close"].diff().fillna(0.0)) * df["volume"]).groupby(
        tickers, sort=False
    ).cumsum()
    mean_vol = grp["volume"].transform("mean").replace(0.0, np.nan)
    df["obv_slope_5d"] = (
        (obv - obv.groupby(tickers, sort=False).shift(5)) / (5.0 * mean_vol)
    ).fillna(0.0)
    return df
