"""
sinh bang features_all.parquet gia lap tu gia that trong data/raw/.
cot target_* chi tre NaN o 10 phien cuoi (split='live') vi chua co dap an tuong lai.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.mock_indicators import FEATURES_SCHEMA_COLS, build_indicators, roll_stat
from src.config import TARGET_THRESHOLD, TRAIN_END_DATE, VAL_END_DATE, VN30_TICKERS

LIVE_WINDOW_SESSIONS: int = 10


def _build_targets_and_split(df: pd.DataFrame) -> pd.DataFrame:
    """gan nhan target_* (NaN o 10 phien cuoi) va cot split theo moc ngay hop dong."""
    grp = df.groupby("ticker", sort=False)
    df["target_return_10d"] = grp["close"].shift(-LIVE_WINDOW_SESSIONS) / df["close"] - 1.0

    trail_high = grp["high"].transform(lambda s: roll_stat(s, 8, "max"))
    trail_low = grp["low"].transform(lambda s: roll_stat(s, 8, "min"))
    df["max_high_next_10d"] = trail_high.groupby(
        df["ticker"], sort=False
    ).shift(-LIVE_WINDOW_SESSIONS)
    df["min_low_next_10d"] = trail_low.groupby(
        df["ticker"], sort=False
    ).shift(-LIVE_WINDOW_SESSIONS)

    known = df["target_return_10d"].notna()
    df["target_class"] = np.where(known, (df["target_return_10d"] > TARGET_THRESHOLD), np.nan)

    date = df["date"]
    split = np.where(
        date <= pd.Timestamp(TRAIN_END_DATE),
        "train",
        np.where(date <= pd.Timestamp(VAL_END_DATE), "validation", "test"),
    )
    df["split"] = split.astype(str)
    is_live = grp.cumcount(ascending=False) < LIVE_WINDOW_SESSIONS
    df.loc[is_live, "split"] = "live"

    df["month"] = date.dt.month.astype("int32")
    df["weekday"] = date.dt.day_of_week.astype("int32")
    df["quarter"] = date.dt.quarter.astype("int32")
    return df


def build_mock_features(raw_dir: Path, processed_dir: Path) -> pd.DataFrame:
    """doc gia that, tinh chi bao gia lap va xuat features_all.parquet chuan hop dong."""
    prices = pd.read_parquet(raw_dir / "prices.parquet")
    df = prices[prices["ticker"].isin(VN30_TICKERS)].sort_values(["ticker", "date"]).copy()
    df = build_indicators(df)

    news = pd.read_parquet(raw_dir / "news_sentiment.parquet")[
        ["date", "ticker", "news_count", "sentiment_score"]
    ]
    df = df.merge(news, on=["date", "ticker"], how="left", sort=False)
    df["sentiment_score"] = df["sentiment_score"].fillna(0.0).astype("float64")
    df["news_count"] = df["news_count"].fillna(0).astype("int64")
    grp = df.groupby("ticker", sort=False)
    df["sentiment_ma5"] = grp["sentiment_score"].transform(
        lambda s: s.rolling(5, min_periods=1).mean()
    )

    macro = pd.read_parquet(raw_dir / "macro.parquet").copy()
    macro["vnindex_return_10d"] = macro["vnindex_close"].pct_change(10, fill_method=None).fillna(0.0)
    macro_cols = [
        "date", "vnindex_return_1d", "vnindex_return_10d", "vnindex_volatility_20d",
        "usd_vnd_rate", "sbv_policy_rate",
    ]
    df = df.merge(macro[macro_cols], on="date", how="left", sort=False)
    for col in ("vnindex_return_1d", "vnindex_return_10d", "vnindex_volatility_20d"):
        df[col] = df[col].fillna(0.0).astype("float64")
    df["relative_strength_vs_vnindex"] = df["return_10d"] - df["vnindex_return_10d"]

    df = _build_targets_and_split(df)
    df = df[FEATURES_SCHEMA_COLS].sort_values(["ticker", "date"]).reset_index(drop=True)

    processed_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(processed_dir / "features_all.parquet", index=False)
    return df
