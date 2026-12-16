"""
doc, tich hop 3 nguon du lieu tu data/raw/ va lam sach ohlc theo quy tac nhan qua.
tuyet doi khong dung bfill() va khong sua gia open/close goc.
"""

import logging
from pathlib import Path

import pandas as pd

from src.config import VN30_TICKERS

logger = logging.getLogger(__name__)

_FFILL_COLS: tuple[str, ...] = (
    "open",
    "high",
    "low",
    "close",
    "volume",
    "vnindex_return_1d",
    "vnindex_return_10d",
    "vnindex_volatility_20d",
    "usd_vnd_rate",
    "sbv_policy_rate",
)


def sanitize_ohlc(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """nan vector hoa high = max(O,H,L,C) va low = min(O,H,L,C), giu nguyen open/close."""
    out = df.copy()
    ohlc = out[["open", "high", "low", "close"]]
    fixed_high = ohlc.max(axis=1)
    fixed_low = ohlc.min(axis=1)
    fixed_mask = (out["high"] != fixed_high) | (out["low"] != fixed_low)
    n_fixed = int(fixed_mask.sum())
    if n_fixed > 0:
        out["high"] = fixed_high
        out["low"] = fixed_low
        logger.info("[PROCESSING] Sanitized %d OHLC rows where high/low drifted", n_fixed)
    return out, n_fixed


def _load_macro_table(raw_dir: Path) -> pd.DataFrame:
    """doc macro.parquet va bo sung vnindex_return_10d theo chuoi thoi gian thuc."""
    macro = pd.read_parquet(raw_dir / "macro.parquet").copy()
    macro["date"] = pd.to_datetime(macro["date"])
    macro = macro.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    macro["vnindex_return_10d"] = macro["vnindex_close"].pct_change(10, fill_method=None)
    keep_cols = [
        "date",
        "vnindex_return_1d",
        "vnindex_return_10d",
        "vnindex_volatility_20d",
        "usd_vnd_rate",
        "sbv_policy_rate",
    ]
    return macro[keep_cols]


def _load_news_table(raw_dir: Path) -> pd.DataFrame:
    """doc news_sentiment.parquet va tong hop an toan theo khoa (date, ticker)."""
    news = pd.read_parquet(raw_dir / "news_sentiment.parquet")[
        ["date", "ticker", "news_count", "sentiment_score"]
    ].copy()
    news["date"] = pd.to_datetime(news["date"])
    news["ticker"] = news["ticker"].astype(str)
    return news.groupby(["date", "ticker"], as_index=False).agg(
        news_count=("news_count", "sum"),
        sentiment_score=("sentiment_score", "mean"),
    )


def load_and_merge_raw_data(raw_dir: Path) -> pd.DataFrame:
    """doc va ghep 3 bang raw theo khoa (date, ticker), dien khuyet nhan qua bang ffill."""
    prices = pd.read_parquet(raw_dir / "prices.parquet").copy()
    prices["date"] = pd.to_datetime(prices["date"])
    prices["ticker"] = prices["ticker"].astype(str)
    prices["sector"] = prices["sector"].astype(str)

    df = prices[prices["ticker"].isin(VN30_TICKERS)].copy()
    df = df.sort_values(["ticker", "date"]).drop_duplicates(subset=["ticker", "date"], keep="last")
    df, _ = sanitize_ohlc(df)

    macro = _load_macro_table(raw_dir)
    news = _load_news_table(raw_dir)

    merged = df.merge(macro, on="date", how="left", sort=False)
    merged = merged.merge(news, on=["date", "ticker"], how="left", sort=False)

    merged["sentiment_score"] = merged["sentiment_score"].fillna(0.0).astype("float64")
    merged["news_count"] = merged["news_count"].fillna(0).astype("int64")
    merged = merged.sort_values(["ticker", "date"]).reset_index(drop=True)

    ffill_cols = [c for c in _FFILL_COLS if c in merged.columns]
    merged[ffill_cols] = merged.groupby("ticker", sort=False)[ffill_cols].ffill()
    logger.info("[PROCESSING] Merged raw dataset shape=%s", merged.shape)
    return merged
