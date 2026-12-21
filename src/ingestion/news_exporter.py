"""
xuat news_sentiment.parquet tu bang raw_news trong sqlite.
doi tin dang >= 14:45 (sau gio dong cua hose), cuoi tuan va le tet sang phien giao dich ke tiep.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_RAW_DIR, END_DATE, SQLITE_DB_PATH, START_DATE
from src.ingestion.db import get_connection

HOSE_CLOSE_TIME = "14:45"
MIN_HEADLINE_LEN = 15
NEWS_COLS = ["date", "ticker", "news_count", "sentiment_score", "sample_headline"]


def _map_to_next_trading_day(dates: pd.Series, prices_path: Path) -> pd.Series:
    """anh xa ngay tin tuc sang phien giao dich ke tiep gan nhat (xu ly ca cuoi tuan & le Tet)."""
    if prices_path.exists():
        trading_dates = np.sort(pd.read_parquet(prices_path, columns=["date"])["date"].unique())
        idx = np.searchsorted(trading_dates, dates.to_numpy(dtype="datetime64[ns]"), side="left")
        mapped = [trading_dates[i] if i < len(trading_dates) else pd.NaT for i in idx]
        return pd.Series(pd.to_datetime(mapped), index=dates.index)
    weekday = dates.dt.weekday
    return (dates + pd.to_timedelta((weekday == 5) * 2 + (weekday == 6) * 1, unit="D")).dt.normalize()


def _aggregate_daily(df_raw: pd.DataFrame, end_date: str, prices_path: Path) -> tuple[pd.DataFrame, int]:
    """doi ngay hieu luc cua tin roi gom nhom theo (date, ticker); tra ve kem so bai con lai."""
    eff_date = pd.to_datetime(df_raw["date"])
    # tin dang sau gio dong cua hose (14:45) duoc tinh vao phien giao dich ngay hom sau
    after_close = df_raw["pub_time"].astype(str).str.slice(0, 5) >= HOSE_CLOSE_TIME
    eff_date = eff_date + pd.to_timedelta(after_close.astype(int), unit="D")
    df_raw["date"] = _map_to_next_trading_day(eff_date, prices_path)
    df_raw = df_raw.dropna(subset=["date"])
    df_raw = df_raw[df_raw["date"] <= pd.Timestamp(end_date)]

    df_agg = (
        df_raw.groupby(["date", "ticker"], as_index=False)
        .agg(
            news_count=("headline", "count"),
            sentiment_score=("sentiment_score", "mean"),
            sample_headline=("headline", "first"),
        )
        .sort_values(["ticker", "date"])
        .reset_index(drop=True)
    )
    df_agg["date"] = pd.to_datetime(df_agg["date"]).astype("datetime64[ns]")
    df_agg["news_count"] = df_agg["news_count"].astype("int64")
    df_agg["sentiment_score"] = df_agg["sentiment_score"].round(4).astype("float64")
    return df_agg, len(df_raw)


def export_news_sentiment_parquet(
    start_date: str = START_DATE,
    end_date: str = END_DATE,
    output_dir: Path = DATA_RAW_DIR,
    db_path: Path = SQLITE_DB_PATH,
) -> pd.DataFrame:
    """xuat news_sentiment.parquet tu raw_news: bo tieu de cut, doi tin >=14:45 & le sang phien sau."""
    with get_connection(db_path) as conn:
        df_raw = pd.read_sql_query(
            "SELECT pub_date AS date, COALESCE(pub_time, '') AS pub_time, ticker, headline, sentiment_score "
            "FROM raw_news WHERE pub_date >= ? AND pub_date <= ? AND LENGTH(headline) >= ?",
            conn,
            params=[start_date, end_date, MIN_HEADLINE_LEN],
        )
    n_articles = len(df_raw)
    if df_raw.empty:
        df_agg = pd.DataFrame(columns=NEWS_COLS)
    else:
        df_agg, n_articles = _aggregate_daily(df_raw, end_date, output_dir / "prices.parquet")

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "news_sentiment.parquet"
    df_agg.to_parquet(out_path, index=False)
    print(f"[OK] Saved {len(df_agg):,} daily ticker-news rows (from {n_articles:,} articles) to {out_path}")
    return df_agg
