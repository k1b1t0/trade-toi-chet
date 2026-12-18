"""
bo kiem thu hop dong du lieu (data contract tests) cho 3 file parquet that trong data/raw/.
dam bao khop 100% schema trong docs/architecture/API_CONTRACTS.md (muc 1).
"""

import pandas as pd

from src.config import (
    BENCHMARK_TICKER,
    DATA_RAW_DIR,
    END_DATE,
    START_DATE,
    VN30_TICKERS,
)


def test_raw_parquet_data_contracts() -> None:
    """kiem tra 3 file parquet trong data/raw/ khop 100% voi hop dong API_CONTRACTS.md."""
    prices_path = DATA_RAW_DIR / "prices.parquet"
    news_path = DATA_RAW_DIR / "news_sentiment.parquet"
    macro_path = DATA_RAW_DIR / "macro.parquet"

    assert prices_path.exists(), "Missing data/raw/prices.parquet"
    assert news_path.exists(), "Missing data/raw/news_sentiment.parquet"
    assert macro_path.exists(), "Missing data/raw/macro.parquet"

    # 1. kiem tra prices.parquet
    df_p = pd.read_parquet(prices_path)
    p_cols = ["date", "ticker", "open", "high", "low", "close", "volume", "sector"]
    assert list(df_p.columns) == p_cols
    assert pd.api.types.is_datetime64_any_dtype(df_p["date"])
    assert set(df_p["ticker"].unique()) == set(VN30_TICKERS + [BENCHMARK_TICKER])
    assert df_p[["date", "ticker", "close"]].isna().sum().sum() == 0
    assert df_p.duplicated(subset=["date", "ticker"]).sum() == 0
    assert df_p["date"].min() >= pd.Timestamp(START_DATE)
    assert df_p["date"].max() <= pd.Timestamp(END_DATE)
    assert df_p["date"].max() >= pd.Timestamp(END_DATE) - pd.Timedelta(days=7)
    assert len(df_p) > 55000

    # 2. kiem tra news_sentiment.parquet
    df_n = pd.read_parquet(news_path)
    n_cols = ["date", "ticker", "news_count", "sentiment_score", "sample_headline"]
    assert list(df_n.columns) == n_cols
    assert pd.api.types.is_datetime64_any_dtype(df_n["date"])
    assert df_n["sentiment_score"].between(-1.0, 1.0).all()
    assert (df_n["news_count"] >= 1).all()
    assert df_n.duplicated(subset=["date", "ticker"]).sum() == 0
    assert df_n["date"].min() >= pd.Timestamp(START_DATE)
    assert df_n["date"].max() <= pd.Timestamp(END_DATE)
    assert len(df_n) > 15000

    # 3. kiem tra macro.parquet
    df_m = pd.read_parquet(macro_path)
    m_cols = ["date", "vnindex_close", "vnindex_return_1d", "vnindex_volatility_20d", "usd_vnd_rate", "sbv_policy_rate"]
    assert list(df_m.columns) == m_cols
    assert pd.api.types.is_datetime64_any_dtype(df_m["date"])
    # 19 ngay dau tien de NaN tu nhien cho rolling(20) de chong look-ahead bias (khong dung bfill)
    assert df_m["vnindex_volatility_20d"].iloc[:19].isna().all()
    assert df_m["vnindex_volatility_20d"].iloc[19:].isna().sum() == 0
    # cac cot khac khong duoc chua NaN
    other_cols = ["date", "vnindex_close", "vnindex_return_1d", "usd_vnd_rate", "sbv_policy_rate"]
    assert df_m[other_cols].isna().sum().sum() == 0
    assert df_m.duplicated(subset=["date"]).sum() == 0
    assert df_m["date"].max() >= pd.Timestamp(END_DATE) - pd.Timedelta(days=7)
    assert len(df_m) > 1800
