"""
bo kiem thu cho phan he modeling (buoc 1: tap dac trung, temporal split va purge).
kiem tra chong ro ri du lieu (zero look-ahead bias) va chuan hoa dac trung.
"""

import numpy as np
import pandas as pd
import pytest

from src.modeling.constants import (
    FEATURE_COLS,
    PURGE_WINDOW_SESSIONS,
    TARGET_CLF_COL,
    TARGET_REG_COL,
)
from src.modeling.dataset import purge_train_tail, split_temporal_dataset
from src.modeling.preprocessor import DataPreprocessor, prepare_model_data


def test_feature_columns_contract() -> None:
    """kiem tra danh sach dac trung chi chua cac ty le %, khong don vi va loai bo gia tho."""
    assert len(FEATURE_COLS) == 34
    assert len(set(FEATURE_COLS)) == 34

    forbidden_cols = [
        "date", "ticker", "sector", "split",
        "open", "high", "low", "close", "volume",
        "sma_10", "sma_20", "sma_50", "ema_12", "ema_26",
        "atr_14", "macd", "macd_signal", "macd_hist",
        TARGET_REG_COL, TARGET_CLF_COL,
        "max_high_next_10d", "min_low_next_10d",
    ]
    for col in forbidden_cols:
        assert col not in FEATURE_COLS, f"Column {col} must not be in FEATURE_COLS"


def _create_mock_df(n_per_ticker: int = 50) -> pd.DataFrame:
    """tao dataframe gia lap voi 2 ma ticker qua cac moc thoi gian."""
    records = []
    tickers = ["FPT", "VNM"]
    for ticker in tickers:
        dates = pd.date_range("2023-01-01", periods=n_per_ticker, freq="D")
        for i, dt in enumerate(dates):
            split = "train" if i < 30 else ("validation" if i < 40 else "test")
            row = {
                "date": dt,
                "ticker": ticker,
                "sector": "Tech" if ticker == "FPT" else "Consumer",
                "split": split,
                "close": 100.0 + i,
                TARGET_REG_COL: 0.02,
                TARGET_CLF_COL: 1,
            }
            for col in FEATURE_COLS:
                row[col] = float(i % 10)
            records.append(row)
    return pd.DataFrame(records)


def test_purge_train_tail_exact_sessions() -> None:
    """kiem tra ham purge bo chinh xac 10 phien cuoi cung cua tung ma trong train."""
    df = _create_mock_df(n_per_ticker=50)
    train_df = df[df["split"] == "train"]
    assert len(train_df) == 60  # 30 phien * 2 ticker

    purged = purge_train_tail(train_df, purge_window=10)
    assert len(purged) == 40  # (30 - 10) * 2 ticker

    for ticker in ["FPT", "VNM"]:
        sub_raw = train_df[train_df["ticker"] == ticker].sort_values("date")
        sub_purged = purged[purged["ticker"] == ticker].sort_values("date")
        assert len(sub_purged) == 20
        # 10 phien cuoi bi loai bo
        assert sub_purged["date"].max() < sub_raw["date"].max()


def test_split_temporal_dataset_and_purge() -> None:
    """kiem tra chia tap dung ty le va train da duoc purge."""
    df = _create_mock_df(n_per_ticker=50)
    splits = split_temporal_dataset(df, purge_window=10)

    assert len(splits["train"]) == 40
    assert len(splits["validation"]) == 20
    assert len(splits["test"]) == 20
    assert splits["live"].empty


def test_data_preprocessor_leak_free_and_impute() -> None:
    """kiem tra fit chi tren train va tu dong dien khuyet bang median khong loi."""
    prep = DataPreprocessor()
    df = _create_mock_df(n_per_ticker=50)
    splits = split_temporal_dataset(df, purge_window=10)

    with pytest.raises(RuntimeError):
        prep.transform(splits["test"])

    # chen mot vai gia tri nan vao dac trung
    splits["train"].loc[splits["train"].index[0], FEATURE_COLS[0]] = np.nan
    x_train = prep.fit_transform(splits["train"])
    x_val = prep.transform(splits["validation"])

    assert not np.isnan(x_train).any()
    assert not np.isnan(x_val).any()
    assert x_train.shape == (40, len(FEATURE_COLS))
    assert x_val.shape == (20, len(FEATURE_COLS))


def test_prepare_model_data_bundle() -> None:
    """kiem tra dong goi toan dien bundle du lieu phuc vu huan luyen."""
    df = _create_mock_df(n_per_ticker=50)
    bundle = prepare_model_data(df, purge_window=PURGE_WINDOW_SESSIONS)

    assert bundle.x_train.shape == (40, len(FEATURE_COLS))
    assert bundle.y_train_reg.shape == (40,)
    assert bundle.y_train_clf.shape == (40,)
    assert bundle.x_val.shape == (20, len(FEATURE_COLS))
    assert bundle.x_test.shape == (20, len(FEATURE_COLS))
    assert bundle.splits["train"].shape[0] == 40
