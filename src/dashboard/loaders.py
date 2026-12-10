"""
bo doc du lieu co cache cho web dashboard 5 tab.
moi loader tra ve dataframe hoac none neu file chua duoc sinh (mock hoac pipeline).
"""

import logging
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import DATA_PROCESSED_DIR, DATA_RAW_DIR

logger = logging.getLogger(__name__)


@st.cache_data(show_spinner=False)
def _read_parquet_cached(path: Path) -> pd.DataFrame:
    """doc file parquet va cache ket qua theo duong dan file."""
    return pd.read_parquet(path)


@st.cache_data(show_spinner=False)
def _read_csv_cached(path: Path) -> pd.DataFrame:
    """doc file csv va cache ket qua theo duong dan file."""
    return pd.read_csv(path)


def _safe_read(reader: Callable[..., pd.DataFrame], path: Path) -> pd.DataFrame | None:
    """doc an toan: tra ve none kem log warning neu file chua ton tai."""
    try:
        df = reader(path)
    except FileNotFoundError:
        logger.warning("[DASHBOARD] data file not found: %s", path)
        return None
    if "date" in df.columns:
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
    return df


def load_prices() -> pd.DataFrame | None:
    """bang gia ohlcv that 30 ma vn30 + vnindex tu data/raw."""
    return _safe_read(_read_parquet_cached, DATA_RAW_DIR / "prices.parquet")


def load_news() -> pd.DataFrame | None:
    """bang tin tuc cafef kem diem cam xuc theo ngay-ma."""
    return _safe_read(_read_parquet_cached, DATA_RAW_DIR / "news_sentiment.parquet")


def load_macro() -> pd.DataFrame | None:
    """bang chi so vi mo: vnindex, usd/vnd, lai suat sbv."""
    return _safe_read(_read_parquet_cached, DATA_RAW_DIR / "macro.parquet")


def load_features() -> pd.DataFrame | None:
    """bang dac trung 25+ chi bao sau khi lam sach (output phan he 02)."""
    return _safe_read(_read_parquet_cached, DATA_PROCESSED_DIR / "features_all.parquet")


def load_clusters() -> pd.DataFrame | None:
    """bang pca 2d + k-means 4 cum cua 30 ma vn30."""
    return _safe_read(_read_csv_cached, DATA_PROCESSED_DIR / "clusters_pca.csv")


def load_pagerank() -> pd.DataFrame | None:
    """bang xep hang pagerank va degree centrality cua do thi tuong quan."""
    return _safe_read(_read_csv_cached, DATA_PROCESSED_DIR / "graph_pagerank.csv")


def load_predictions() -> pd.DataFrame | None:
    """bang du bao xac suat cua 8 mo hinh tren validation/test/live."""
    return _safe_read(_read_parquet_cached, DATA_PROCESSED_DIR / "predictions.parquet")


def load_benchmark() -> pd.DataFrame | None:
    """bang doi sanh sota benchmark cua phan he 03."""
    return _safe_read(_read_csv_cached, DATA_PROCESSED_DIR / "sota_benchmark.csv")


def load_feature_importance() -> pd.DataFrame | None:
    """bang do quan tam dac trung tu rf va lightgbm."""
    return _safe_read(_read_csv_cached, DATA_PROCESSED_DIR / "feature_importance.csv")


def load_threshold_tuning() -> pd.DataFrame | None:
    """bang quet nguong 0.50 -> 0.70 tren tap validation."""
    return _safe_read(_read_csv_cached, DATA_PROCESSED_DIR / "threshold_tuning.csv")


def load_backtest_summary() -> pd.DataFrame | None:
    """bang tong hop hieu qua 6 chien luoc tren tap test."""
    return _safe_read(_read_csv_cached, DATA_PROCESSED_DIR / "backtest_summary.csv")


def load_equity_curve() -> pd.DataFrame | None:
    """chuoi nav tung ngay cua 6 chien luoc de ve equity curve."""
    return _safe_read(_read_parquet_cached, DATA_PROCESSED_DIR / "equity_curve.parquet")
