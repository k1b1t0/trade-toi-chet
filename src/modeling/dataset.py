"""
doc du lieu dac trung va thuc hien temporal split kem purge 10 phien cuoi train.
tuan thu quy tac chong ro ri du lieu tuong lai (zero look-ahead bias).
"""

import logging
from pathlib import Path

import pandas as pd

from src.modeling.constants import (
    FEATURE_COLS,
    PURGE_WINDOW_SESSIONS,
    TARGET_CLF_COL,
    TARGET_REG_COL,
)

logger = logging.getLogger(__name__)


def load_feature_dataset(features_path: Path) -> pd.DataFrame:
    """doc bang dac trung va kiem tra cac cot bat buoc theo hop dong."""
    if not features_path.exists():
        raise FileNotFoundError(f"Feature dataset not found: {features_path}")

    df = pd.read_parquet(features_path)
    required = FEATURE_COLS + [TARGET_REG_COL, TARGET_CLF_COL, "split", "ticker", "date"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in dataset: {missing}")

    return df


def purge_train_tail(
    train_df: pd.DataFrame,
    purge_window: int = PURGE_WINDOW_SESSIONS,
) -> pd.DataFrame:
    """loai bo N phien cuoi cung cua tung ticker trong train de chong ro ri nhan sang val."""
    if train_df.empty:
        return train_df.copy()

    sorted_df = train_df.sort_values(by=["ticker", "date"]).reset_index(drop=True)
    rev_idx = sorted_df.groupby("ticker").cumcount(ascending=False)
    purged_df = sorted_df[rev_idx >= purge_window].reset_index(drop=True)
    logger.info(
        "[MODELING] Purged %d rows from train (window=%d)",
        len(sorted_df) - len(purged_df),
        purge_window,
    )
    return purged_df


def split_temporal_dataset(
    df: pd.DataFrame,
    purge_window: int = PURGE_WINDOW_SESSIONS,
) -> dict[str, pd.DataFrame]:
    """chia tap du lieu theo split va purge 10 phien cuoi train."""
    raw_train = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "validation"].copy().reset_index(drop=True)
    test_df = df[df["split"] == "test"].copy().reset_index(drop=True)
    live_df = df[df["split"] == "live"].copy().reset_index(drop=True)

    train_purged = purge_train_tail(raw_train, purge_window=purge_window)

    logger.info(
        "[MODELING] Split sizes: train_purged=%d, val=%d, test=%d, live=%d",
        len(train_purged),
        len(val_df),
        len(test_df),
        len(live_df),
    )

    return {
        "train": train_purged,
        "validation": val_df,
        "test": test_df,
        "live": live_df,
    }
