"""
tao nhan du bao 10 phien, cua so t+3..t+10 va gan split theo thoi gian.
loai bo cac dong warm-up dau chuoi tren cot feature, giu 10 phien live o cuoi.
"""

import logging

import numpy as np
import pandas as pd

from src.config import (
    HOLDING_DAYS,
    MIN_HOLD_T_PLUS,
    TARGET_THRESHOLD,
    TRAIN_END_DATE,
    VAL_END_DATE,
)
from src.processing.constants import EPS, FEATURES_SCHEMA_COLS, TARGET_COLS

logger = logging.getLogger(__name__)


def add_targets_and_splits(df: pd.DataFrame) -> pd.DataFrame:
    """gan nhan target_*, cua so t+2.5 (t+3..t+10), chia split va loc NaN warm-up."""
    out = df.sort_values(["ticker", "date"]).reset_index(drop=True).copy()
    grp = out.groupby("ticker", sort=False)

    # loi nhuan 10 phien toi va nhan nhi phan Int32 (pd.NA cho 10 phien live)
    out["target_return_10d"] = grp["close"].shift(-HOLDING_DAYS) / (out["close"] + EPS) - 1.0
    known = out["target_return_10d"].notna()
    target_class = pd.Series(pd.NA, index=out.index, dtype="Int32")
    target_class.loc[known] = (out.loc[known, "target_return_10d"] > TARGET_THRESHOLD).astype(
        "int32"
    )
    out["target_class"] = target_class

    # cua so gia cao/thap nhat tu t+3 den t+10 (8 phien sau khi hang T+2.5 ve tai khoan)
    hold_window = HOLDING_DAYS - MIN_HOLD_T_PLUS + 1
    out["max_high_next_10d"] = grp["high"].transform(
        lambda s: s.rolling(hold_window, min_periods=hold_window).max().shift(-HOLDING_DAYS)
    )
    out["min_low_next_10d"] = grp["low"].transform(
        lambda s: s.rolling(hold_window, min_periods=hold_window).min().shift(-HOLDING_DAYS)
    )

    # chi dropna tren cac cot feature (giu nguyen 10 phien live co target_* = NaN)
    feature_only_cols = [c for c in FEATURES_SCHEMA_COLS if c not in TARGET_COLS and c != "split"]
    before_rows = len(out)
    out = out.dropna(subset=feature_only_cols).sort_values(["ticker", "date"]).reset_index(drop=True)
    logger.info("[PROCESSING] Dropped %d warm-up rows with NaN features", before_rows - len(out))

    # gan split theo moc thoi gian cung va 10 phien cuoi moi ma lam tap live
    dates = pd.to_datetime(out["date"])
    split_vals = np.where(
        dates <= pd.Timestamp(TRAIN_END_DATE),
        "train",
        np.where(dates <= pd.Timestamp(VAL_END_DATE), "validation", "test"),
    )
    out["split"] = pd.Series(split_vals, index=out.index, dtype="object").astype(str)
    is_live = out.groupby("ticker", sort=False).cumcount(ascending=False) < HOLDING_DAYS
    out.loc[is_live, "split"] = "live"

    out["date"] = pd.to_datetime(out["date"])
    return out[FEATURES_SCHEMA_COLS].sort_values(["ticker", "date"]).reset_index(drop=True)
