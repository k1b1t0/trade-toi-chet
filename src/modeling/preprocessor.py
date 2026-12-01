"""
pipeline tien xu ly chuan hoa du lieu chong ro ri cho phan he modeling.
fit SimpleImputer va StandardScaler chi tren tap train da purge.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.modeling.constants import (
    FEATURE_COLS,
    PURGE_WINDOW_SESSIONS,
    TARGET_CLF_COL,
    TARGET_REG_COL,
)
from src.modeling.dataset import split_temporal_dataset


class DataPreprocessor:
    """dong goi bo imputer va scaler chi fit tren tap train da purge."""

    def __init__(self) -> None:
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.is_fitted = False

    def fit(self, x_train: pd.DataFrame) -> "DataPreprocessor":
        """fit imputer va scaler tren dac trung cua tap train."""
        feats = x_train[FEATURE_COLS]
        imputed = self.imputer.fit_transform(feats)
        self.scaler.fit(imputed)
        self.is_fitted = True
        return self

    def transform(self, x_df: pd.DataFrame) -> np.ndarray:
        """bien doi tap dac trung bat ky bang tham so da fit tu train."""
        if not self.is_fitted:
            raise RuntimeError("Preprocessor must be fitted before transform")
        feats = x_df[FEATURE_COLS]
        imputed = self.imputer.transform(feats)
        return self.scaler.transform(imputed)

    def fit_transform(self, x_train: pd.DataFrame) -> np.ndarray:
        """fit va transform dong thoi tren tap train."""
        return self.fit(x_train).transform(x_train)


@dataclass
class DatasetBundle:
    """chua toan bo du lieu da chuan hoa va dataframe goc cua cac tap."""

    x_train: np.ndarray
    y_train_reg: np.ndarray
    y_train_clf: np.ndarray
    x_val: np.ndarray
    y_val_reg: np.ndarray
    y_val_clf: np.ndarray
    x_test: np.ndarray
    y_test_reg: np.ndarray
    y_test_clf: np.ndarray
    x_live: np.ndarray | None
    splits: dict[str, pd.DataFrame]
    preprocessor: DataPreprocessor


def prepare_model_data(
    df: pd.DataFrame,
    purge_window: int = PURGE_WINDOW_SESSIONS,
) -> DatasetBundle:
    """chuan bi va dong goi du lieu cho toan bo cac mo hinh hoc may."""
    splits = split_temporal_dataset(df, purge_window=purge_window)

    train_df = splits["train"]
    val_df = splits["validation"]
    test_df = splits["test"]
    live_df = splits["live"]

    preprocessor = DataPreprocessor()
    x_train = preprocessor.fit_transform(train_df)
    x_val = preprocessor.transform(val_df)
    x_test = preprocessor.transform(test_df)

    x_live = preprocessor.transform(live_df) if not live_df.empty else None

    return DatasetBundle(
        x_train=x_train,
        y_train_reg=train_df[TARGET_REG_COL].to_numpy(dtype=float),
        y_train_clf=train_df[TARGET_CLF_COL].to_numpy(dtype=int),
        x_val=x_val,
        y_val_reg=val_df[TARGET_REG_COL].to_numpy(dtype=float),
        y_val_clf=val_df[TARGET_CLF_COL].to_numpy(dtype=int),
        x_test=x_test,
        y_test_reg=test_df[TARGET_REG_COL].to_numpy(dtype=float),
        y_test_clf=test_df[TARGET_CLF_COL].to_numpy(dtype=int),
        x_live=x_live,
        splits=splits,
        preprocessor=preprocessor,
    )
