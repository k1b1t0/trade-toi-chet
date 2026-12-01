"""
tong hop ket qua va xuat 3 file chuan hop dong cho phan he backtesting & dashboard.
xuat predictions.parquet, sota_benchmark.csv va feature_importance.csv.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.modeling.classification import (
    ClassificationResult,
    train_and_evaluate_classification,
)
from src.modeling.constants import FEATURE_COLS, FEATURE_GROUP_MAP, METADATA_COLS
from src.modeling.dataset import load_feature_dataset
from src.modeling.preprocessor import DatasetBundle, prepare_model_data
from src.modeling.regression import RegressionResult, train_and_evaluate_regression

logger = logging.getLogger(__name__)

BENCHMARK_COLS: list[str] = [
    "model_name", "task_type", "paper_reference", "rmse", "mae", "smape", "r2", "pearson_corr",
    "accuracy", "precision_at_50", "precision_at_55", "recall_at_55", "f1_at_55", "roc_auc",
    "train_time_sec",
]


def _normalize_importance(values: np.ndarray) -> np.ndarray:
    """chuan hoa vector do quan trong dac trung ve tong bang 1.0."""
    arr = np.asarray(values, dtype=float)
    total = float(arr.sum())
    if total <= 0.0:
        return np.full(len(arr), 1.0 / len(arr), dtype=float)
    return arr / total


def build_predictions_dataframe(
    bundle: DatasetBundle,
    reg_res: RegressionResult,
    clf_res: ClassificationResult,
) -> pd.DataFrame:
    """ghep du bao regression va classification cho cac tap validation, test, live."""
    split_preds = [
        ("validation", reg_res.val_preds, clf_res.val_probas),
        ("test", reg_res.test_preds, clf_res.test_probas),
    ]
    if reg_res.live_preds is not None and clf_res.live_probas is not None:
        split_preds.append(("live", reg_res.live_preds, clf_res.live_probas))

    frames: list[pd.DataFrame] = []
    for split_name, reg_dict, clf_dict in split_preds:
        base_df = bundle.splits[split_name]
        if base_df.empty:
            continue
        meta_cols = [c for c in METADATA_COLS if c in base_df.columns]
        part = base_df[meta_cols].copy()
        for col, arr in reg_dict.items():
            part[col] = arr
        for col, arr in clf_dict.items():
            part[col] = arr
        frames.append(part)

    pred_df = pd.concat(frames, ignore_index=True)
    return pred_df.sort_values(by=["date", "ticker"]).reset_index(drop=True)


def build_sota_benchmark_dataframe(
    reg_res: RegressionResult,
    clf_res: ClassificationResult,
) -> pd.DataFrame:
    """tong hop bang metric doi sanh sota cho ca 2 nhanh mo hinh."""
    rows = reg_res.test_metrics + clf_res.test_metrics
    return pd.DataFrame(rows, columns=BENCHMARK_COLS)


def build_feature_importance_dataframe(clf_res: ClassificationResult) -> pd.DataFrame:
    """trich xuat va chuan hoa do quan trong dac trung tu RandomForest va LightGBM."""
    imp_rf = _normalize_importance(clf_res.models["proba_rf"].feature_importances_)
    imp_lgbm = _normalize_importance(clf_res.models["proba_lgbm"].feature_importances_)

    fi_df = pd.DataFrame(
        {
            "feature_name": FEATURE_COLS,
            "importance_rf": imp_rf,
            "importance_lgbm": imp_lgbm,
            "feature_group": [FEATURE_GROUP_MAP[f] for f in FEATURE_COLS],
        }
    )
    fi_df["_total"] = fi_df["importance_rf"] + fi_df["importance_lgbm"]
    fi_df = fi_df.sort_values(by="_total", ascending=False).drop(columns=["_total"])
    return fi_df.reset_index(drop=True)


def train_and_evaluate_all_models(features_path: Path, processed_dir: Path) -> None:
    """entrypoint huan luyen 1-pass va xuat 3 file chuan hop dong."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    df = load_feature_dataset(features_path)
    bundle = prepare_model_data(df)

    reg_res = train_and_evaluate_regression(bundle)
    clf_res = train_and_evaluate_classification(bundle)

    pred_df = build_predictions_dataframe(bundle, reg_res, clf_res)
    bench_df = build_sota_benchmark_dataframe(reg_res, clf_res)
    fi_df = build_feature_importance_dataframe(clf_res)

    pred_path = processed_dir / "predictions.parquet"
    bench_path = processed_dir / "sota_benchmark.csv"
    fi_path = processed_dir / "feature_importance.csv"

    pred_df.to_parquet(pred_path, index=False)
    bench_df.to_csv(bench_path, index=False)
    fi_df.to_csv(fi_path, index=False)

    logger.info(
        "[MODELING] Exported predictions=%s, sota_benchmark=%s, feature_importance=%s",
        pred_df.shape,
        bench_df.shape,
        fi_df.shape,
    )
