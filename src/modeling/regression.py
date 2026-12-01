"""
huan luyen va danh gia nhanh 1: du bao loi nhuan 10 phien (regression).
doi sanh 3 mo hinh: LinearRegression (GLM), RandomForestRegressor (RF), LGBMRegressor (GBT).
"""

import logging
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from src.config import RANDOM_SEED
from src.modeling.metrics import evaluate_regression_metrics
from src.modeling.preprocessor import DatasetBundle

logger = logging.getLogger(__name__)


@dataclass
class RegressionResult:
    """ket qua huan luyen, du bao va chi so danh gia cho 3 mo hinh hoi quy."""

    models: dict[str, Any]
    val_preds: dict[str, np.ndarray]
    test_preds: dict[str, np.ndarray]
    live_preds: dict[str, np.ndarray] | None
    test_metrics: list[dict[str, Any]]


def build_regression_models(random_state: int = RANDOM_SEED) -> dict[str, tuple[str, str, Any]]:
    """khoi tao 3 mo hinh hoi quy theo cau hinh chuan cua phan he modeling."""
    return {
        "pred_reg_linear": (
            "Linear Regression (GLM)",
            "Baseline (L7) / GLM (PLOS ONE 2025)",
            LinearRegression(),
        ),
        "pred_reg_rf": (
            "Random Forest Regressor",
            "Tree Ensemble (L7) / RF (PLOS ONE 2025)",
            RandomForestRegressor(
                n_estimators=100,
                max_depth=12,
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
        "pred_reg_lgbm": (
            "LightGBM Regressor",
            "PLOS ONE 2025 SOTA (F-DEA-GBT)",
            LGBMRegressor(
                n_estimators=150,
                max_depth=8,
                learning_rate=0.05,
                random_state=random_state,
                n_jobs=-1,
                verbose=-1,
            ),
        ),
    }


def train_and_evaluate_regression(
    bundle: DatasetBundle,
    random_state: int = RANDOM_SEED,
) -> RegressionResult:
    """huan luyen 3 mo hinh hoi quy tren train da purge va danh gia tren test."""
    specs = build_regression_models(random_state=random_state)
    models: dict[str, Any] = {}
    val_preds: dict[str, np.ndarray] = {}
    test_preds: dict[str, np.ndarray] = {}
    live_preds: dict[str, np.ndarray] | None = {} if bundle.x_live is not None else None
    test_metrics: list[dict[str, Any]] = []

    for pred_col, (model_name, paper_ref, estimator) in specs.items():
        t0 = time.perf_counter()
        estimator.fit(bundle.x_train, bundle.y_train_reg)
        train_time_sec = time.perf_counter() - t0

        val_preds[pred_col] = estimator.predict(bundle.x_val)
        test_pred = estimator.predict(bundle.x_test)
        test_preds[pred_col] = test_pred
        if live_preds is not None and bundle.x_live is not None:
            live_preds[pred_col] = estimator.predict(bundle.x_live)

        metrics = evaluate_regression_metrics(bundle.y_test_reg, test_pred)
        models[pred_col] = estimator
        logger.info(
            "[MODELING] %s | RMSE=%.6f MAE=%.6f sMAPE=%.2f%% R2=%.4f Pearson=%.4f (%.2fs)",
            model_name,
            metrics["rmse"],
            metrics["mae"],
            metrics["smape"],
            metrics["r2"],
            metrics["pearson_corr"],
            train_time_sec,
        )

        test_metrics.append(
            {
                "model_name": model_name,
                "task_type": "Regression",
                "paper_reference": paper_ref,
                "rmse": metrics["rmse"],
                "mae": metrics["mae"],
                "smape": metrics["smape"],
                "r2": metrics["r2"],
                "pearson_corr": metrics["pearson_corr"],
                "accuracy": None,
                "precision_at_50": None,
                "precision_at_55": None,
                "recall_at_55": None,
                "f1_at_55": None,
                "roc_auc": None,
                "train_time_sec": round(train_time_sec, 4),
            }
        )

    return RegressionResult(
        models=models,
        val_preds=val_preds,
        test_preds=test_preds,
        live_preds=live_preds,
        test_metrics=test_metrics,
    )
