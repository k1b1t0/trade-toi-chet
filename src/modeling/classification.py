"""
huan luyen va danh gia nhanh 2: phan loai xu huong (classification & sota).
doi sanh 5 mo hinh: Logistic, DecisionTree, RandomForest, LightGBM, MLPClassifier.
"""

import logging
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

from src.config import RANDOM_SEED
from src.modeling.metrics import evaluate_classification_metrics
from src.modeling.preprocessor import DatasetBundle

logger = logging.getLogger(__name__)


@dataclass
class ClassificationResult:
    """ket qua huan luyen, xac suat du bao va chi so danh gia cho 5 mo hinh phan loai."""

    models: dict[str, Any]
    val_probas: dict[str, np.ndarray]
    test_probas: dict[str, np.ndarray]
    live_probas: dict[str, np.ndarray] | None
    test_metrics: list[dict[str, Any]]


def build_classification_models(
    random_state: int = RANDOM_SEED,
) -> dict[str, tuple[str, str, Any]]:
    """khoi tao 5 mo hinh phan loai theo cau hinh chuan cua phan he modeling."""
    return {
        "proba_logistic": ("Logistic Regression", "Baseline (L7)", LogisticRegression(max_iter=1000, random_state=random_state)),
        "proba_dt": ("Decision Tree (depth=10)", "SMA Zoomcamp M3", DecisionTreeClassifier(max_depth=10, random_state=random_state)),
        "proba_rf": ("Random Forest Classifier", "Tree Ensemble (L7) / RF (PLOS ONE 2025)", RandomForestClassifier(n_estimators=100, max_depth=13, random_state=random_state, n_jobs=-1)),
        "proba_lgbm": ("LightGBM Classifier", "PLOS ONE 2025 SOTA (F-DEA-GBT)", LGBMClassifier(n_estimators=150, max_depth=8, learning_rate=0.05, random_state=random_state, n_jobs=-1, verbose=-1)),
        "proba_mlp_sota": ("MLP Neural Net (SOTA)", "PLOS ONE 2025 (DANN)", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200, early_stopping=True, random_state=random_state)),
    }


def _build_metric_row(
    model_name: str,
    paper_ref: str,
    metrics: dict[str, float],
    train_time_sec: float,
) -> dict[str, Any]:
    """dong goi dong ket qua chuan hoa cho bang sota_benchmark.csv."""
    return {
        "model_name": model_name,
        "task_type": "Classification",
        "paper_reference": paper_ref,
        "rmse": None,
        "mae": None,
        "smape": None,
        "r2": None,
        "pearson_corr": None,
        **metrics,
        "train_time_sec": round(train_time_sec, 4),
    }


def train_and_evaluate_classification(
    bundle: DatasetBundle,
    random_state: int = RANDOM_SEED,
) -> ClassificationResult:
    """huan luyen 5 mo hinh phan loai tren train da purge va danh gia tren test."""
    specs = build_classification_models(random_state=random_state)
    models: dict[str, Any] = {}
    val_probas: dict[str, np.ndarray] = {}
    test_probas: dict[str, np.ndarray] = {}
    live_probas: dict[str, np.ndarray] | None = {} if bundle.x_live is not None else None
    test_metrics: list[dict[str, Any]] = []

    for proba_col, (model_name, paper_ref, estimator) in specs.items():
        t0 = time.perf_counter()
        estimator.fit(bundle.x_train, bundle.y_train_clf)
        train_time_sec = time.perf_counter() - t0

        val_probas[proba_col] = np.asarray(estimator.predict_proba(bundle.x_val)[:, 1], dtype=float)
        test_proba = np.asarray(estimator.predict_proba(bundle.x_test)[:, 1], dtype=float)
        test_probas[proba_col] = test_proba
        if live_probas is not None and bundle.x_live is not None:
            live_probas[proba_col] = np.asarray(
                estimator.predict_proba(bundle.x_live)[:, 1], dtype=float
            )

        metrics = evaluate_classification_metrics(bundle.y_test_clf, test_proba)
        models[proba_col] = estimator
        logger.info(
            "[MODELING] %s | Acc=%.4f P@50=%.4f P@55=%.4f R@55=%.4f F1@55=%.4f AUC=%.4f (%.2fs)",
            model_name,
            metrics["accuracy"],
            metrics["precision_at_50"],
            metrics["precision_at_55"],
            metrics["recall_at_55"],
            metrics["f1_at_55"],
            metrics["roc_auc"],
            train_time_sec,
        )
        test_metrics.append(_build_metric_row(model_name, paper_ref, metrics, train_time_sec))

    return ClassificationResult(
        models=models,
        val_probas=val_probas,
        test_probas=test_probas,
        live_probas=live_probas,
        test_metrics=test_metrics,
    )
