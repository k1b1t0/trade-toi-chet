"""
tinh toan cac chi so danh gia cho mo hinh hoi quy (regression).
bao gom rmse, mae, smape an toan chia cho 0, r2 va tuong quan pearson.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)


def compute_smape(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    eps: float = 1e-8,
) -> float:
    """tinh chi so smape (%) va tranh chia cho 0 khi ca gia tri thuc va du bao bang 0."""
    numerator = 2.0 * np.abs(y_true - y_pred)
    denominator = np.abs(y_true) + np.abs(y_pred)
    ratio = np.where(denominator > eps, numerator / np.maximum(denominator, eps), 0.0)
    return float(np.mean(ratio) * 100.0)


def compute_pearson_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """tinh he so tuong quan pearson, tra ve 0.0 neu phuong sai bang 0."""
    if len(y_true) < 2:
        return 0.0
    if np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        return 0.0
    corr = np.corrcoef(y_true, y_pred)[0, 1]
    return 0.0 if np.isnan(corr) else float(corr)


def evaluate_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """tinh day du bo chi so danh gia hoi quy tren tap du lieu."""
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "smape": compute_smape(y_true, y_pred),
        "r2": float(r2_score(y_true, y_pred)),
        "pearson_corr": compute_pearson_corr(y_true, y_pred),
    }


def evaluate_classification_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
) -> dict[str, float]:
    """tinh day du bo chi so danh gia phan loai tai nguong 0.50 va 0.55."""
    pred_50 = (y_proba >= 0.50).astype(int)
    pred_55 = (y_proba >= 0.55).astype(int)
    auc = 0.5 if len(np.unique(y_true)) < 2 else float(roc_auc_score(y_true, y_proba))
    return {
        "accuracy": float(accuracy_score(y_true, pred_50)),
        "precision_at_50": float(precision_score(y_true, pred_50, zero_division=0)),
        "precision_at_55": float(precision_score(y_true, pred_55, zero_division=0)),
        "recall_at_55": float(recall_score(y_true, pred_55, zero_division=0)),
        "f1_at_55": float(f1_score(y_true, pred_55, zero_division=0)),
        "roc_auc": auc,
    }
