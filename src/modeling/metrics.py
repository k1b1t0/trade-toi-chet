"""
tinh toan cac chi so danh gia cho mo hinh hoi quy (regression).
bao gom rmse, mae, smape an toan chia cho 0, r2 va tuong quan pearson.
"""

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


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
