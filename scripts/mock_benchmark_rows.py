"""
du lieu gia lap bang sota_benchmark.csv: 8 dong metric theo dung ten mo hinh cua phan he 03.
"""


# (ten, tham chieu paper, rmse, mae, smape, r2, pearson, giay huan luyen) nhanh regression
_MOCK_REG_ROWS: list[tuple[str, str, float, float, float, float, float, float]] = [
    ("Linear Regression (GLM)", "Baseline (L7) / GLM (PLOS ONE 2025)", 0.1052, 0.0821, 148.73, 0.021, 0.148, 0.42),
    ("Random Forest Regressor", "Tree Ensemble (L7) / RF (PLOS ONE 2025)", 0.0978, 0.0754, 139.21, 0.089, 0.302, 5.86),
    ("LightGBM Regressor", "PLOS ONE 2025 SOTA (F-DEA-GBT)", 0.0951, 0.0731, 136.84, 0.112, 0.338, 3.42),
]

# (ten, tham chieu, acc, p50, p55, r55, f1, auc, giay huan luyen) nhanh classification
_MOCK_CLF_ROWS: list[tuple[str, str, float, float, float, float, float, float, float]] = [
    ("Logistic Regression", "Baseline (L7)", 0.5568, 0.5324, 0.5512, 0.3218, 0.4021, 0.5834, 0.81),
    ("Decision Tree (depth=10)", "SMA Zoomcamp M3", 0.5241, 0.5112, 0.5280, 0.3037, 0.3852, 0.5451, 1.24),
    ("Random Forest Classifier", "Tree Ensemble (L7) / RF (PLOS ONE 2025)", 0.5784, 0.5587, 0.5841, 0.3411, 0.4315, 0.6138, 6.44),
    ("LightGBM Classifier", "PLOS ONE 2025 SOTA (F-DEA-GBT)", 0.5912, 0.5734, 0.6014, 0.3566, 0.4522, 0.6357, 3.91),
    ("MLP Neural Net (SOTA)", "PLOS ONE 2025 (DANN)", 0.5688, 0.5496, 0.5733, 0.3358, 0.4247, 0.6209, 9.72),
]


def build_benchmark_rows() -> list[dict[str, object]]:
    """mo rong cac tuple metric thanh dong chuan hoa theo BENCHMARK_COLS."""
    none_clf: dict[str, object] = {
        "accuracy": None, "precision_at_50": None, "precision_at_55": None,
        "recall_at_55": None, "f1_at_55": None, "roc_auc": None,
    }
    none_reg: dict[str, object] = {
        "rmse": None, "mae": None, "smape": None, "r2": None, "pearson_corr": None,
    }
    rows: list[dict[str, object]] = []
    for name, ref, rmse, mae, smape, r2, pearson, t_sec in _MOCK_REG_ROWS:
        rows.append({
            "model_name": name, "task_type": "Regression", "paper_reference": ref,
            "rmse": rmse, "mae": mae, "smape": smape, "r2": r2,
            "pearson_corr": pearson, "train_time_sec": t_sec, **none_clf,
        })
    for name, ref, acc, p50, p55, r55, f1, auc, t_sec in _MOCK_CLF_ROWS:
        rows.append({
            "model_name": name, "task_type": "Classification", "paper_reference": ref,
            "accuracy": acc, "precision_at_50": p50, "precision_at_55": p55,
            "recall_at_55": r55, "f1_at_55": f1, "roc_auc": auc,
            "train_time_sec": t_sec, **none_reg,
        })
    return rows
