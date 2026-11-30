"""
bo kiem thu cho nhanh classification & sota (buoc 3) trong phan he modeling.
kiem tra chi so danh gia (acc, p@50, p@55, r@55, f1@55, auc) va 5 mo hinh.
"""

import numpy as np
import pandas as pd

from src.modeling.classification import train_and_evaluate_classification
from src.modeling.constants import FEATURE_COLS, TARGET_CLF_COL, TARGET_REG_COL
from src.modeling.metrics import evaluate_classification_metrics
from src.modeling.preprocessor import prepare_model_data


def test_evaluate_classification_metrics_values() -> None:
    """kiem tra tinh dung cac chi so phan loai tai nguong 0.50 va 0.55."""
    y_true = np.array([0, 0, 1, 1])
    y_proba = np.array([0.10, 0.52, 0.60, 0.90])
    metrics = evaluate_classification_metrics(y_true, y_proba)

    assert abs(metrics["accuracy"] - 0.75) < 1e-9
    assert abs(metrics["precision_at_50"] - (2.0 / 3.0)) < 1e-9
    assert abs(metrics["precision_at_55"] - 1.0) < 1e-9
    assert abs(metrics["recall_at_55"] - 1.0) < 1e-9
    assert abs(metrics["f1_at_55"] - 1.0) < 1e-9
    assert abs(metrics["roc_auc"] - 1.0) < 1e-9


def test_evaluate_classification_metrics_edge_cases() -> None:
    """kiem tra truong hop chi co 1 lop hoac khong co du bao duong o nguong 0.55."""
    y_true = np.array([0, 0, 0, 0])
    y_proba = np.array([0.1, 0.2, 0.3, 0.4])
    metrics = evaluate_classification_metrics(y_true, y_proba)

    assert metrics["roc_auc"] == 0.5
    assert metrics["precision_at_55"] == 0.0
    assert metrics["recall_at_55"] == 0.0
    assert metrics["f1_at_55"] == 0.0


def _create_classification_mock_df(n_per_ticker: int = 100) -> pd.DataFrame:
    """tao du lieu gia lap can bang 2 lop phuc vu kiem thu 5 mo hinh phan loai."""
    rng = np.random.default_rng(42)
    records = []
    for ticker in ["FPT", "VNM"]:
        dates = pd.date_range("2023-01-01", periods=n_per_ticker, freq="D")
        for i, dt in enumerate(dates):
            if i < 60:
                split = "train"
            elif i < 75:
                split = "validation"
            elif i < 90:
                split = "test"
            else:
                split = "live"

            signal = float(rng.normal(0.0, 1.0))
            target_cls = int(signal + rng.normal(0.0, 0.3) > 0.0)
            target_ret = 0.03 if target_cls == 1 else -0.01
            row = {
                "date": dt,
                "ticker": ticker,
                "sector": "Tech" if ticker == "FPT" else "Consumer",
                "split": split,
                "close": 100.0 + i,
                TARGET_REG_COL: np.nan if split == "live" else target_ret,
                TARGET_CLF_COL: 0 if split == "live" else target_cls,
            }
            for idx, col in enumerate(FEATURE_COLS):
                row[col] = signal if idx == 0 else float(rng.normal(0.0, 1.0))
            records.append(row)
    return pd.DataFrame(records)


def test_train_and_evaluate_classification_pipeline() -> None:
    """kiem tra huan luyen va trich xuat xac suat 5 mo hinh tren val, test, live."""
    df = _create_classification_mock_df(n_per_ticker=100)
    bundle = prepare_model_data(df, purge_window=10)
    result = train_and_evaluate_classification(bundle)

    expected_cols = [
        "proba_logistic",
        "proba_dt",
        "proba_rf",
        "proba_lgbm",
        "proba_mlp_sota",
    ]
    assert list(result.models.keys()) == expected_cols
    assert list(result.val_probas.keys()) == expected_cols
    assert list(result.test_probas.keys()) == expected_cols
    assert result.live_probas is not None
    assert list(result.live_probas.keys()) == expected_cols

    for col in expected_cols:
        assert result.val_probas[col].shape == (30,)
        assert result.test_probas[col].shape == (30,)
        assert result.live_probas[col].shape == (20,)
        for arr in (result.val_probas[col], result.test_probas[col], result.live_probas[col]):
            assert np.isfinite(arr).all()
            assert (arr >= 0.0).all() and (arr <= 1.0).all()

    assert len(result.test_metrics) == 5
    metric_keys = [
        "accuracy",
        "precision_at_50",
        "precision_at_55",
        "recall_at_55",
        "f1_at_55",
        "roc_auc",
        "train_time_sec",
    ]
    for row in result.test_metrics:
        assert row["task_type"] == "Classification"
        for key in metric_keys:
            assert np.isfinite(row[key])
