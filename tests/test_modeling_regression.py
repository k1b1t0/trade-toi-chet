"""
bo kiem thu cho nhanh regression (buoc 2) trong phan he modeling.
kiem tra chi so danh gia (rmse, mae, smape, r2, pearson) va du bao 3 mo hinh.
"""

import numpy as np
import pandas as pd

from src.modeling.constants import FEATURE_COLS, TARGET_CLF_COL, TARGET_REG_COL
from src.modeling.metrics import compute_smape, evaluate_regression_metrics
from src.modeling.preprocessor import prepare_model_data
from src.modeling.regression import train_and_evaluate_regression


def test_compute_smape_zero_safe() -> None:
    """kiem tra smape khong chia cho 0 khi target_return_10d va du bao deu bang 0."""
    y_true = np.array([0.0, 0.0, 0.1])
    y_pred = np.array([0.0, 0.0, 0.1])
    smape = compute_smape(y_true, y_pred)
    assert np.isfinite(smape)
    assert smape == 0.0


def test_evaluate_regression_metrics_values() -> None:
    """kiem tra tinh toan dung cac chi so rmse, mae, smape, r2, pearson."""
    y_true = np.array([0.01, 0.02, 0.03, 0.04])
    y_pred = np.array([0.01, 0.02, 0.03, 0.04])
    metrics = evaluate_regression_metrics(y_true, y_pred)

    assert metrics["rmse"] == 0.0
    assert metrics["mae"] == 0.0
    assert metrics["smape"] == 0.0
    assert metrics["r2"] == 1.0
    assert abs(metrics["pearson_corr"] - 1.0) < 1e-9


def _create_regression_mock_df(n_per_ticker: int = 80) -> pd.DataFrame:
    """tao du lieu gia lap co quan he tuyen tinh + nhieu cho bai toan hoi quy."""
    rng = np.random.default_rng(42)
    records = []
    for ticker in ["FPT", "VNM"]:
        dates = pd.date_range("2023-01-01", periods=n_per_ticker, freq="D")
        for i, dt in enumerate(dates):
            if i < 50:
                split = "train"
            elif i < 65:
                split = "validation"
            elif i < 75:
                split = "test"
            else:
                split = "live"

            signal = float(rng.normal(0.0, 0.02))
            target = 0.5 * signal + float(rng.normal(0.0, 0.005))
            row = {
                "date": dt,
                "ticker": ticker,
                "sector": "Tech" if ticker == "FPT" else "Consumer",
                "split": split,
                "close": 100.0 + i,
                TARGET_REG_COL: np.nan if split == "live" else target,
                TARGET_CLF_COL: 0 if split == "live" else int(target > 0.015),
            }
            for idx, col in enumerate(FEATURE_COLS):
                row[col] = signal if idx == 0 else float(rng.normal(0.0, 1.0))
            records.append(row)
    return pd.DataFrame(records)


def test_train_and_evaluate_regression_pipeline() -> None:
    """kiem tra huan luyen va du bao 3 mo hinh hoi quy tren val, test, live."""
    df = _create_regression_mock_df(n_per_ticker=80)
    bundle = prepare_model_data(df, purge_window=10)
    result = train_and_evaluate_regression(bundle)

    expected_cols = ["pred_reg_linear", "pred_reg_rf", "pred_reg_lgbm"]
    assert list(result.models.keys()) == expected_cols
    assert list(result.val_preds.keys()) == expected_cols
    assert list(result.test_preds.keys()) == expected_cols
    assert result.live_preds is not None
    assert list(result.live_preds.keys()) == expected_cols

    for col in expected_cols:
        assert result.val_preds[col].shape == (30,)
        assert result.test_preds[col].shape == (20,)
        assert result.live_preds[col].shape == (10,)
        assert np.isfinite(result.test_preds[col]).all()

    assert len(result.test_metrics) == 3
    for row in result.test_metrics:
        assert row["task_type"] == "Regression"
        for key in ["rmse", "mae", "smape", "r2", "pearson_corr", "train_time_sec"]:
            assert np.isfinite(row[key])
