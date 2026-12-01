"""
bo kiem thu xuat 3 file chuan hop dong (buoc 4) trong phan he modeling.
kiem tra predictions.parquet, sota_benchmark.csv va feature_importance.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.modeling import (
    FEATURE_COLS,
    FEATURE_GROUP_MAP,
    TARGET_CLF_COL,
    TARGET_REG_COL,
    train_and_evaluate_all_models,
)


def test_feature_group_map_complete() -> None:
    """kiem tra toan bo 34 dac trung deu duoc anh xa sang nhom hop le."""
    valid_groups = {"Technical", "Macro", "Sentiment", "LagReturn", "Volume", "Seasonality"}
    assert set(FEATURE_COLS) == set(FEATURE_GROUP_MAP.keys())
    assert set(FEATURE_GROUP_MAP.values()).issubset(valid_groups)


def _write_mock_features_parquet(path: Path, n_per_ticker: int = 100) -> None:
    """tao file features_all.parquet gia lap day du cac cot theo hop dong."""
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
            close_px = 100.0 + i
            row = {
                "date": dt,
                "ticker": ticker,
                "sector": "Technology" if ticker == "FPT" else "Consumer",
                "split": split,
                "close": close_px,
                TARGET_REG_COL: np.nan if split == "live" else target_ret,
                TARGET_CLF_COL: 0 if split == "live" else target_cls,
                "max_high_next_10d": np.nan if split == "live" else close_px * 1.05,
                "min_low_next_10d": np.nan if split == "live" else close_px * 0.96,
            }
            for idx, col in enumerate(FEATURE_COLS):
                row[col] = signal if idx == 0 else float(rng.normal(0.0, 1.0))
            records.append(row)
    pd.DataFrame(records).to_parquet(path, index=False)


def test_train_and_evaluate_all_models_contracts(tmp_path: Path) -> None:
    """kiem tra chay pipeline va xac thuc schema 3 file dau ra theo api_contracts."""
    features_path = tmp_path / "features_all.parquet"
    processed_dir = tmp_path / "processed"
    _write_mock_features_parquet(features_path, n_per_ticker=100)

    train_and_evaluate_all_models(features_path=features_path, processed_dir=processed_dir)

    pred_path = processed_dir / "predictions.parquet"
    bench_path = processed_dir / "sota_benchmark.csv"
    fi_path = processed_dir / "feature_importance.csv"
    assert pred_path.exists()
    assert bench_path.exists()
    assert fi_path.exists()

    pred = pd.read_parquet(pred_path)
    req_pred_cols = [
        "date", "ticker", "sector", "split", "close",
        "target_return_10d", "target_class", "max_high_next_10d",
        "min_low_next_10d", "vnindex_return_1d",
        "pred_reg_linear", "pred_reg_rf", "pred_reg_lgbm",
        "proba_logistic", "proba_dt", "proba_rf", "proba_lgbm", "proba_mlp_sota",
    ]
    assert all(c in pred.columns for c in req_pred_cols)
    assert set(pred["split"].unique()) == {"validation", "test", "live"}
    assert len(pred) == 80  # (15 val + 15 test + 10 live) * 2 tickers

    bench = pd.read_csv(bench_path)
    assert len(bench) == 8
    assert (bench["task_type"] == "Regression").sum() == 3
    assert (bench["task_type"] == "Classification").sum() == 5
    req_bench_cols = [
        "model_name", "task_type", "paper_reference", "rmse", "mae", "smape",
        "r2", "accuracy", "precision_at_50", "precision_at_55",
        "recall_at_55", "f1_at_55", "roc_auc", "train_time_sec",
    ]
    assert all(c in bench.columns for c in req_bench_cols)

    fi = pd.read_csv(fi_path)
    assert len(fi) == len(FEATURE_COLS)
    assert abs(float(fi["importance_rf"].sum()) - 1.0) < 1e-6
    assert abs(float(fi["importance_lgbm"].sum()) - 1.0) < 1e-6
    assert not fi["feature_group"].isna().any()
