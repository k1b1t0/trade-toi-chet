"""
bo kiem thu hop dong du lieu (data contract tests) cho phan he 03 tren du lieu that.
dung features_all.parquet tu data/raw roi chay modeling, doi chieu 3 file dau ra voi API_CONTRACTS.md (muc 4).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import DATA_RAW_DIR, VN30_TICKERS
from src.modeling import train_and_evaluate_all_models
from src.processing import build_feature_dataset

# danh sach cot chep nguyen van tu API_CONTRACTS.md, khong import tu code de kiem chung doc lap
PREDICTION_COLS: list[str] = [
    "date", "ticker", "sector", "split", "close",
    "target_return_10d", "target_class", "max_high_next_10d", "min_low_next_10d", "vnindex_return_1d",
    "pred_reg_linear", "pred_reg_rf", "pred_reg_lgbm",
    "proba_logistic", "proba_dt", "proba_rf", "proba_lgbm", "proba_mlp_sota",
]
BENCHMARK_COLS: list[str] = [
    "model_name", "task_type", "paper_reference", "rmse", "mae", "smape", "r2", "pearson_corr",
    "accuracy", "precision_at_50", "precision_at_55", "recall_at_55", "f1_at_55", "roc_auc", "train_time_sec",
]
IMPORTANCE_COLS: list[str] = ["feature_name", "importance_rf", "importance_lgbm", "feature_group"]
FEATURE_GROUPS: set[str] = {"Technical", "Macro", "Sentiment", "LagReturn", "Volume", "Seasonality"}


@pytest.fixture(scope="module")
def modeling_outputs(tmp_path_factory: pytest.TempPathFactory) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """dung bang dac trung that tu data/raw va chay toan bo phan he modeling vao thu muc tam."""
    out_dir: Path = tmp_path_factory.mktemp("modeling_real")
    features = build_feature_dataset(DATA_RAW_DIR, out_dir)
    train_and_evaluate_all_models(out_dir / "features_all.parquet", out_dir)
    pred = pd.read_parquet(out_dir / "predictions.parquet")
    bench = pd.read_csv(out_dir / "sota_benchmark.csv")
    fi = pd.read_csv(out_dir / "feature_importance.csv")
    expected_rows = int(features["split"].isin(["validation", "test", "live"]).sum())
    assert len(pred) == expected_rows
    return pred, bench, fi


def test_predictions_real_contract(modeling_outputs: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]) -> None:
    """predictions.parquet: dung thu tu cot, dtype, du 3 tap va xac suat hop le."""
    pred, _, _ = modeling_outputs
    assert pred.columns.tolist() == PREDICTION_COLS
    assert pd.api.types.is_datetime64_any_dtype(pred["date"])
    assert set(pred["split"].unique()) == {"validation", "test", "live"}
    assert set(pred["ticker"].unique()) == set(VN30_TICKERS)
    assert len(pred[pred["split"] == "live"]) == 10 * len(VN30_TICKERS)

    model_cols = [c for c in PREDICTION_COLS if c.startswith(("pred_", "proba_"))]
    assert all(str(pred[c].dtype) == "float64" for c in model_cols)
    assert int(pred[model_cols].isna().sum().sum()) == 0
    proba = pred[[c for c in model_cols if c.startswith("proba_")]].to_numpy()
    assert bool(((proba >= 0.0) & (proba <= 1.0)).all())
    # dong live chua co nhan, cac tap con lai phai du nhan
    assert pred.loc[pred["split"] == "live", "target_return_10d"].isna().all()
    assert pred.loc[pred["split"] != "live", ["target_return_10d", "target_class"]].notna().all().all()


def test_sota_benchmark_real_contract(modeling_outputs: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]) -> None:
    """sota_benchmark.csv: 3 dong hoi quy + 5 dong phan loai, chi so nam trong mien gia tri hop le."""
    _, bench, _ = modeling_outputs
    assert bench.columns.tolist() == BENCHMARK_COLS
    assert bench["task_type"].value_counts().to_dict() == {"Classification": 5, "Regression": 3}

    reg = bench[bench["task_type"] == "Regression"]
    assert (reg[["rmse", "mae", "smape"]] > 0.0).all().all()
    assert reg["pearson_corr"].between(-1.0, 1.0).all()

    clf = bench[bench["task_type"] == "Classification"]
    rate_cols = ["accuracy", "precision_at_50", "precision_at_55", "recall_at_55", "f1_at_55", "roc_auc"]
    assert clf[rate_cols].notna().all().all()
    assert ((clf[rate_cols] >= 0.0) & (clf[rate_cols] <= 1.0)).all().all()
    assert (bench["train_time_sec"] > 0.0).all()


def test_feature_importance_real_contract(modeling_outputs: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]) -> None:
    """feature_importance.csv: 34 dac trung, tong do quan trong = 1.0, dung 6 nhom nghiep vu."""
    _, _, fi = modeling_outputs
    assert fi.columns.tolist() == IMPORTANCE_COLS
    assert len(fi) == 34
    assert fi["feature_name"].is_unique
    assert np.isclose(fi["importance_rf"].sum(), 1.0)
    assert np.isclose(fi["importance_lgbm"].sum(), 1.0)
    assert set(fi["feature_group"]) == FEATURE_GROUPS
