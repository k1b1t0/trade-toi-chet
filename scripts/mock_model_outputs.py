"""
sinh predictions.parquet, sota_benchmark.csv va feature_importance.csv gia lap.
giu dung 100% ten mo hinh, tham chieu paper va thu tu cot nhu phan he 03 that.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.mock_benchmark_rows import build_benchmark_rows
from src.config import RANDOM_SEED
from src.modeling.constants import FEATURE_COLS, FEATURE_GROUP_MAP, METADATA_COLS
from src.modeling.exporter import BENCHMARK_COLS

PRED_REG_COLS: list[str] = ["pred_reg_linear", "pred_reg_rf", "pred_reg_lgbm"]
PRED_PROBA_COLS: list[str] = [
    "proba_logistic", "proba_dt", "proba_rf", "proba_lgbm", "proba_mlp_sota",
]
PREDICTION_SCHEMA_COLS: list[str] = METADATA_COLS + PRED_REG_COLS + PRED_PROBA_COLS

# (cot, do nhay theo target, do nhieu) cho nhanh regression gia lap
_REG_SPECS: list[tuple[str, float, float]] = [
    ("pred_reg_linear", 0.35, 0.060),
    ("pred_reg_rf", 0.62, 0.045),
    ("pred_reg_lgbm", 0.70, 0.038),
]
# (cot, do doc cong thuc sigmoid, do nhieu) cho nhanh classification gia lap
_PROBA_SPECS: list[tuple[str, float, float]] = [
    ("proba_logistic", 6.0, 1.60),
    ("proba_dt", 8.0, 3.20),
    ("proba_rf", 10.0, 1.10),
    ("proba_lgbm", 11.0, 0.90),
    ("proba_mlp_sota", 7.0, 2.30),
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """ham kich hoat sigmoid on dinh so hoc cho xac suat gia lap."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def build_mock_predictions(features: pd.DataFrame) -> pd.DataFrame:
    """ghep du bao gia lap cho 3 tap validation/test/live theo dung schema cua phan he 03."""
    base = features[features["split"].isin(["validation", "test", "live"])].copy()
    pred = base[METADATA_COLS].copy()

    rng = np.random.default_rng(RANDOM_SEED)
    known_signal = pred["target_return_10d"].fillna(0.0).to_numpy(dtype=float)
    live_mask = pred["split"].eq("live").to_numpy()
    extra = features[["date", "ticker", "return_5d", "sentiment_score"]]
    pred = pred.merge(extra, on=["date", "ticker"], how="left", sort=False)
    live_signal = (
        3.0 * pred["return_5d"].fillna(0.0).to_numpy(dtype=float)
        + 1.5 * pred["sentiment_score"].fillna(0.0).to_numpy(dtype=float)
    )
    signal = np.where(live_mask, live_signal, known_signal)

    for col, scale, noise in _REG_SPECS:
        pred[col] = np.clip(
            np.where(live_mask, 0.0, scale * known_signal) + rng.normal(0.0, noise, len(pred)),
            -0.25, 0.25,
        ).astype("float64")
    for col, slope, noise in _PROBA_SPECS:
        proba = _sigmoid(signal * slope + rng.normal(0.0, noise, len(pred)))
        pred[col] = np.clip(proba, 0.02, 0.98).astype("float64")
    return pred[PREDICTION_SCHEMA_COLS].sort_values(["date", "ticker"]).reset_index(drop=True)


def build_mock_feature_importance() -> pd.DataFrame:
    """sinh do quan tam dac trung bang dirichlet co dinh hat cho rf va lgbm."""
    rng = np.random.default_rng(RANDOM_SEED)
    frame = pd.DataFrame(
        {
            "feature_name": FEATURE_COLS,
            "importance_rf": rng.dirichlet(np.full(len(FEATURE_COLS), 2.0)),
            "importance_lgbm": rng.dirichlet(np.full(len(FEATURE_COLS), 2.5)),
            "feature_group": [FEATURE_GROUP_MAP[f] for f in FEATURE_COLS],
        }
    )
    frame["_total"] = frame["importance_rf"] + frame["importance_lgbm"]
    return frame.sort_values("_total", ascending=False).drop(columns="_total").reset_index(drop=True)


def build_mock_model_outputs(features: pd.DataFrame, processed_dir: Path) -> None:
    """xuat 3 file predictions.parquet, sota_benchmark.csv, feature_importance.csv."""
    processed_dir.mkdir(parents=True, exist_ok=True)

    predictions = build_mock_predictions(features)
    predictions.to_parquet(processed_dir / "predictions.parquet", index=False)

    benchmark = pd.DataFrame(build_benchmark_rows(), columns=BENCHMARK_COLS)
    benchmark.to_csv(processed_dir / "sota_benchmark.csv", index=False)

    importance = build_mock_feature_importance()
    importance.to_csv(processed_dir / "feature_importance.csv", index=False)
