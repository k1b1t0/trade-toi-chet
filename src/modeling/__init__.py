"""
sub-package modeling: huan luyen mo hinh hoc may va doi sanh voi paper sota.
xuat ban cac ham chuan bi du lieu, tien xu ly va huan luyen he thong.
"""

from pathlib import Path

from src.modeling.classification import (
    ClassificationResult,
    build_classification_models,
    train_and_evaluate_classification,
)
from src.modeling.constants import (
    FEATURE_COLS,
    METADATA_COLS,
    PURGE_WINDOW_SESSIONS,
    TARGET_CLF_COL,
    TARGET_REG_COL,
)
from src.modeling.dataset import (
    load_feature_dataset,
    purge_train_tail,
    split_temporal_dataset,
)
from src.modeling.metrics import (
    evaluate_classification_metrics,
    evaluate_regression_metrics,
)
from src.modeling.preprocessor import (
    DataPreprocessor,
    DatasetBundle,
    prepare_model_data,
)
from src.modeling.regression import (
    RegressionResult,
    build_regression_models,
    train_and_evaluate_regression,
)


def train_and_evaluate_all_models(features_path: Path, processed_dir: Path) -> None:
    """entrypoint huan luyen toan bo mo hinh theo hop dong api_contracts."""
    raise NotImplementedError("Step 3 completed: regression and classification models ready.")


__all__ = [
    "FEATURE_COLS",
    "METADATA_COLS",
    "PURGE_WINDOW_SESSIONS",
    "TARGET_CLF_COL",
    "TARGET_REG_COL",
    "ClassificationResult",
    "DataPreprocessor",
    "DatasetBundle",
    "RegressionResult",
    "build_classification_models",
    "build_regression_models",
    "evaluate_classification_metrics",
    "evaluate_regression_metrics",
    "load_feature_dataset",
    "prepare_model_data",
    "purge_train_tail",
    "split_temporal_dataset",
    "train_and_evaluate_all_models",
    "train_and_evaluate_classification",
    "train_and_evaluate_regression",
]
