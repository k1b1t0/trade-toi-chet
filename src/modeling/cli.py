"""
giao dien dong lenh (cli) de chay doc lap package src.modeling.
cach chay: uv run python -m src.modeling.cli
"""

import argparse
import logging
import time
from pathlib import Path

import pandas as pd

from src.config import DATA_PROCESSED_DIR
from src.modeling.exporter import train_and_evaluate_all_models


def main() -> None:
    """diem khoi chay cli cho pipeline huan luyen va danh gia mo hinh ml."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="TradeToiChet — ML Modeling & SOTA Benchmark CLI")
    parser.add_argument(
        "--features-path",
        type=Path,
        default=DATA_PROCESSED_DIR / "features_all.parquet",
        help="Path to input features_all.parquet",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DATA_PROCESSED_DIR,
        help="Directory to save predictions.parquet, sota_benchmark.csv, feature_importance.csv",
    )
    args = parser.parse_args()

    t0 = time.time()
    print("=== [MODELING] Starting ML Training & SOTA Benchmark Pipeline ===")
    train_and_evaluate_all_models(features_path=args.features_path, processed_dir=args.output_dir)

    bench = pd.read_csv(args.output_dir / "sota_benchmark.csv")
    print(bench[["model_name", "task_type", "rmse", "precision_at_55", "roc_auc"]].to_string(index=False))
    print(f"=== [MODELING] Pipeline completed successfully in {time.time() - t0:.2f}s ===")


if __name__ == "__main__":
    main()
