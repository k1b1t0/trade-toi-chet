"""
giao dien dong lenh (cli) de chay doc lap package src.processing.
cach chay: uv run python -m src.processing.cli
"""

import argparse
import logging
import time
from pathlib import Path

import pandas as pd

from src.config import DATA_PROCESSED_DIR, DATA_RAW_DIR
from src.processing import build_feature_dataset, run_eda_and_graph_analysis


def main() -> None:
    """diem khoi chay cli cho pipeline tich hop du lieu, eda, pca va pagerank."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        description="TradeToiChet — Data Processing, Feature Engineering & Graph CLI"
    )
    parser.add_argument("--raw-dir", type=Path, default=DATA_RAW_DIR, help="Raw parquet directory")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DATA_PROCESSED_DIR,
        help="Output directory for features_all.parquet, clusters_pca.csv, graph_pagerank.csv",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("=== [PROCESSING] Starting Feature Engineering, PCA & Graph Pipeline ===")
    features_df = build_feature_dataset(args.raw_dir, args.output_dir)
    features_path = args.output_dir / "features_all.parquet"
    run_eda_and_graph_analysis(features_path, args.output_dir)

    clusters = pd.read_csv(args.output_dir / "clusters_pca.csv")
    pagerank = pd.read_csv(args.output_dir / "graph_pagerank.csv")
    print(f"[PROCESSING] features_all.parquet: {features_df.shape}")
    print(f"[PROCESSING] clusters_pca.csv: {clusters.shape}")
    print(f"[PROCESSING] graph_pagerank.csv: {pagerank.shape}")
    print(f"=== [PROCESSING] Pipeline completed in {time.perf_counter() - t0:.2f}s ===")


if __name__ == "__main__":
    main()
