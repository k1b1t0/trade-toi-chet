"""
cli sinh toan bo 9 file du lieu mau chuan hop dong vao data/processed/.
cach chay: uv run python -m scripts.generate_mock_data
muc dich: ca nhom code song song tren schema ngay tu ngay 1 khi phan he 02 chua merge.
"""

import argparse
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd

from scripts.mock_backtest_outputs import build_mock_backtest_outputs
from scripts.mock_features import build_mock_features
from scripts.mock_graph_outputs import build_mock_graph_outputs
from scripts.mock_model_outputs import build_mock_model_outputs
from src.config import DATA_PROCESSED_DIR, DATA_RAW_DIR

MOCK_FILE_NAMES: list[str] = [
    "features_all.parquet",
    "clusters_pca.csv",
    "graph_pagerank.csv",
    "predictions.parquet",
    "sota_benchmark.csv",
    "feature_importance.csv",
    "threshold_tuning.csv",
    "backtest_summary.csv",
    "equity_curve.parquet",
]


def build_all(raw_dir: Path, processed_dir: Path) -> dict[str, Path]:
    """sinh day du 9 file mau theo thu tu tang 2 -> 3 -> 4 va tra bang duong dan."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {name: processed_dir / name for name in MOCK_FILE_NAMES}
    total = time.perf_counter()

    t0 = time.perf_counter()
    features = build_mock_features(raw_dir, processed_dir)
    print(f"[DASHBOARD] features_all.parquet {features.shape} in {time.perf_counter() - t0:.2f}s")

    t0 = time.perf_counter()
    build_mock_graph_outputs(features, processed_dir)
    print(f"[DASHBOARD] clusters_pca.csv + graph_pagerank.csv in {time.perf_counter() - t0:.2f}s")

    t0 = time.perf_counter()
    build_mock_model_outputs(features, processed_dir)
    print(f"[DASHBOARD] predictions + sota_benchmark + feature_importance in {time.perf_counter() - t0:.2f}s")

    t0 = time.perf_counter()
    predictions = pd.read_parquet(paths["predictions.parquet"])
    build_mock_backtest_outputs(predictions, raw_dir, processed_dir)
    print(f"[DASHBOARD] threshold_tuning + backtest_summary + equity_curve in {time.perf_counter() - t0:.2f}s")

    print(f"[DASHBOARD] mock generation finished: 9 files in {time.perf_counter() - total:.2f}s")
    return paths


def main() -> None:
    """diem khoi chay cli sinh du lieu mau cho ca nhom."""
    parser = argparse.ArgumentParser(
        description="TradeToiChet — generate contract-compliant mock datasets"
    )
    parser.add_argument("--raw-dir", type=Path, default=DATA_RAW_DIR, help="Directory of real raw parquet")
    parser.add_argument("--output-dir", type=Path, default=DATA_PROCESSED_DIR, help="Output directory")
    args = parser.parse_args()

    print(f"=== [DASHBOARD] generating mock data into {args.output_dir} ===")
    paths = build_all(args.raw_dir, args.output_dir)
    for name, path in paths.items():
        print(f"[DASHBOARD] -> {name} ({path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
