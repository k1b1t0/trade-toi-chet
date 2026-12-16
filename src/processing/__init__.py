"""
package xu ly, ky nghe dac trung, phan cum pca va do thi pagerank (phan he 02).
export 2 entrypoint chuan hop dong cho main.py va cac phan he phia sau.
"""

from pathlib import Path

import pandas as pd

from src.processing.graph_pagerank import build_graph_pagerank
from src.processing.indicators import compute_technical_indicators
from src.processing.labels import add_targets_and_splits
from src.processing.loader import load_and_merge_raw_data
from src.processing.pca_clustering import build_pca_clusters


def build_feature_dataset(raw_dir: Path, processed_dir: Path) -> pd.DataFrame:
    """doc 3 file raw, lam sach, tinh 25+ dac trung, giu 10 phien live va luu features_all."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    merged = load_and_merge_raw_data(raw_dir)
    featured = compute_technical_indicators(merged)
    final_df = add_targets_and_splits(featured)
    final_df.to_parquet(processed_dir / "features_all.parquet", index=False)
    return final_df


def run_eda_and_graph_analysis(features_path: Path, processed_dir: Path) -> None:
    """tinh phan cum pca/k-means va do thi tuong quan pagerank tren tap <= 2024-12-31."""
    if not features_path.exists():
        raise FileNotFoundError(f"Feature dataset not found: {features_path}")
    df_features = pd.read_parquet(features_path)
    build_pca_clusters(df_features, processed_dir)
    build_graph_pagerank(df_features, processed_dir)


__all__ = [
    "build_feature_dataset",
    "run_eda_and_graph_analysis",
]
