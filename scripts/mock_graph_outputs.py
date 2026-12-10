"""
sinh clusters_pca.csv va graph_pagerank.csv gia lap cho phan he 02.
chi dung du lieu lich su split train/validation (date <= 2024-12-31) de chong look-ahead.
"""

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from src.config import RANDOM_SEED, SECTOR_MAP

CORRELATION_EDGE_THRESHOLD: float = 0.6
N_TRADING_DAYS_YEAR: int = 252
N_CLUSTERS: int = 4

# ten cum gan theo thu tu sharpe giam dan (du lieu hien thi co dau tieng viet)
CLUSTER_NAMES_BY_SHARPE: list[str] = [
    "Cụm Tăng trưởng cao",
    "Cụm Cân bằng chung",
    "Cụm Phòng thủ ổn định",
    "Cụm Biến động đầu cơ",
]


def _build_cluster_frame(hist: pd.DataFrame) -> pd.DataFrame:
    """tinh pca 2d + k-means 4 cum tren thong ke loi nhuan/rui ro tung ma."""
    per_day = hist.groupby(["ticker", "date"])["return_1d"].mean().reset_index()
    agg = per_day.groupby("ticker")["return_1d"].agg(["mean", "std"])
    mean_annual_return = agg["mean"] * N_TRADING_DAYS_YEAR
    annual_volatility = agg["std"] * np.sqrt(N_TRADING_DAYS_YEAR)
    sharpe_hist = (mean_annual_return / annual_volatility.replace(0.0, np.nan)).fillna(0.0)

    extra = hist.groupby("ticker").agg(
        rsi_mean=("rsi_14", "mean"),
        natr_mean=("natr_14", "mean"),
        sentiment_mean=("sentiment_score", "mean"),
    )
    matrix = np.column_stack(
        [
            mean_annual_return.to_numpy(dtype=float),
            annual_volatility.to_numpy(dtype=float),
            sharpe_hist.to_numpy(dtype=float),
            extra["rsi_mean"].to_numpy(dtype=float),
            extra["natr_mean"].to_numpy(dtype=float),
        ]
    )
    standardized = (matrix - matrix.mean(axis=0)) / np.maximum(matrix.std(axis=0), 1e-9)

    pca = PCA(n_components=2, random_state=RANDOM_SEED)
    coords = pca.fit_transform(standardized)
    labels = KMeans(n_clusters=N_CLUSTERS, n_init=10, random_state=RANDOM_SEED).fit_predict(
        standardized
    )

    frame = pd.DataFrame(
        {
            "ticker": mean_annual_return.index,
            "sector": [SECTOR_MAP.get(t, "Unknown") for t in mean_annual_return.index],
            "mean_annual_return": mean_annual_return.to_numpy(dtype=float),
            "annual_volatility": annual_volatility.to_numpy(dtype=float),
            "sharpe_hist": sharpe_hist.to_numpy(dtype=float),
            "pca_1": coords[:, 0],
            "pca_2": coords[:, 1],
            "cluster_id": labels.astype("int64"),
        }
    )
    order = (
        frame.groupby("cluster_id")["sharpe_hist"].mean().sort_values(ascending=False).index
    )
    name_map = {int(cid): CLUSTER_NAMES_BY_SHARPE[pos] for pos, cid in enumerate(order)}
    frame["cluster_name"] = frame["cluster_id"].map(name_map).astype(str)
    return frame.sort_values("ticker").reset_index(drop=True)


def _build_pagerank_frame(hist: pd.DataFrame) -> pd.DataFrame:
    """dung do thi tuong quan pearson >= 0.6 va tinh pagerank + degree centrality."""
    pivot = hist.pivot_table(index="date", columns="ticker", values="return_1d")
    corr = pivot.corr()

    graph = nx.Graph()
    graph.add_nodes_from(corr.index.tolist())
    peers: dict[str, list[str]] = {t: [] for t in corr.index}
    for i in corr.index:
        for j in corr.columns:
            if i == j or corr.loc[i, j] < CORRELATION_EDGE_THRESHOLD:
                continue
            graph.add_edge(i, j, weight=float(corr.loc[i, j]))
            peers[i].append(j)

    pagerank = nx.pagerank(graph, alpha=0.85, weight="weight")
    degree = nx.degree_centrality(graph)
    frame = pd.DataFrame(
        {
            "ticker": corr.index,
            "sector": [SECTOR_MAP.get(t, "Unknown") for t in corr.index],
            "pagerank_score": [float(pagerank[t]) for t in corr.index],
            "degree_centrality": [float(degree[t]) for t in corr.index],
            "connected_peers": [", ".join(sorted(peers[t])) for t in corr.index],
        }
    )
    return frame.sort_values("pagerank_score", ascending=False).reset_index(drop=True)


def build_mock_graph_outputs(features: pd.DataFrame, processed_dir: Path) -> None:
    """xuat 2 file clusters_pca.csv va graph_pagerank.csv chuan hop dong muc 3.2-3.3."""
    hist = features[features["split"].isin(["train", "validation"])]

    clusters = _build_cluster_frame(hist)
    clusters.to_csv(processed_dir / "clusters_pca.csv", index=False)

    pagerank = _build_pagerank_frame(hist)
    pagerank.to_csv(processed_dir / "graph_pagerank.csv", index=False)
