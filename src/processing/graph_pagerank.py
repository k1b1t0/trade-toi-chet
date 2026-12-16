"""
phan tich mang luoi tuong quan va xep hang pagerank cua 30 ma vn30 (bai l10-11).
chi tinh tren tap lich su split in ('train', 'validation') de chong look-ahead bias.
"""

import logging
from pathlib import Path

import networkx as nx
import pandas as pd

from src.config import SECTOR_MAP, VN30_TICKERS
from src.processing.constants import CORR_THRESHOLD, PAGERANK_SCHEMA_COLS

logger = logging.getLogger(__name__)


def build_graph_pagerank(
    df_features: pd.DataFrame,
    processed_dir: Path,
    corr_threshold: float = CORR_THRESHOLD,
) -> pd.DataFrame:
    """xay do thi tuong quan pearson (corr >= 0.6) va tinh pagerank / degree centrality."""
    hist = df_features[df_features["split"].isin(["train", "validation"])].copy()
    if hist.empty:
        raise ValueError("Historical train/validation rows required for graph PageRank")

    pivot = hist.pivot_table(index="date", columns="ticker", values="return_1d", aggfunc="last")
    corr_matrix = pivot.corr(method="pearson")

    tickers = [t for t in VN30_TICKERS if t in pivot.columns]
    sector_lookup = (
        hist.drop_duplicates("ticker").set_index("ticker")["sector"].to_dict()
        if "sector" in hist.columns
        else {}
    )

    graph = nx.Graph()
    graph.add_nodes_from(tickers)
    for i, u in enumerate(tickers):
        for v in tickers[i + 1 :]:
            val = corr_matrix.loc[u, v]
            corr_val = float(val) if isinstance(val, (int, float)) else float("nan")
            if pd.notna(corr_val) and corr_val >= corr_threshold:
                graph.add_edge(u, v, weight=corr_val)

    pr_scores = nx.pagerank(graph, weight="weight") if graph.number_of_nodes() > 0 else {}
    deg_scores = nx.degree_centrality(graph) if graph.number_of_nodes() > 1 else {t: 0.0 for t in tickers}

    rows: list[dict[str, object]] = []
    for ticker in tickers:
        peers = sorted(str(n) for n in graph.neighbors(ticker))
        rows.append(
            {
                "ticker": ticker,
                "sector": str(sector_lookup.get(ticker, SECTOR_MAP.get(ticker, "Unknown"))),
                "pagerank_score": round(float(pr_scores.get(ticker, 0.0)), 6),
                "degree_centrality": round(float(deg_scores.get(ticker, 0.0)), 6),
                "connected_peers": ",".join(peers),
            }
        )

    out = (
        pd.DataFrame(rows, columns=PAGERANK_SCHEMA_COLS)
        .sort_values(by=["pagerank_score", "ticker"], ascending=[False, True])
        .reset_index(drop=True)
    )
    processed_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(processed_dir / "graph_pagerank.csv", index=False)
    logger.info(
        "[PROCESSING] Exported graph_pagerank.csv shape=%s edges=%d",
        out.shape,
        graph.number_of_edges(),
    )
    return out
