"""
ve do thi mang luoi tuong quan vn30 bang networkx + plotly cho tab 2 (bai l10-11).
"""

import networkx as nx
import pandas as pd
import plotly.graph_objects as go

from src.config import RANDOM_SEED

NODE_BASE_SIZE: float = 14.0
NODE_SCALE: float = 42.0


def build_network_figure(pagerank: pd.DataFrame) -> go.Figure:
    """do thi mang luoi: canh theo connected_peers, node to theo pagerank."""
    graph = nx.Graph()
    graph.add_nodes_from(pagerank["ticker"].tolist())
    for ticker, peers_raw in zip(pagerank["ticker"], pagerank["connected_peers"]):
        raw = "" if pd.isna(peers_raw) else str(peers_raw)
        peers = [p.strip() for p in raw.split(",") if p.strip()]
        for peer in peers:
            if str(ticker) < peer:
                graph.add_edge(str(ticker), peer)
    pos = nx.spring_layout(graph, seed=RANDOM_SEED, k=0.35, iterations=120)

    edge_x: list[object] = []
    edge_y: list[object] = []
    for u, v in graph.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]

    node_x = [pos[t][0] for t in pagerank["ticker"]]
    node_y = [pos[t][1] for t in pagerank["ticker"]]
    pr_norm = pagerank["pagerank_score"] / max(pagerank["pagerank_score"].max(), 1e-9)
    custom = list(
        zip(
            pagerank["sector"],
            pagerank["pagerank_score"].round(4),
            pagerank["degree_centrality"].round(3),
        )
    )
    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=pagerank["ticker"],
        textposition="top center",
        textfont={"size": 8},
        customdata=custom,
        marker={
            "size": NODE_BASE_SIZE + NODE_SCALE * pr_norm,
            "color": pagerank["degree_centrality"],
            "colorscale": "Viridis",
            "showscale": True,
            "colorbar": {"title": "Degree", "x": 1.02, "len": 0.8},
            "line": {"width": 0.5, "color": "white"},
        },
        hovertemplate="<b>%{text}</b><br>Ngành: %{customdata[0]}"
        "<br>PageRank: %{customdata[1]}<br>Degree: %{customdata[2]}<extra></extra>",
    )
    fig = go.Figure(
        data=[
            go.Scatter(
                x=edge_x,
                y=edge_y,
                mode="lines",
                line={"color": "#8fa3b8", "width": 0.8},
                hoverinfo="none",
            ),
            node_trace,
        ]
    )
    fig.update_layout(
        height=430,
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
        xaxis={"visible": False},
        yaxis={"visible": False},
        showlegend=False,
    )
    return fig
