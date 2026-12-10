"""
tab 2: eda, phan cum pca/k-means va do thi mang luoi pagerank cua 30 ma vn30.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.dashboard.network_graph import build_network_figure
from src.dashboard.ui_common import MOCK_HINT, render_missing_warning

TOP_PAGERANK_BARS: int = 10


def build_pca_scatter_figure(clusters: pd.DataFrame) -> go.Figure:
    """scatter 2d tren mat phang pca to mau theo 4 cum k-means."""
    fig = px.scatter(
        clusters,
        x="pca_1",
        y="pca_2",
        color="cluster_name",
        size="annual_volatility",
        size_max=26,
        text="ticker",
        hover_name="ticker",
        hover_data={"sector": True, "sharpe_hist": ":.2f", "pca_1": False, "pca_2": False},
        labels={"cluster_name": "Cụm K-Means"},
    )
    fig.update_traces(textposition="top center", textfont={"size": 9})
    fig.update_layout(height=430, margin={"l": 10, "r": 10, "t": 40, "b": 10})
    return fig


def build_pagerank_bar_figure(pagerank: pd.DataFrame) -> go.Figure:
    """bieu do cot ngang top 10 ma dan dat thi truong theo pagerank."""
    top = pagerank.nlargest(TOP_PAGERANK_BARS, "pagerank_score").sort_values("pagerank_score")
    fig = px.bar(top, x="pagerank_score", y="ticker", orientation="h", color="sector")
    fig.update_layout(height=360, margin={"l": 10, "r": 10, "t": 30, "b": 10})
    fig.update_yaxes(categoryorder="total ascending")
    return fig


def render(
    features: pd.DataFrame | None,
    clusters: pd.DataFrame | None,
    pagerank: pd.DataFrame | None,
) -> None:
    """hien thi scatter pca, do thi mang luoi va bang xep hang pagerank."""
    st.subheader("🔍 Khám phá EDA, Phân cụm PCA/K-Means & Đồ thị PageRank (Bài L3, L4, L10-11)")
    if features is not None:
        st.caption(
            f"Bảng đặc trưng `features_all.parquet`: **{len(features):,} dòng × "
            f"{features.shape[1]} cột** — khung "
            f"{features['date'].min():%d/%m/%Y} → {features['date'].max():%d/%m/%Y}."
        )
    if clusters is None or pagerank is None:
        render_missing_warning(["clusters_pca.csv", "graph_pagerank.csv"], MOCK_HINT)
        return

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("**Mặt phẳng PCA — 4 cụm K-Means của 30 mã VN30**")
        st.plotly_chart(build_pca_scatter_figure(clusters), width="stretch")
    with col_right:
        st.markdown("**Đồ thị mạng lưới tương quan (cạnh = Pearson ≥ 0.6)**")
        st.plotly_chart(build_network_figure(pagerank), width="stretch")

    col_bar, col_table = st.columns([3, 2])
    with col_bar:
        st.markdown("**Top mã dẫn dắt thị trường theo PageRank**")
        st.plotly_chart(build_pagerank_bar_figure(pagerank), width="stretch")
    with col_table:
        st.markdown("**Bảng xếp hạng PageRank**")
        table = pagerank.drop(columns=["connected_peers"]).round(4)
        st.dataframe(table, width="stretch", height=360)
