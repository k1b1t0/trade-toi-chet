"""
bo kiem thu don vi cho thanh phan hien thi tab 1-3 va tien ich dinh dang cua phan he 05.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.dashboard import tab1_market_news, tab2_eda_graph, tab3_modeling_sota
from src.dashboard.network_graph import build_network_figure
from src.dashboard.ui_common import format_pct, format_stock_price_vnd, format_vnd


def test_tab1_candlestick_and_news_styler() -> None:
    """bieu do nen va bang tin tich hop sma duoc dung shape va kieu du lieu."""
    frame = pd.DataFrame(
        {
            "date": pd.bdate_range("2025-01-02", periods=8),
            "open": np.linspace(50.0, 52.0, 8),
            "high": np.linspace(51.0, 53.0, 8),
            "low": np.linspace(49.0, 51.0, 8),
            "close": np.linspace(50.5, 52.5, 8),
            "volume": np.full(8, 1_500_000.0),
        }
    )
    smas = tab1_market_news.compute_sma_lines(frame["close"], [20, 50])
    assert set(smas) == {"SMA20", "SMA50"}
    fig = tab1_market_news.build_candlestick_figure(frame, smas)
    assert isinstance(fig, go.Figure)

    news = pd.DataFrame(
        {
            "date": pd.bdate_range("2025-01-02", periods=3),
            "news_count": [1, 2, 1],
            "sentiment_score": [0.5, 0.0, -0.4],
            "sample_headline": ["a", "b", "c"],
        }
    )
    styler = tab1_market_news.build_news_styler(news)
    assert "Cảm xúc" in styler.data.columns


def test_tab2_figures_handle_empty_peers() -> None:
    """do thi mang luoi phai chay duoc khi mot ma khong co canh lien ket."""
    clusters = pd.DataFrame(
        {
            "ticker": ["FPT", "HPG", "VCB", "MWG", "GAS", "SSI"],
            "cluster_name": ["A", "A", "B", "B", "C", "C"],
            "pca_1": np.linspace(-1.0, 1.0, 6),
            "pca_2": np.linspace(-0.5, 0.5, 6),
            "annual_volatility": np.full(6, 0.3),
            "sector": ["Technology"] * 6,
            "sharpe_hist": np.linspace(0.1, 0.9, 6),
        }
    )
    pagerank = pd.DataFrame(
        {
            "ticker": ["FPT", "HPG", "VCB", "MWG"],
            "sector": ["Technology", "Steel", "Banking", "Consumer"],
            "pagerank_score": [0.32, 0.28, 0.24, 0.16],
            "degree_centrality": [0.6, 0.4, 0.2, 0.0],
            "connected_peers": ["HPG,VCB", "FPT,VCB", "FPT,HPG", np.nan],
        }
    )
    assert isinstance(tab2_eda_graph.build_pca_scatter_figure(clusters), go.Figure)
    assert isinstance(build_network_figure(pagerank), go.Figure)
    assert isinstance(tab2_eda_graph.build_pagerank_bar_figure(pagerank), go.Figure)


def test_tab3_split_benchmark_and_importance() -> None:
    """tach dung nhanh reg/clf va ve duoc bieu do importance."""
    bench = pd.DataFrame(
        {
            "model_name": [f"model_{i}" for i in range(8)],
            "task_type": ["Regression"] * 3 + ["Classification"] * 5,
            "paper_reference": ["ref"] * 8,
            "rmse": [0.1, 0.2, 0.3] + [np.nan] * 5,
            "accuracy": [np.nan] * 3 + [0.5] * 5,
        }
    )
    reg, clf = tab3_modeling_sota.split_benchmark(bench)
    assert len(reg) == 3 and len(clf) == 5

    importance = pd.DataFrame(
        {
            "feature_name": [f"f{i}" for i in range(8)],
            "importance_rf": np.linspace(0.01, 0.08, 8),
            "importance_lgbm": np.linspace(0.02, 0.09, 8),
            "feature_group": ["Technical"] * 8,
        }
    )
    fig = tab3_modeling_sota.build_importance_figure(importance, top_n=5)
    assert isinstance(fig, go.Figure)


def test_format_helpers() -> None:
    """dinh dang tien vnd va phan tram theo quy tac tieng viet."""
    assert format_vnd(1_000_000.0) == "1.000.000 ₫"
    assert format_stock_price_vnd(43.99) == "43.990 ₫"
    assert format_stock_price_vnd(43_990.0) == "43.990 ₫"
    assert format_pct(18.3792) == "18.38%"
