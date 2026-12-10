"""
tab 1: thu thap da nguon & tin tuc — bieu do nen sma, khoi luong va bang tin cafef.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pandas.io.formats.style import Styler
from plotly.subplots import make_subplots

from src.config import VN30_TICKERS
from src.dashboard.ui_common import render_missing_warning

VOLUME_MILLION: float = 1_000_000.0


def compute_sma_lines(close: pd.Series, windows: list[int]) -> dict[str, pd.Series]:
    """tinh cac duong sma cho tung cua so truot."""
    return {f"SMA{k}": close.rolling(k, min_periods=1).mean() for k in windows}


def build_candlestick_figure(df_t: pd.DataFrame, smas: dict[str, pd.Series]) -> go.Figure:
    """ghep bieu do nen + duong sma20/50 + khoi luong thanh khoan 2 hang."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.72, 0.28],
        vertical_spacing=0.03,
    )
    fig.add_trace(
        go.Candlestick(
            x=df_t["date"],
            open=df_t["open"],
            high=df_t["high"],
            low=df_t["low"],
            close=df_t["close"],
            name="OHLC",
            increasing_line_color="#26a69a",
            decreasing_line_color="#ef5350",
        ),
        row=1,
        col=1,
    )
    for name, series in smas.items():
        fig.add_trace(
            go.Scatter(x=df_t["date"], y=series, mode="lines", name=name, line={"width": 1.4}),
            row=1,
            col=1,
        )
    fig.add_trace(
        go.Bar(
            x=df_t["date"],
            y=df_t["volume"] / VOLUME_MILLION,
            name="Khối lượng (triệu CP)",
            marker_color="#6274a7",
        ),
        row=2,
        col=1,
    )
    fig.update_layout(
        height=480,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        xaxis_rangeslider_visible=False,
        legend={"orientation": "h", "y": 1.08},
        hovermode="x unified",
    )
    return fig


def build_news_styler(news_t: pd.DataFrame, max_rows: int = 100) -> Styler:
    """bang tin tuc gach mau diem cam xuc: xanh tich cuc, do tieu cuc."""
    frame = news_t.sort_values("date", ascending=False).head(max_rows).copy()
    frame["date"] = frame["date"].dt.strftime("%d/%m/%Y")
    frame = frame.rename(
        columns={
            "date": "Ngày",
            "news_count": "Số tin",
            "sentiment_score": "Cảm xúc",
            "sample_headline": "Tiêu đề tiêu biểu",
        }
    )
    styler: Styler = frame.style
    styler.background_gradient(cmap="RdYlGn", vmin=-1.0, vmax=1.0, subset=["Cảm xúc"])
    styler.format({"Cảm xúc": "{:.2f}"})
    styler.hide(axis="index")
    return styler


def render(prices: pd.DataFrame | None, news: pd.DataFrame | None, ticker: str) -> None:
    """hien thi 4 the metric, bieu do nen cua ma dang chon va bang tin tuc."""
    st.subheader("📥 Thu thập dữ liệu đa nguồn & Tin tức (Bài L2)")
    if prices is None:
        render_missing_warning(
            ["prices.parquet"], "Chạy `uv run python -m src.ingestion.cli` để tái lập dữ liệu thật."
        )
        return

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Mã VN30 theo dõi", f"{len(VN30_TICKERS)} mã")
    col2.metric("Khung dữ liệu", "2019 → 2026")
    col3.metric("Bản ghi giá OHLCV", f"{len(prices):,}")
    col4.metric("Tin tức đã cào", f"{int(news['news_count'].sum()):,}" if news is not None else "—")

    df_t = prices[prices["ticker"] == ticker].sort_values("date")
    if df_t.empty:
        st.info(f"Không có dữ liệu giá cho mã {ticker} — hãy chọn mã khác ở sidebar trái.")
        return
    smas = compute_sma_lines(df_t["close"], [20, 50])
    st.plotly_chart(build_candlestick_figure(df_t, smas), width="stretch")

    if news is None:
        st.info("Bảng tin tức sẽ hiển thị khi `news_sentiment.parquet` sẵn sàng.")
        return
    news_t = news[news["ticker"] == ticker]
    if news_t.empty:
        st.info(f"Chưa cào được tin tức nào cho mã {ticker} — thử chọn mã khác (VD: FPT, HPG, VCB).")
        return
    st.caption(f"📰 Tin tức CafeF của **{ticker}** — màu sắc theo điểm cảm xúc:")
    st.dataframe(build_news_styler(news_t), width="stretch", height=340)
