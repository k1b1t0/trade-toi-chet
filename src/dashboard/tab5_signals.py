"""
tab 5: khuyen nghi tin hieu giao dich moi nhat — loc split live va xep hang xac suat quan quan.
"""

import pandas as pd
import streamlit as st
from pandas.io.formats.style import Styler

from src.backtesting.constants import DEFAULT_STOP_LOSS, DEFAULT_TAKE_PROFIT
from src.dashboard.ui_common import (
    MOCK_HINT,
    format_stock_price_vnd,
    render_missing_warning,
    select_champion,
)

TOP_SIGNALS: int = 3


def select_latest_live_signals(predictions: pd.DataFrame) -> pd.DataFrame:
    """loc cac dong split live o ngay moi nhat tu bang predictions."""
    live = predictions[predictions["split"] == "live"].copy()
    if live.empty:
        return live
    latest = live["date"].max()
    return live[live["date"] == latest].copy()


def join_sentiment(live: pd.DataFrame, features: pd.DataFrame | None) -> pd.DataFrame:
    """gan them cot sentiment_score tu bang features_all cho bang tin hieu live."""
    if features is None or live.empty:
        return live
    extra = features[["date", "ticker", "sentiment_score"]]
    return live.merge(extra, on=["date", "ticker"], how="left", sort=False)


def rank_top_signals(
    live: pd.DataFrame, proba_col: str, top_k: int = TOP_SIGNALS
) -> pd.DataFrame:
    """xep hang giam dan theo xac suat va tinh gia cat lo / chot loi du kien."""
    ranked = live.sort_values(proba_col, ascending=False).head(top_k).copy()
    ranked["stop_loss_price"] = ranked["close"] * (1.0 + DEFAULT_STOP_LOSS)
    ranked["take_profit_price"] = ranked["close"] * (1.0 + DEFAULT_TAKE_PROFIT)
    return ranked


def _sentiment_label(score: float) -> str:
    """nhan cam xuc theo quy uoc hop dong: >0.1 tich cuc, <-0.1 tieu cuc."""
    if score > 0.1:
        return "🟢 Tích cực"
    if score < -0.1:
        return "🔴 Tiêu cực"
    return "⚪ Trung lập"


def _style_signal_table(live: pd.DataFrame, proba_col: str) -> Styler:
    """lam dep bang xep hang tin hieu: gradient xac suat va dinh dang gia."""
    frame = live.sort_values(proba_col, ascending=False).copy()
    rename_map = {"ticker": "Mã", "sector": "Ngành", "close": "Giá đóng cửa"}
    formats: dict[str, object] = {"Giá đóng cửa": format_stock_price_vnd, "Xác suất mua": "{:.1%}"}
    if "sentiment_score" in frame.columns:
        rename_map["sentiment_score"] = "Cảm xúc"
        formats["Cảm xúc"] = "{:.2f}"
    frame["Xác suất mua"] = frame[proba_col].to_numpy()
    frame = frame.rename(columns=rename_map)
    cols = list(rename_map.values()) + ["Xác suất mua"]
    return frame[cols].style.background_gradient(cmap="Greens", subset=["Xác suất mua"]).format(formats).hide(axis="index")


def render(
    predictions: pd.DataFrame | None,
    features: pd.DataFrame | None,
    tuning: pd.DataFrame | None,
) -> None:
    """hien thi top 3 khuyen nghi giai ngan kem gia cat lo / chot loi du kien."""
    st.subheader("🚀 Khuyến nghị tín hiệu giao dịch phiên mới nhất")
    if predictions is None:
        render_missing_warning(["predictions.parquet"], MOCK_HINT)
        return

    champion_col, champion_tau = select_champion(tuning)
    live = join_sentiment(select_latest_live_signals(predictions), features)
    if live.empty:
        st.info(
            "Chưa có dòng `split == 'live'` trong `predictions.parquet` — cần dữ liệu ngày "
            "mới nhất từ Phân hệ 02/03 trước khi tab này phát tín hiệu."
        )
        return

    signal_date = live["date"].max()
    st.caption(
        f"Phiên tín hiệu: **{signal_date:%d/%m/%Y}** — xếp hạng theo xác suất của model "
        f"quán quân **{champion_col}** (τ* = {champion_tau:.2f})"
    )

    top = rank_top_signals(live, champion_col)
    cards = st.columns(TOP_SIGNALS)
    for idx, row in enumerate(top.to_dict("records")):
        with cards[idx]:
            proba = float(row[champion_col])
            st.metric(f"#{idx + 1} · {row['ticker']}", f"{proba:.1%}")
            st.markdown(f"Ngành: **{row['sector']}**")
            st.markdown(f"Giá đóng cửa: **{format_stock_price_vnd(float(row['close']))}**")
            st.markdown(
                f"✂️ Cắt lỗ (−7%): **{format_stock_price_vnd(float(row['stop_loss_price']))}** · "
                f"🎯 Chốt lời (+15%): **{format_stock_price_vnd(float(row['take_profit_price']))}**"
            )
            if "sentiment_score" in top.columns:
                st.markdown(_sentiment_label(float(row.get("sentiment_score", 0.0))))

    st.markdown("**Bảng xếp hạng xác suất đầy đủ của phiên mới nhất**")
    st.dataframe(_style_signal_table(live, champion_col), width="stretch", height=320)
