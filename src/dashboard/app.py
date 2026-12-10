"""
diem khoi chay web dashboard 5 tab: sidebar chon ma & tham so mo phong.
cach chay: uv run streamlit run src/dashboard/app.py
"""

import sys
from pathlib import Path

# streamlit console-script khong dat project root len sys.path khi exec app.py,
# nen tu bo sung truoc khi import cac package src.* (giu nguyen lenh chay trong docs).
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st

from src.backtesting.constants import (
    DEFAULT_INITIAL_CAPITAL_VND,
    DEFAULT_STOP_LOSS,
    DEFAULT_TAKE_PROFIT,
)
from src.config import VN30_TICKERS
from src.dashboard import loaders
from src.dashboard.tab1_market_news import render as render_tab1
from src.dashboard.tab2_eda_graph import render as render_tab2
from src.dashboard.tab3_modeling_sota import render as render_tab3
from src.dashboard.tab4_backtest_sim import render as render_tab4
from src.dashboard.tab5_signals import render as render_tab5
from src.dashboard.ui_common import SimParams, select_champion

CAPITAL_MIN_VND: float = 50_000_000.0
CAPITAL_MAX_VND: float = 1_000_000_000.0
CAPITAL_STEP_VND: float = 10_000_000.0


def _render_sidebar(default_tau: float) -> SimParams:
    """sidebar chon ma vn30 va 4 tham so mo phong dung chung cho tab 4/5."""
    with st.sidebar:
        st.header("⚙️ Bảng điều khiển")
        ticker = st.selectbox("Mã cổ phiếu VN30", VN30_TICKERS, index=VN30_TICKERS.index("FPT"))
        st.divider()
        st.subheader("Tham số mô phỏng (Tab 4)")
        threshold = st.slider(
            "Ngưỡng xác suất mua", 0.50, 0.70, float(default_tau), 0.01, format="%.2f"
        )
        capital = st.slider(
            "Vốn đầu tư ban đầu",
            int(CAPITAL_MIN_VND),
            int(CAPITAL_MAX_VND),
            int(DEFAULT_INITIAL_CAPITAL_VND),
            int(CAPITAL_STEP_VND),
            format="%,d",
        )
        stop_loss_pct = st.slider(
            "Stop-loss (%)", -15, -3, int(DEFAULT_STOP_LOSS * 100), 1, format="%d%%"
        )
        take_profit_pct = st.slider(
            "Take-profit (%)", 5, 30, int(DEFAULT_TAKE_PROFIT * 100), 1, format="%d%%"
        )
        return SimParams(
            ticker=ticker,
            threshold=float(threshold),
            capital=float(capital),
            stop_loss=stop_loss_pct / 100.0,
            take_profit=take_profit_pct / 100.0,
        )


def main() -> None:
    """nap du lieu, ve sidebar va dieu huong 5 tab khop thu tu bai giang."""
    st.set_page_config(page_title="TradeToiChet Dashboard", page_icon="📈", layout="wide")
    st.title("📈 TradeToiChet — Dự báo lợi nhuận & Mô phỏng giao dịch VN30")
    st.caption(
        "Đường ống Khoa học Dữ liệu đầu-cuối: Thu thập đa nguồn → EDA & Đồ thị liên kết → "
        "Học máy & Đối sánh SOTA → Backtest T+2.5 → Khuyến nghị tín hiệu."
    )

    tuning = loaders.load_threshold_tuning()
    champion_col, champion_tau = select_champion(tuning)
    params = _render_sidebar(champion_tau)

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "1 · Thu thập & Tin tức",
            "2 · EDA, Phân cụm & Đồ thị",
            "3 · Học máy & SOTA",
            "4 · Mô phỏng T+2.5",
            "5 · Khuyến nghị hôm nay",
        ]
    )
    with tab1:
        render_tab1(loaders.load_prices(), loaders.load_news(), str(params["ticker"]))
    with tab2:
        render_tab2(loaders.load_features(), loaders.load_clusters(), loaders.load_pagerank())
    with tab3:
        render_tab3(loaders.load_benchmark(), loaders.load_feature_importance())
    with tab4:
        render_tab4(
            tuning,
            loaders.load_predictions(),
            loaders.load_prices(),
            loaders.load_macro(),
            loaders.load_backtest_summary(),
            loaders.load_equity_curve(),
            params,
        )
    with tab5:
        render_tab5(loaders.load_predictions(), loaders.load_features(), tuning)
    st.sidebar.success(f"Model quán quân: **{champion_col}** (τ* = {champion_tau:.2f})")


if __name__ == "__main__":
    main()
