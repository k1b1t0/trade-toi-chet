"""
tien ich hien thi dung chung: dinh dang so tien, phan tram, chon model quan quan va canh bao.
"""

from typing import TypedDict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pandas.io.formats.style import Styler
from plotly.subplots import make_subplots

from src.backtesting.constants import DEFAULT_THRESHOLD
from src.backtesting.tuning import select_optimal_model_and_threshold


class SimParams(TypedDict):
    """tham so mo phong truyen tu sidebar xuong tab 4 va tab 5."""

    ticker: str
    threshold: float
    capital: float
    stop_loss: float
    take_profit: float


def format_vnd(value: float) -> str:
    """dinh dang so tien vnd theo quy tac dau cham nghin tieng viet."""
    return f"{value:,.0f} ₫".replace(",", ".")


def format_stock_price_vnd(price: float) -> str:
    """dinh dang gia co phieu (don vi nghin dong tu entrade) sang vnd."""
    vnd_val = price * 1_000.0 if 0.0 < price < 1_000.0 else price
    return format_vnd(vnd_val)


def format_pct(value: float, digits: int = 2) -> str:
    """dinh dang ti le phan tram co dau cham nghin."""
    return f"{value:,.{digits}f}%".replace(",", ".")


def select_champion(tuning: pd.DataFrame | None) -> tuple[str, float]:
    """chon model quan quan + nguong toi uu tu threshold_tuning (dung lai logic phan he 04)."""
    if tuning is None or tuning.empty:
        return "proba_lgbm", DEFAULT_THRESHOLD
    return select_optimal_model_and_threshold(tuning)


def render_missing_warning(filenames: list[str], hint: str) -> None:
    """hien canh bao kem huong dan khi file du lieu chua duoc sinh."""
    names = ", ".join(f"`{name}`" for name in filenames)
    st.warning(f"Chưa tìm thấy {names}. {hint}")


MOCK_HINT = (
    "Hãy sinh dữ liệu mẫu bằng lệnh `uv run python -m scripts.generate_mock_data` "
    "hoặc chạy pipeline thật bằng `uv run python main.py --mode offline`."
)

EQUITY_NAV_COLS: list[tuple[str, str]] = [
    ("sbv_savings_nav", "Gửi tiết kiệm SBV"),
    ("vnindex_nav", "Buy & Hold VN-Index"),
    ("equal_weight_vn30_nav", "Equal-Weight VN30"),
    ("rf_rule_nav", "Random Forest (Val-Tuned)"),
    ("mlp_sota_nav", "MLP Neural Net (PLOS ONE)"),
    ("best_model_top3_nav", "Best-Model Top-3 + SL/TP"),
]


def build_equity_figure(equity: pd.DataFrame) -> go.Figure:
    """duong cong von 6 chien luoc phoi hop voi bieu do drawdown 2 hang."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.7, 0.3],
        vertical_spacing=0.04,
    )
    for col, label in EQUITY_NAV_COLS:
        fig.add_trace(
            go.Scatter(
                x=equity["date"], y=equity[col], mode="lines", name=label, line={"width": 1.6}
            ),
            row=1,
            col=1,
        )
    fig.add_trace(
        go.Scatter(
            x=equity["date"], y=equity["best_model_drawdown_pct"], fill="tozeroy",
            name="Drawdown Best-Model", line={"color": "#c1121f", "width": 1.0},
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=equity["date"], y=equity["vnindex_drawdown_pct"], fill="tozeroy",
            name="Drawdown VN-Index", line={"color": "#778da9", "width": 1.0},
        ),
        row=2,
        col=1,
    )
    fig.update_layout(
        height=520,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.12},
    )
    return fig


def style_backtest_summary(frame: pd.DataFrame) -> Styler:
    """lam dep bang backtest_summary: von dinh dang vnd, chi so dinh dang %."""
    styler: Styler = frame.style
    styler.format(
        {
            "initial_capital_vnd": format_vnd,
            "final_capital_vnd": format_vnd,
            "total_fees_and_tax_vnd": format_vnd,
            "total_return_pct": format_pct,
            "cagr_pct": format_pct,
            "max_drawdown_pct": format_pct,
            "win_rate_pct": format_pct,
            "sharpe_ratio": "{:.2f}",
            "sortino_ratio": "{:.2f}",
        }
    )
    styler.hide(axis="index")
    return styler
