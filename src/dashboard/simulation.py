"""
bo mo phong tuong tac cho tab 4: threshold chart, slider simulate va bieu do nav lan chay.
"""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.backtesting.constants import DEFAULT_MAX_SLOTS, DEFAULT_TOP_K
from src.backtesting.engine import simulate_strategy


def build_threshold_figure(tuning: pd.DataFrame, model_col: str) -> go.Figure:
    """3 bieu do nho: precision, so lenh/ngay va cagr theo nguong xac suat."""
    frame = tuning[tuning["model_col"] == model_col].sort_values("threshold")
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        subplot_titles=("Precision", "Số lệnh trung bình/ngày", "CAGR %"),
    )
    specs = [
        ("precision", "#2e86ab"),
        ("avg_trades_per_day", "#e07a1f"),
        ("cagr_pct", "#6a994e"),
    ]
    for row_idx, (col, color) in enumerate(specs, start=1):
        fig.add_trace(
            go.Scatter(
                x=frame["threshold"],
                y=frame[col],
                mode="lines+markers",
                name=col,
                line={"color": color},
            ),
            row=row_idx,
            col=1,
        )
    fig.update_layout(height=500, margin={"l": 10, "r": 10, "t": 30, "b": 10}, showlegend=False)
    fig.update_xaxes(title_text="Ngưỡng xác suất mua", row=3, col=1)
    return fig


def run_interactive_simulation(
    df_pred: pd.DataFrame,
    df_prices: pd.DataFrame,
    df_macro: pd.DataFrame | None,
    proba_col: str,
    threshold: float,
    initial_capital_vnd: float,
    stop_loss: float,
    take_profit: float,
) -> tuple[dict[str, float], pd.DataFrame]:
    """goi truc tiep engine simulate_strategy cua phan he 04 cho slider tab 4."""
    return simulate_strategy(
        df_pred,
        df_prices,
        proba_col,
        threshold=threshold,
        initial_capital_vnd=initial_capital_vnd,
        top_k=DEFAULT_TOP_K,
        max_slots=DEFAULT_MAX_SLOTS,
        stop_loss=stop_loss,
        take_profit=take_profit,
        df_macro=df_macro,
    )


def build_run_nav_figure(
    run_equity: pd.DataFrame, equity: pd.DataFrame | None, capital: float
) -> go.Figure:
    """ve duong nav cua lan mo phong slider so voi buy & hold vnindex cung von."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=run_equity["date"],
            y=run_equity["nav"],
            mode="lines",
            name="NAV mô phỏng của bạn",
            line={"color": "#2e86ab", "width": 2.0},
        )
    )
    if equity is not None and not equity.empty:
        scale = capital / float(equity["vnindex_nav"].iloc[0])
        fig.add_trace(
            go.Scatter(
                x=equity["date"],
                y=equity["vnindex_nav"] * scale,
                mode="lines",
                name="Buy & Hold VN-Index",
                line={"color": "#778da9", "width": 1.5, "dash": "dot"},
            )
        )
    fig.update_layout(
        height=320, margin={"l": 10, "r": 10, "t": 30, "b": 10}, hovermode="x unified"
    )
    return fig
