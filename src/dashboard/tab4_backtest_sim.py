"""
tab 4: mo phong chien luoc giao dich t+3/t+2.5 — threshold tuning, slider simulate va equity.
"""

import pandas as pd
import streamlit as st

from src.dashboard.simulation import (
    build_run_nav_figure,
    build_threshold_figure,
    run_interactive_simulation,
)
from src.dashboard.ui_common import (
    MOCK_HINT,
    SimParams,
    build_equity_figure,
    format_pct,
    format_vnd,
    render_missing_warning,
    select_champion,
    style_backtest_summary,
)


def render(
    tuning: pd.DataFrame | None,
    predictions: pd.DataFrame | None,
    prices: pd.DataFrame | None,
    macro: pd.DataFrame | None,
    summary: pd.DataFrame | None,
    equity: pd.DataFrame | None,
    params: SimParams,
) -> None:
    """hien thi threshold tuning, ket qua slider simulate, bang summary va equity curve."""
    st.subheader("💰 Mô phỏng chiến lược giao dịch T+3 / T+2.5 (Bài L12 & SMA M4-5)")
    if tuning is None or predictions is None or prices is None:
        missing = [
            name
            for name, frame in (
                ("threshold_tuning.csv", tuning),
                ("predictions.parquet", predictions),
                ("prices.parquet", prices),
            )
            if frame is None
        ]
        render_missing_warning(missing, MOCK_HINT)
        return

    champion_col, champion_tau = select_champion(tuning)
    threshold = float(params["threshold"])
    capital = float(params["capital"])
    stop_loss = float(params["stop_loss"])
    take_profit = float(params["take_profit"])
    st.caption(
        f"Model quán quân trên validation: **{champion_col}** (τ* = {champion_tau:.2f}) — "
        f"Ngưỡng hiện tại: **{threshold:.2f}** · Vốn: **{format_vnd(capital)}** "
        f"· Stop-loss: **{stop_loss:.0%}** · Take-profit: **{take_profit:.0%}**"
    )

    model_col = str(
        st.selectbox("Model quét ngưỡng", sorted(tuning["model_col"].unique()), index=0)
    )
    st.markdown("**Đánh đổi ngưỡng xác suất mua trên tập Validation 2024 (0.50 → 0.70)**")
    st.plotly_chart(build_threshold_figure(tuning, model_col), width="stretch")

    df_test = predictions[predictions["split"] == "test"]
    metrics, run_equity = run_interactive_simulation(
        df_test, prices, macro, champion_col, threshold, capital, stop_loss, take_profit
    )

    row1 = st.columns(4)
    row1[0].metric("Vốn cuối kỳ", format_vnd(metrics["final_capital_vnd"]))
    row1[1].metric("Tổng lợi nhuận", format_pct(metrics["total_return_pct"]))
    row1[2].metric("CAGR", format_pct(metrics["cagr_pct"]))
    row1[3].metric("Sharpe", f"{metrics['sharpe_ratio']:.2f}")
    row2 = st.columns(4)
    row2[0].metric("Max Drawdown", format_pct(metrics["max_drawdown_pct"]))
    row2[1].metric("Win Rate", format_pct(metrics["win_rate_pct"]))
    row2[2].metric("Số lệnh khớp", f"{int(metrics['total_trades']):,}")
    row2[3].metric("Phí + thuế", format_vnd(metrics["total_fees_and_tax_vnd"]))

    st.plotly_chart(build_run_nav_figure(run_equity, equity, capital), width="stretch")

    if summary is not None:
        st.markdown("**Bảng tổng hợp hiệu quả 6 chiến lược trên tập Test (2025 → 2026)**")
        st.dataframe(style_backtest_summary(summary), width="stretch", height=220)
    if equity is not None:
        st.markdown("**Đường cong tăng trưởng vốn (Equity Curve) & Drawdown của 6 chiến lược**")
        st.plotly_chart(build_equity_figure(equity), width="stretch")
