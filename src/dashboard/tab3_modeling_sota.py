"""
tab 3: hoc may & doi sanh sota — bang benchmark vs 2 bai bao khoa hoc va feature importance.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pandas.io.formats.style import Styler

from src.dashboard.ui_common import MOCK_HINT, render_missing_warning

TOP_IMPORTANCE_BARS: int = 15

PAPER_INFO = (
    "📜 **Bài báo đối sánh chính — PLOS ONE (2025):** *Predicting stock returns using "
    "machine learning combined with data envelopment analysis and automatic feature "
    "engineering: A case study on the Vietnamese stock market* — Hoang Thanh Nhon, "
    "Nga Do-Thi & Thao Nguyen-Trang, **PLOS ONE 20(9): e0332154** "
    "([DOI: 10.1371/journal.pone.0332154](https://doi.org/10.1371/journal.pone.0332154)). "
    "Phát hiện đáng chú ý: mô hình Gradient Boosted Trees kết hợp kỹ nghệ đặc trưng "
    "đạt hiệu năng tốt nhất toàn cục (MAE = 0.122) và yếu tố mùa vụ theo Quý ảnh hưởng "
    "mạnh thanh khoản tại Việt Nam.\n\n"
    "🔎 *Related Work:* **Nature Portfolio (2024)** — *Applying machine learning algorithms "
    "to predict the stock price trend in the stock market – The case of Vietnam* "
    "(Tran Phuoc et al., HSSC 11(1):393, "
    "[DOI: 10.1057/s41599-024-02807-x](https://doi.org/10.1057/s41599-024-02807-x))."
)

_BENCH_FORMATS: dict[str, str] = {
    "rmse": "{:.4f}", "mae": "{:.4f}", "smape": "{:.2f}", "r2": "{:.4f}",
    "pearson_corr": "{:.4f}", "accuracy": "{:.4f}", "precision_at_50": "{:.4f}",
    "precision_at_55": "{:.4f}", "recall_at_55": "{:.4f}", "f1_at_55": "{:.4f}",
    "roc_auc": "{:.4f}", "train_time_sec": "{:.2f}",
}


def split_benchmark(benchmark: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """tach bang benchmark thanh nhanh regression va classification."""
    reg = benchmark[benchmark["task_type"] == "Regression"].reset_index(drop=True)
    clf = benchmark[benchmark["task_type"] == "Classification"].reset_index(drop=True)
    return reg, clf


def build_importance_figure(
    importance: pd.DataFrame, top_n: int = TOP_IMPORTANCE_BARS
) -> go.Figure:
    """bieu do cot ngang top dac trung quan tam nhat theo trung binh rf + lgbm."""
    frame = importance.copy()
    frame["mean_importance"] = (frame["importance_rf"] + frame["importance_lgbm"]) / 2.0
    top = frame.nlargest(top_n, "mean_importance").sort_values("mean_importance")
    fig = px.bar(
        top,
        x="mean_importance",
        y="feature_name",
        orientation="h",
        color="feature_group",
        labels={"mean_importance": "Quan trọng (trung bình RF+LGBM)", "feature_group": "Nhóm"},
    )
    fig.update_layout(height=430, margin={"l": 10, "r": 10, "t": 30, "b": 10})
    fig.update_yaxes(categoryorder="total ascending")
    return fig


def _style_benchmark(frame: pd.DataFrame) -> Styler:
    """lam dep bang benchmark: format 4 so thap phan va an chi muc."""
    styler: Styler = frame.style
    styler.format(_BENCH_FORMATS, na_rep="—")
    styler.hide(axis="index")
    return styler


def render(benchmark: pd.DataFrame | None, importance: pd.DataFrame | None) -> None:
    """hien thi trich dan bai bao, 2 bang benchmark va bieu do importance."""
    st.subheader("🤖 Học máy & Đối sánh bài báo khoa học SOTA (Bài L7, L12)")
    st.info(PAPER_INFO)
    if benchmark is None or importance is None:
        render_missing_warning(["sota_benchmark.csv", "feature_importance.csv"], MOCK_HINT)
        return

    reg, clf = split_benchmark(benchmark)
    col_reg, col_clf = st.columns(2)
    with col_reg:
        st.markdown("**Nhánh Hồi quy — dự báo lợi nhuận 10 phiên (đối chiếu PLOS ONE 2025)**")
        st.dataframe(_style_benchmark(reg), width="stretch", height=230)
    with col_clf:
        st.markdown("**Nhánh Phân loại xu hướng — vượt ngưỡng phí +1.5% (đối chiếu Nature 2024)**")
        st.dataframe(_style_benchmark(clf), width="stretch", height=230)

    st.markdown("**Top 15 đặc trưng quyết định xu hướng giá (Random Forest + LightGBM)**")
    st.plotly_chart(build_importance_figure(importance), width="stretch")
