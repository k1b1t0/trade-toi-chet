"""
bo kiem thu don vi cho mo phong tab 4-5 va smoke test toan bo app streamlit phan he 05.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from src.config import DATA_PROCESSED_DIR, PROJECT_ROOT
from src.dashboard import tab5_signals
from src.dashboard.simulation import build_threshold_figure, run_interactive_simulation
from src.dashboard.ui_common import select_champion


def test_tab4_threshold_figure_and_simulation() -> None:
    """slider tab 4 goi dung engine simulate_strategy va ve duoc threshold chart."""
    tuning = pd.DataFrame(
        {
            "model_col": ["proba_rf"] * 4,
            "threshold": [0.50, 0.55, 0.60, 0.65],
            "precision": [0.5, 0.6, 0.7, 0.8],
            "avg_trades_per_day": [0.3, 0.2, 0.1, 0.05],
            "cagr_pct": [5.0, 9.0, 12.0, 8.0],
        }
    )
    assert isinstance(build_threshold_figure(tuning, "proba_rf"), go.Figure)

    dates = pd.bdate_range("2025-01-02", periods=30)
    prices = pd.DataFrame(
        {
            "date": np.tile(dates, 2),
            "ticker": ["FPT"] * 30 + ["HPG"] * 30,
            "open": np.tile(np.linspace(50.0, 55.0, 30), 2),
            "high": np.tile(np.linspace(51.0, 56.0, 30), 2),
            "low": np.tile(np.linspace(49.0, 54.0, 30), 2),
            "close": np.tile(np.linspace(50.5, 55.5, 30), 2),
        }
    )
    pred = pd.DataFrame(
        {
            "date": np.tile(dates, 2),
            "ticker": ["FPT"] * 30 + ["HPG"] * 30,
            "proba_rf": np.tile(np.linspace(0.55, 0.75, 30), 2),
        }
    )
    metrics, equity = run_interactive_simulation(
        pred, prices, None, "proba_rf", 0.55, 100_000_000.0, -0.07, 0.15
    )
    assert "final_capital_vnd" in metrics
    assert "cagr_pct" in metrics
    assert list(equity.columns) == ["date", "nav", "drawdown_pct"]


def test_tab5_rank_signals_and_champion() -> None:
    """xep hang live + gia cat lo/chot loi dung cong thuc -7%/+15%."""
    live = pd.DataFrame(
        {
            "date": [pd.Timestamp("2026-11-20")] * 4,
            "ticker": ["FPT", "HPG", "VCB", "MWG"],
            "sector": ["Technology", "Steel", "Banking", "Consumer"],
            "close": [100.0, 50.0, 30.0, 40.0],
            "sentiment_score": [0.5, 0.0, -0.3, 0.2],
            "proba_lgbm": [0.55, 0.80, 0.42, 0.65],
        }
    )
    assert tab5_signals.select_latest_live_signals(live.assign(split="live")).shape[0] == 4

    ranked = tab5_signals.rank_top_signals(live, "proba_lgbm", top_k=3)
    assert ranked["ticker"].tolist() == ["HPG", "MWG", "FPT"]
    assert np.allclose(ranked["stop_loss_price"], ranked["close"] * 0.93)
    assert np.allclose(ranked["take_profit_price"], ranked["close"] * 1.15)

    assert select_champion(None) == ("proba_lgbm", 0.55)

    live_no_sent = live.drop(columns=["sentiment_score"])
    styler = tab5_signals._style_signal_table(live_no_sent, "proba_lgbm")
    assert "Cảm xúc" not in styler.data.columns
    assert "Giá đóng cửa" in styler.data.columns


@pytest.mark.skipif(
    not (DATA_PROCESSED_DIR / "features_all.parquet").exists(),
    reason="processed data not generated yet — run scripts.generate_mock_data first",
)
def test_app_full_smoke() -> None:
    """chay toan bo app 5 tab bang apptest, khong duoc phep co exception."""
    from streamlit.testing.v1 import AppTest

    app_path = PROJECT_ROOT / "src" / "dashboard" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=300)
    at.run()
    assert not at.exception
