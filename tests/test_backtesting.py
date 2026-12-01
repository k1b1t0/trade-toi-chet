"""
bo kiem thu don vi (unit tests) cho phan he backtesting:
kiem tra luat khoa t+3, cat lo gap-down, uu tien sl > tp, phi thue 0.40% va purge validation.
"""

import numpy as np
import pandas as pd
import pytest

from src.backtesting.benchmarks import simulate_sbv_savings
from src.backtesting.engine import simulate_strategy
from src.backtesting.metrics import compute_cagr_pct, compute_drawdown_series
from src.backtesting.order_rules import evaluate_exit_price
from src.backtesting.tuning import purge_validation_tail


def test_t3_lock_prevents_early_sell() -> None:
    """khong duoc ban trong 2 phien dau (sessions_held < 3) du gia giam sau hay tang manh."""
    crash_ohlc = (80.0, 82.0, 75.0, 78.0)
    spike_ohlc = (125.0, 130.0, 120.0, 128.0)

    for held in (0, 1, 2):
        assert evaluate_exit_price(100.0, held, crash_ohlc, -0.07, 0.15) is None
        assert evaluate_exit_price(100.0, held, spike_ohlc, -0.07, 0.15) is None

    # den phien thu 3 (t+3) moi duoc phep dong lenh
    assert evaluate_exit_price(100.0, 3, crash_ohlc, -0.07, 0.15) == pytest.approx(80.0)


def test_stop_loss_gap_down_and_priority_over_take_profit() -> None:
    """kiem tra cat lo gap-down theo gia open va uu tien stop-loss truoc take-profit."""
    # gap down mo cua 90 (< 93) -> khop dung gia open 90
    assert evaluate_exit_price(100.0, 3, (90.0, 95.0, 88.0, 92.0), -0.07, 0.15) == pytest.approx(90.0)

    # trong cung 1 phien cham ca sl (low=90 <= 93) va tp (high=120 >= 115) -> uu tien sl 93
    assert evaluate_exit_price(100.0, 4, (100.0, 120.0, 90.0, 110.0), -0.07, 0.15) == pytest.approx(93.0)

    # chi cham tp (high=118 >= 115) -> chot loi tai 115
    assert evaluate_exit_price(100.0, 4, (100.0, 118.0, 98.0, 110.0), -0.07, 0.15) == pytest.approx(115.0)

    # het phien 10 khong cham sl/tp -> dong lenh theo gia close
    assert evaluate_exit_price(100.0, 10, (102.0, 105.0, 99.0, 104.0), -0.07, 0.15) == pytest.approx(104.0)


def test_simulate_strategy_fees_and_open_t_plus_1() -> None:
    """kiem tra khop mua tai open_{t+1}, tru phi/thue 0.40% va dong lenh dung han."""
    dates = pd.bdate_range("2025-01-02", periods=15)
    prices = pd.DataFrame(
        {
            "date": dates,
            "ticker": "FPT",
            "open": [100.0] * 15,
            "high": [101.0] * 15,
            "low": [99.0] * 15,
            "close": [100.0] * 15,
        }
    )
    # phien 0 phat tin hieu, phien 1 khop mua tai open=100, gia di ngang -> lo dung ~0.40% phi/thue
    preds = pd.DataFrame(
        {
            "date": dates,
            "ticker": "FPT",
            "proba_lgbm": [0.80] + [0.10] * 14,
        }
    )
    metrics, eq = simulate_strategy(
        df_pred=preds,
        df_prices=prices,
        proba_col="proba_lgbm",
        threshold=0.55,
        initial_capital_vnd=100_000_000.0,
        top_k=1,
        max_slots=1,
        stop_loss=None,
        take_profit=None,
    )
    assert metrics["total_trades"] == 1.0
    assert metrics["win_rate_pct"] == 0.0
    # 100tr * (1 - 0.0015) * (1 - 0.0025) = 99,600,375 VND
    assert metrics["final_capital_vnd"] == pytest.approx(99_600_375.0, abs=1.0)
    assert metrics["total_fees_and_tax_vnd"] == pytest.approx(399_625.0, abs=1.0)
    assert len(eq) == 15


def test_purge_validation_tail_removes_exact_sessions() -> None:
    """kiem tra ham purge loai bo chinh xac 10 phien cuoi cua moi ma trong validation."""
    dates = pd.bdate_range("2024-01-02", periods=30)
    rows = [{"date": d, "ticker": t, "split": "validation"} for t in ("FPT", "HPG") for d in dates]
    df_val = pd.DataFrame(rows)

    purged = purge_validation_tail(df_val, purge_window=10)
    assert len(purged) == 40
    for ticker in ("FPT", "HPG"):
        sub = purged[purged["ticker"] == ticker]
        assert len(sub) == 20
        assert sub["date"].max() == dates[19]


def test_metrics_and_sbv_savings_zero_drawdown() -> None:
    """kiem tra cagr, drawdown va chien luoc gui tiet kiem sbv luon co drawdown = 0%."""
    nav = pd.Series([100.0, 120.0, 90.0, 110.0])
    dd = compute_drawdown_series(nav)
    assert dd.min() == pytest.approx(-25.0)
    assert compute_cagr_pct(100.0, 121.0, 504) == pytest.approx(10.0, abs=1e-4)

    dates = pd.bdate_range("2025-01-02", periods=60)
    macro = pd.DataFrame({"date": dates, "sbv_policy_rate": np.full(len(dates), 4.5)})
    metrics, eq = simulate_sbv_savings(dates, macro, initial_capital_vnd=100_000_000.0)
    assert metrics["max_drawdown_pct"] == 0.0
    assert (eq["drawdown_pct"] == 0.0).all()
    assert metrics["final_capital_vnd"] > 100_000_000.0
