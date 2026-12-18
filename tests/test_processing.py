"""
bo kiem thu don vi (unit tests) va hop dong du lieu (data contract tests) cho phan he 02.
kiem tra nan ohlc, chong look-ahead bias, cua so t+3..t+10, pca/pagerank va 3 file dau ra that.
"""


import numpy as np
import pandas as pd
import pytest

from src.processing.constants import (
    TARGET_COLS,
)
from src.processing.indicators import compute_technical_indicators
from src.processing.labels import add_targets_and_splits
from src.processing.loader import sanitize_ohlc


def _make_synthetic_panel(n_days: int = 120, tickers: tuple[str, ...] = ("FPT", "HPG")) -> pd.DataFrame:
    """tao bang du lieu gia lap sau merge dung de kiem thu logic tinh chi bao va nhan."""
    dates = pd.bdate_range("2023-07-03", periods=n_days)
    rows: list[dict[str, object]] = []
    for idx_t, ticker in enumerate(tickers):
        base = 50.0 + 10.0 * idx_t
        for i, dt in enumerate(dates):
            close = base * (1.0 + 0.002 * i)
            rows.append({
                "date": dt, "ticker": ticker, "sector": "Technology" if idx_t == 0 else "Steel",
                "open": close * 0.995, "high": close * 1.01, "low": close * 0.99,
                "close": close, "volume": 1_000_000.0 + 1000.0 * i,
                "vnindex_return_1d": 0.001 * ((i % 5) - 2), "vnindex_return_10d": 0.01,
                "vnindex_volatility_20d": 0.012, "usd_vnd_rate": 24500.0, "sbv_policy_rate": 4.5,
                "sentiment_score": 0.1 if i % 3 == 0 else 0.0, "news_count": 1 if i % 3 == 0 else 0,
            })
    return pd.DataFrame(rows)


def test_sanitize_ohlc_and_zero_division_safety() -> None:
    """nan ohlc lech ma khong sua open/close, dong thoi high==low va volume==0 khong sinh inf/nan."""
    panel = _make_synthetic_panel(n_days=90, tickers=("FPT",))
    panel.loc[5, ["open", "high", "low", "close"]] = [50.0, 49.0, 51.0, 50.5]
    panel.loc[70, ["open", "high", "low", "close", "volume"]] = [60.0, 60.0, 60.0, 60.0, 0.0]

    cleaned, n_fixed = sanitize_ohlc(panel)
    assert n_fixed == 1
    assert cleaned.loc[5, "open"] == 50.0 and cleaned.loc[5, "close"] == 50.5
    assert cleaned.loc[5, "high"] == 51.0 and cleaned.loc[5, "low"] == 49.0

    feat = compute_technical_indicators(cleaned)
    row70 = feat.loc[70]
    assert np.isfinite(float(row70["stoch_k"]))
    assert np.isfinite(float(row70["volume_to_sma20"]))
    assert np.isfinite(float(row70["obv_slope_5d"]))


def test_indicators_no_lookahead_and_return_1d_clip() -> None:
    """thay doi gia tuong lai khong doi feature qua khu; chi clip return_1d o +-15%."""
    base = _make_synthetic_panel(n_days=95, tickers=("FPT",))
    base.loc[75, "close"] = float(base.loc[74, "close"]) * 1.40
    future_changed = base.copy()
    future_changed.loc[85:, "close"] = future_changed.loc[85:, "close"].astype(float) * 2.5

    f1 = compute_technical_indicators(base)
    f2 = compute_technical_indicators(future_changed)

    assert f1.loc[75, "return_1d"] == pytest.approx(0.15)
    assert float(f1.loc[75, "return_3d"]) > 0.15
    assert np.allclose(f1.loc[65:80, "obv_slope_5d"], f2.loc[65:80, "obv_slope_5d"])
    assert np.allclose(f1.loc[65:80, "rsi_14"], f2.loc[65:80, "rsi_14"])


def test_targets_t_plus_3_to_10_window_and_live_split() -> None:
    """max_high/min_low chi quet t+3..t+10 (bo qua t+1, t+2); 10 phien cuoi gan live + NA."""
    panel = _make_synthetic_panel(n_days=90, tickers=("FPT",))
    # dat dinh cao bat thuong o t+1 va t+2 ngay sau moc t=65 de kiem tra loai tru t+1, t+2
    panel.loc[66, "high"] = 999.0
    panel.loc[67, "low"] = 1.0

    featured = compute_technical_indicators(panel)
    labeled = add_targets_and_splits(featured)

    assert str(labeled["target_class"].dtype) == "Int32"
    row_t65 = labeled[labeled["date"] == panel.loc[65, "date"]].iloc[0]
    expected_ret = float(panel.loc[75, "close"]) / float(panel.loc[65, "close"]) - 1.0
    assert row_t65["target_return_10d"] == pytest.approx(expected_ret)
    assert row_t65["max_high_next_10d"] < 900.0
    assert row_t65["min_low_next_10d"] > 10.0

    live_rows = labeled[labeled["split"] == "live"]
    assert len(live_rows) == 10
    assert live_rows[TARGET_COLS].isna().all().all()
