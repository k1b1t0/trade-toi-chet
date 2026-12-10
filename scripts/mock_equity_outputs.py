"""
sinh equity_curve.parquet gia lap cho phan he 04.
nav cua vnindex va equal-weight dung gia that, 3 chien luoc model la random walk co drift.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.backtesting.constants import (
    DEFAULT_INITIAL_CAPITAL_VND,
    EQUITY_CURVE_COLS,
)
from src.backtesting.metrics import build_daily_rf_series, compute_drawdown_series
from src.config import RANDOM_SEED, VN30_TICKERS

# (strategy_id, drift ngay, do lech chuan) cho 3 chien luoc model gia lap
_MODEL_WALK_SPECS: dict[str, tuple[float, float]] = {
    "rf_rule": (0.00042, 0.0095),
    "mlp_sota": (0.00055, 0.0102),
    "best_model_top3": (0.00085, 0.0088),
}


def _random_walk_nav(
    rng: np.random.Generator, n: int, drift: float, std: float, capital: float
) -> np.ndarray:
    """tao chuoi nav mo phong tu loi nhuan ngay ngau nhin co drift dinh san."""
    daily = np.clip(rng.normal(drift, std, n), -0.04, 0.04)
    return capital * np.cumprod(1.0 + daily)


def build_mock_equity_curve(
    predictions: pd.DataFrame,
    raw_dir: Path,
    initial_capital_vnd: float = DEFAULT_INITIAL_CAPITAL_VND,
) -> pd.DataFrame:
    """xay dung chuoi nav tung ngay tren tap test cho 6 chien luoc."""
    test_dates = pd.DatetimeIndex(
        sorted(predictions[predictions["split"] == "test"]["date"].unique())
    )
    macro = pd.read_parquet(raw_dir / "macro.parquet")
    prices = pd.read_parquet(raw_dir / "prices.parquet")

    macro_idx = macro.set_index("date").reindex(test_dates).ffill()
    vnindex_nav = initial_capital_vnd * macro_idx["vnindex_close"] / float(
        macro_idx["vnindex_close"].iloc[0]
    )

    pivot = (
        prices[prices["ticker"].isin(VN30_TICKERS)]
        .pivot_table(index="date", columns="ticker", values="close")
        .reindex(test_dates)
        .ffill()
    )
    equal_nav = initial_capital_vnd * (pivot / pivot.iloc[0]).mean(axis=1)

    daily_rf = build_daily_rf_series(test_dates, df_macro=macro)
    sbv_nav = initial_capital_vnd * (1.0 + daily_rf).cumprod()

    rng = np.random.default_rng(RANDOM_SEED)
    n = len(test_dates)
    navs = {
        f"{sid}_nav": _random_walk_nav(rng, n, drift, std, initial_capital_vnd)
        for sid, (drift, std) in _MODEL_WALK_SPECS.items()
    }
    frame = pd.DataFrame(
        {
            "date": test_dates,
            "sbv_savings_nav": sbv_nav.to_numpy(dtype=float),
            "vnindex_nav": vnindex_nav.to_numpy(dtype=float),
            "equal_weight_vn30_nav": equal_nav.to_numpy(dtype=float),
            **navs,
        }
    )
    best_nav = pd.Series(frame["best_model_top3_nav"].to_numpy(dtype=float))
    vni_series = pd.Series(frame["vnindex_nav"].to_numpy(dtype=float))
    frame["best_model_drawdown_pct"] = compute_drawdown_series(best_nav).to_numpy(dtype=float)
    frame["vnindex_drawdown_pct"] = compute_drawdown_series(vni_series).to_numpy(dtype=float)
    return frame[EQUITY_CURVE_COLS]
