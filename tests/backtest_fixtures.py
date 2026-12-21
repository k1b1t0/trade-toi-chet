"""
du lieu gia lap dung chung cho bo kiem thu tich hop phan he backtesting.
"""

from pathlib import Path

import numpy as np
import pandas as pd


def create_synthetic_backtest_inputs(base_dir: Path) -> tuple[Path, Path, Path]:
    """tao du lieu gia lap gom validation (2024) va test (2025) cho 4 ma vn30 + vnindex."""
    raw_dir = base_dir / "raw"
    processed_dir = base_dir / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    val_dates = pd.bdate_range("2024-09-02", periods=45)
    test_dates = pd.bdate_range("2025-01-02", periods=45)
    all_dates = val_dates.append(test_dates)

    tickers = ["FPT", "HPG", "VCB", "MWG"]
    price_rows: list[dict[str, object]] = []
    pred_rows: list[dict[str, object]] = []

    for ticker in tickers:
        px = 50.0
        for dt in all_dates:
            ret = float(rng.normal(0.002, 0.015))
            open_p = px
            close_p = max(10.0, px * (1.0 + ret))
            high_p = max(open_p, close_p) * 1.015
            low_p = min(open_p, close_p) * 0.985
            price_rows.append(
                {
                    "date": dt,
                    "ticker": ticker,
                    "open": open_p,
                    "high": high_p,
                    "low": low_p,
                    "close": close_p,
                    "volume": 1_000_000.0,
                    "sector": "Banking",
                }
            )
            split = "validation" if dt <= pd.Timestamp("2024-12-31") else "test"
            pred_rows.append(
                {
                    "date": dt,
                    "ticker": ticker,
                    "sector": "Banking",
                    "split": split,
                    "close": close_p,
                    "target_return_10d": 0.02,
                    "target_class": 1,
                    "max_high_next_10d": high_p * 1.05,
                    "min_low_next_10d": low_p * 0.95,
                    "vnindex_return_1d": 0.001,
                    "proba_rf": float(rng.uniform(0.45, 0.75)),
                    "proba_lgbm": float(rng.uniform(0.45, 0.78)),
                    "proba_mlp_sota": float(rng.uniform(0.45, 0.72)),
                }
            )
            px = close_p

    # them chi so vnindex vao prices.parquet va macro.parquet
    vni_close = 1250.0
    macro_rows: list[dict[str, object]] = []
    for dt in all_dates:
        vni_ret = float(rng.normal(0.0005, 0.008))
        vni_close = vni_close * (1.0 + vni_ret)
        price_rows.append(
            {
                "date": dt,
                "ticker": "VNINDEX",
                "open": vni_close,
                "high": vni_close * 1.005,
                "low": vni_close * 0.995,
                "close": vni_close,
                "volume": 500_000_000.0,
                "sector": "Index",
            }
        )
        macro_rows.append(
            {
                "date": dt,
                "vnindex_close": vni_close,
                "vnindex_return_1d": vni_ret,
                "vnindex_volatility_20d": 0.01,
                "usd_vnd_rate": 25_000.0,
                "sbv_policy_rate": 4.5,
            }
        )

    pd.DataFrame(price_rows).to_parquet(raw_dir / "prices.parquet", index=False)
    pd.DataFrame(macro_rows).to_parquet(raw_dir / "macro.parquet", index=False)
    pred_path = processed_dir / "predictions.parquet"
    pd.DataFrame(pred_rows).to_parquet(pred_path, index=False)
    return pred_path, raw_dir, processed_dir
