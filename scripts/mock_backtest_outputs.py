"""
sinh threshold_tuning.csv, backtest_summary.csv va equity_curve.parquet gia lap.
cac chi so co quy luat hop ly: nguong cao thi precision tang, so lenh giam, cagr dao dong.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.mock_equity_outputs import build_mock_equity_curve
from scripts.mock_summary_outputs import build_mock_backtest_summary
from src.backtesting.constants import (
    DEFAULT_INITIAL_CAPITAL_VND,
    THRESHOLD_GRID,
    THRESHOLD_TUNING_COLS,
    TUNING_CANDIDATE_COLS,
)
from src.config import RANDOM_SEED

# so lenh co ban tai nguong 0.50 cho tung model (giam dan theo nguong)
_BASE_TRADES: dict[str, int] = {"proba_rf": 172, "proba_lgbm": 158}


def build_mock_threshold_tuning(n_val_days: int = 246) -> pd.DataFrame:
    """quet luoi nguong 0.50 -> 0.70 cho 2 model ung vien voi quy luat gia lap."""
    rng = np.random.default_rng(RANDOM_SEED)
    rows: list[dict[str, object]] = []
    for model_col in TUNING_CANDIDATE_COLS:
        for tau in THRESHOLD_GRID:
            total_trades = max(
                4, int(_BASE_TRADES[model_col] * (0.78 - tau) / 0.28) + int(rng.integers(-6, 7))
            )
            precision = round(
                min(0.88, 0.50 + 0.60 * (tau - 0.50) + (0.02 if model_col == "proba_lgbm" else 0.0)),
                4,
            )
            win_rate = round(48.0 + 16.0 * (tau - 0.50) + rng.normal(0.0, 1.4), 4)
            cagr = round(
                (9.5 if model_col == "proba_rf" else 10.6) * np.exp(-((tau - 0.60) ** 2) / 0.006)
                + rng.normal(0.0, 0.7),
                4,
            )
            sharpe = round(max(0.15, cagr / 11.0 + rng.normal(0.0, 0.15)), 4)
            max_dd = round(-(6.0 + 10.4 * (tau - 0.50) + abs(rng.normal(0.0, 1.2))), 4)
            rows.append(
                {
                    "model_col": model_col,
                    "threshold": round(float(tau), 2),
                    "total_trades": total_trades,
                    "avg_trades_per_day": round(total_trades / float(max(n_val_days, 1)), 4),
                    "precision": precision,
                    "win_rate_pct": win_rate,
                    "net_return_pct": round(cagr * 1.12, 4),
                    "cagr_pct": cagr,
                    "sharpe_ratio": sharpe,
                    "max_drawdown_pct": max_dd,
                }
            )
    return pd.DataFrame(rows, columns=THRESHOLD_TUNING_COLS)


def build_mock_backtest_outputs(
    predictions: pd.DataFrame,
    raw_dir: Path,
    processed_dir: Path,
    initial_capital_vnd: float = DEFAULT_INITIAL_CAPITAL_VND,
) -> None:
    """xuat 3 file threshold_tuning.csv, backtest_summary.csv, equity_curve.parquet."""
    processed_dir.mkdir(parents=True, exist_ok=True)

    n_val_days = int(predictions[predictions["split"] == "validation"]["date"].nunique())
    tuning = build_mock_threshold_tuning(max(n_val_days, 1))
    tuning.to_csv(processed_dir / "threshold_tuning.csv", index=False)

    equity = build_mock_equity_curve(predictions, raw_dir, initial_capital_vnd)
    equity.to_parquet(processed_dir / "equity_curve.parquet", index=False)

    summary = build_mock_backtest_summary(equity, initial_capital_vnd)
    summary.to_csv(processed_dir / "backtest_summary.csv", index=False)
