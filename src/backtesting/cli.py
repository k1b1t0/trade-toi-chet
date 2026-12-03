"""
giao dien dong lenh (cli) chay doc lap phan he backtesting.
cach chay: uv run python -m src.backtesting.cli
"""

import argparse
import logging
import time
from pathlib import Path

import pandas as pd

from src.backtesting.pipeline import run_backtest_simulations
from src.config import DATA_PROCESSED_DIR, DATA_RAW_DIR


def main() -> None:
    """diem khoi chay cli cho pipeline quet nguong va mo phong giao dich t+3."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        description="TradeToiChet — Quantitative Backtesting & T+3 Simulation CLI"
    )
    parser.add_argument(
        "--predictions-path",
        type=Path,
        default=DATA_PROCESSED_DIR / "predictions.parquet",
        help="Path to input predictions.parquet",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DATA_RAW_DIR,
        help="Directory containing prices.parquet and macro.parquet",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DATA_PROCESSED_DIR,
        help="Directory to save threshold_tuning.csv, backtest_summary.csv, equity_curve.parquet",
    )
    args = parser.parse_args()

    t0 = time.time()
    print("=== [BACKTESTING] Starting Threshold Tuning & T+3 Simulation Pipeline ===")
    run_backtest_simulations(
        predictions_path=args.predictions_path,
        raw_dir=args.raw_dir,
        processed_dir=args.output_dir,
    )

    summary = pd.read_csv(args.output_dir / "backtest_summary.csv")
    cols = ["strategy_name", "cagr_pct", "sharpe_ratio", "max_drawdown_pct", "win_rate_pct"]
    print(summary[cols].to_string(index=False))
    print(f"=== [BACKTESTING] Pipeline completed successfully in {time.time() - t0:.2f}s ===")


if __name__ == "__main__":
    main()
