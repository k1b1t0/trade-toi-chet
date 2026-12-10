"""
script cli chay toan bo pipeline dau-cuoi cua he thong trade toi chet bang 1 lenh duy nhat.
cach chay: uv run python main.py --mode mock | offline | live (mac dinh: offline).
"""

import argparse
import sys
import time
from collections.abc import Callable
from pathlib import Path

from src.config import DATA_PROCESSED_DIR, DATA_RAW_DIR
from src.dashboard.pipeline import run_live_mode, run_mock_mode, run_offline_mode

_RUNNERS: dict[str, Callable[[Path, Path], int]] = {
    "mock": run_mock_mode,
    "offline": run_offline_mode,
    "live": run_live_mode,
}


def main() -> None:
    """phan tich tham so mode, dieu huong sang ham pipeline tuong ung va in tong ket."""
    parser = argparse.ArgumentParser(
        description=(
            "TradeToiChet — end-to-end pipeline CLI. "
            "mock: sinh du lieu mau + kiem thu; offline: chay tren data that san co; "
            "live: keo du lieu moi roi chay toan bo."
        )
    )
    parser.add_argument(
        "--mode",
        choices=sorted(_RUNNERS),
        default="offline",
        help="Pipeline mode (default: offline)",
    )
    args = parser.parse_args()

    started = time.perf_counter()
    print("=== [DASHBOARD] TradeToiChet end-to-end pipeline ===")
    exit_code = _RUNNERS[args.mode](DATA_RAW_DIR, DATA_PROCESSED_DIR)
    elapsed = time.perf_counter() - started
    print(f"=== [DASHBOARD] mode={args.mode} finished in {elapsed:.2f}s (exit={exit_code}) ===")
    print("=== [DASHBOARD] open dashboard: uv run streamlit run src/dashboard/app.py ===")
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
