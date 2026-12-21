"""
script cli chay toan bo pipeline dau-cuoi cua he thong trade toi chet bang 1 lenh duy nhat.
cach chay: uv run python main.py --mode mock | offline | live (mac dinh: offline).
mode mock tu choi ghi de data/processed da co ket qua, tru khi them --force.
"""

import argparse
import sys
import time
from collections.abc import Callable
from pathlib import Path

from src.config import DATA_PROCESSED_DIR, DATA_RAW_DIR
from src.dashboard.pipeline import run_live_mode, run_mock_mode, run_offline_mode

# file dau ra cua pipeline that; neu da ton tai thi mode mock se ghi de bang du lieu gia
_GUARD_FILE = "predictions.parquet"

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
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow --mode mock to overwrite existing outputs in data/processed",
    )
    args = parser.parse_args()

    # chan mode mock ghi de ket qua that trong data/processed neu khong co --force
    if args.mode == "mock" and (DATA_PROCESSED_DIR / _GUARD_FILE).exists() and not args.force:
        print(f"[DASHBOARD] Refusing --mode mock: {DATA_PROCESSED_DIR} already has pipeline outputs.")
        print("[DASHBOARD] Mock data would overwrite them. Re-run with --force to proceed anyway.")
        sys.exit(2)

    started = time.perf_counter()
    print("=== [DASHBOARD] TradeToiChet end-to-end pipeline ===")
    exit_code = _RUNNERS[args.mode](DATA_RAW_DIR, DATA_PROCESSED_DIR)
    elapsed = time.perf_counter() - started
    print(f"=== [DASHBOARD] mode={args.mode} finished in {elapsed:.2f}s (exit={exit_code}) ===")
    print("=== [DASHBOARD] open dashboard: uv run streamlit run src/dashboard/app.py ===")
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
