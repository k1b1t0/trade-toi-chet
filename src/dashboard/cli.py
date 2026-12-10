"""
giao dien dong lenh khoi dong web dashboard streamlit cho phan he 05.
cach chay: uv run python -m src.dashboard.cli
"""

import argparse
import subprocess
import sys
from pathlib import Path

APP_PATH = Path(__file__).resolve().with_name("app.py")
DEFAULT_PORT: int = 8501


def main() -> None:
    """khoi dong streamlit app va chuyen tiep tham so port/headless."""
    parser = argparse.ArgumentParser(
        description="TradeToiChet — run the Streamlit dashboard (Phan he 05)"
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Streamlit server port")
    parser.add_argument("--headless", action="store_true", help="Do not auto-open browser")
    args = parser.parse_args()

    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(APP_PATH),
        "--server.port",
        str(args.port),
    ]
    if args.headless:
        command.append("--server.headless")
        command.append("true")
    print("=== [DASHBOARD] launching:", " ".join(command))
    completed = subprocess.run(command, check=False)
    raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
