"""
dieu phoi pipeline tu dong hoa 3 che do: mock (sinh mau), offline (data san co), live (keo moi).
day la logic chung cho main.py cua phan he 05.
"""

import importlib
import time
from collections.abc import Callable
from pathlib import Path

from scripts.generate_mock_data import MOCK_FILE_NAMES, build_all
from scripts.validate_mock_outputs import read_frame, validate_mock_outputs
from src.backtesting.pipeline import run_backtest_simulations
from src.config import END_DATE, START_DATE, VN30_TICKERS
from src.modeling.exporter import train_and_evaluate_all_models


def _step(name: str, func: Callable[..., object], *args: object) -> None:
    """chay 1 buoc pipeline, do thoi gian va in log co tien to phan he."""
    started = time.perf_counter()
    func(*args)
    print(f"[{name}] done in {time.perf_counter() - started:.2f}s")


def _print_result_table(processed_dir: Path) -> None:
    """in bang tong ket cac file dau ra cua pipeline."""
    print("=== [DASHBOARD] pipeline artifacts ===")
    for name in MOCK_FILE_NAMES:
        path = processed_dir / name
        if not path.exists():
            print(f"  [MISSING] {name}")
            continue
        frame = read_frame(path)
        print(f"  [OK] {name}: {frame.shape[0]} rows x {frame.shape[1]} cols")


def run_mock_mode(raw_dir: Path, processed_dir: Path) -> int:
    """sinh du lieu mau + kiem thu nhanh toan bo hop dong trong ~10 giay."""
    print("=== [DASHBOARD] mode=MOCK: generate sample data & contract checks ===")
    build_all(raw_dir, processed_dir)
    if not validate_mock_outputs(processed_dir):
        print("=== [DASHBOARD] mock contract check FAILED ===")
        return 1
    print("=== [DASHBOARD] mock contract check PASSED (9/9 files) ===")
    return 0


def _load_processing_entrypoints() -> tuple[Callable[..., object], Callable[..., object]] | None:
    """thu nap 2 entrypoint cua phan he 02 qua importlib, tra none neu chua merge code."""
    processing = importlib.import_module("src.processing")
    build_features = getattr(processing, "build_feature_dataset", None)
    eda_graph = getattr(processing, "run_eda_and_graph_analysis", None)
    if build_features is None or eda_graph is None:
        return None
    return build_features, eda_graph


def run_offline_mode(raw_dir: Path, processed_dir: Path) -> int:
    """chay pipeline tang 2 -> 4 tren data/raw san co, khong can mang internet."""
    print("=== [DASHBOARD] mode=OFFLINE: run pipeline on existing data/raw ===")
    if not (raw_dir / "prices.parquet").exists():
        print("[DASHBOARD] missing data/raw/prices.parquet — run ingestion first")
        return 2

    features_path = processed_dir / "features_all.parquet"
    entrypoints = _load_processing_entrypoints()
    if entrypoints is None:
        print("[PROCESSING] entrypoint of phan he 02 not merged — fallback to existing features")
        if not features_path.exists():
            print("[DASHBOARD] run mock first: uv run python -m scripts.generate_mock_data")
            return 2
    else:
        build_features, eda_graph = entrypoints
        _step("PROCESSING build_feature_dataset", build_features, raw_dir, processed_dir)
        _step("PROCESSING run_eda_and_graph_analysis", eda_graph, features_path, processed_dir)

    _step(
        "MODELING train_and_evaluate_all_models",
        train_and_evaluate_all_models,
        features_path,
        processed_dir,
    )
    predictions_path = processed_dir / "predictions.parquet"
    _step(
        "BACKTESTING run_backtest_simulations",
        run_backtest_simulations,
        predictions_path,
        raw_dir,
        processed_dir,
    )
    _print_result_table(processed_dir)
    return 0


def run_live_mode(raw_dir: Path, processed_dir: Path) -> int:
    """keo du lieu moi nhat tu api + cafef roi chay tiep chuoi offline."""
    print("=== [DASHBOARD] mode=LIVE: fetch latest data then run full pipeline ===")
    from src.ingestion import run_ingestion, run_news_crawler

    _step("INGESTION run_ingestion", run_ingestion, START_DATE, END_DATE, raw_dir)
    _step("INGESTION run_news_crawler", run_news_crawler, VN30_TICKERS, raw_dir)
    return run_offline_mode(raw_dir, processed_dir)
