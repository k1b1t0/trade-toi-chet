"""
hang so cau hinh cho phan he backtesting va mo phong giao dich t+3 (xap xi t+2.5 hose).
dinh nghia luoi nguong xac suat, metadata 6 chien luoc va schema cac bang dau ra.
"""

from src.config import VN_BUY_FEE, VN_SELL_FEE, VN_SELL_TAX

# tham so mo phong von va quan tri rui ro mac dinh
DEFAULT_INITIAL_CAPITAL_VND: float = 100_000_000.0
TRADING_DAYS_PER_YEAR: int = 252
DEFAULT_MAX_SLOTS: int = 10
DEFAULT_TOP_K: int = 3
DEFAULT_STOP_LOSS: float = -0.07
DEFAULT_TAKE_PROFIT: float = 0.15
DEFAULT_RF_ANNUAL_RATE: float = 0.045
DEFAULT_THRESHOLD: float = 0.55

# chi phi giao dich 1 chieu ban (phi ban + thue ban) va tong phi 2 chieu
SELL_COST_RATE: float = VN_SELL_FEE + VN_SELL_TAX
ROUND_TRIP_COST_RATE: float = VN_BUY_FEE + SELL_COST_RATE

# luoi nguong xac suat quet tren tap validation (0.50 -> 0.70, buoc 0.02)
THRESHOLD_GRID: list[float] = [round(0.50 + 0.02 * i, 2) for i in range(11)]
TUNING_CANDIDATE_COLS: list[str] = ["proba_rf", "proba_lgbm"]
MIN_TRADES_FOR_SELECTION: int = 10

# dinh danh va ten hien thi cua 6 chien luoc so sanh tren tap test
STRATEGY_NAMES: dict[str, str] = {
    "sbv_savings": "Savings Benchmark (SBV Policy Rate)",
    "vnindex_bh": "Buy & Hold VN-Index",
    "equal_weight_vn30": "Equal-Weight VN30",
    "rf_rule": "Random Forest (Val-Tuned Threshold)",
    "mlp_sota": "MLP Neural Net (PLOS ONE 2025)",
    "best_model_top3": "Best-Model Top-3 + T+3 StopLoss/TakeProfit",
}

# thu tu cot chuan hop dong theo docs/architecture/API_CONTRACTS.md (muc 5)
THRESHOLD_TUNING_COLS: list[str] = [
    "model_col",
    "threshold",
    "total_trades",
    "avg_trades_per_day",
    "precision",
    "win_rate_pct",
    "net_return_pct",
    "cagr_pct",
    "sharpe_ratio",
    "max_drawdown_pct",
]

BACKTEST_SUMMARY_COLS: list[str] = [
    "strategy_id",
    "strategy_name",
    "initial_capital_vnd",
    "final_capital_vnd",
    "total_return_pct",
    "cagr_pct",
    "sharpe_ratio",
    "sortino_ratio",
    "max_drawdown_pct",
    "total_trades",
    "win_rate_pct",
    "total_fees_and_tax_vnd",
]

EQUITY_CURVE_COLS: list[str] = [
    "date",
    "sbv_savings_nav",
    "vnindex_nav",
    "equal_weight_vn30_nav",
    "rf_rule_nav",
    "mlp_sota_nav",
    "best_model_top3_nav",
    "best_model_drawdown_pct",
    "vnindex_drawdown_pct",
]
