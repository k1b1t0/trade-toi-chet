"""
engine mo phong danh muc giao dich chuan t+3 (xap xi bao thu luat t+2.5 san hose).
khop mua open_{t+1}, gioi han toi da max_slots vi the mo dong thoi va tai dau tu lai kep.
"""

import pandas as pd

from src.backtesting.constants import (
    DEFAULT_INITIAL_CAPITAL_VND,
    DEFAULT_MAX_SLOTS,
    DEFAULT_STOP_LOSS,
    DEFAULT_TAKE_PROFIT,
    DEFAULT_THRESHOLD,
    DEFAULT_TOP_K,
    SELL_COST_RATE,
)
from src.backtesting.metrics import compute_drawdown_series, summarize_nav_performance
from src.backtesting.order_rules import (
    OpenPosition,
    build_price_lookup,
    evaluate_exit_price,
)
from src.config import TARGET_THRESHOLD, VN_BUY_FEE


def simulate_strategy(
    df_pred: pd.DataFrame,
    df_prices: pd.DataFrame,
    proba_col: str,
    threshold: float = DEFAULT_THRESHOLD,
    initial_capital_vnd: float = DEFAULT_INITIAL_CAPITAL_VND,
    top_k: int = DEFAULT_TOP_K,
    max_slots: int = DEFAULT_MAX_SLOTS,
    stop_loss: float | None = DEFAULT_STOP_LOSS,
    take_profit: float | None = DEFAULT_TAKE_PROFIT,
    df_macro: pd.DataFrame | None = None,
) -> tuple[dict[str, float], pd.DataFrame]:
    """mo phong in-memory 1 chien luoc (dung chung cho cli backtest va slider tab 4 streamlit)."""
    if df_pred.empty or proba_col not in df_pred.columns:
        empty_eq = pd.DataFrame(columns=["date", "nav", "drawdown_pct"])
        metrics = summarize_nav_performance(empty_eq, initial_capital_vnd, 0, 0.0, 0.0, 0.0, df_macro)
        return metrics, empty_eq

    pred = df_pred[["date", "ticker", proba_col]].copy()
    pred["date"] = pd.to_datetime(pred["date"])
    trading_dates = sorted(pred["date"].unique())
    pred_by_date = {dt: grp for dt, grp in pred.groupby("date", sort=False)}
    price_lookup = build_price_lookup(df_prices)

    cash = float(initial_capital_vnd)
    total_fees = 0.0
    positions: list[OpenPosition] = []
    pending_tickers: list[str] = []
    gross_returns: list[float] = []
    net_returns: list[float] = []
    nav_records: list[dict[str, object]] = []

    for idx, dt in enumerate(trading_dates):
        # 1. khop lenh mua tu tin hieu phien truoc tai gia open_{t+1}
        free_slots = max_slots - len(positions)
        if pending_tickers and free_slots > 0 and cash > 0.0:
            buyable = [
                t for t in pending_tickers
                if (t, dt) in price_lookup and price_lookup[(t, dt)][0] > 0.0
            ][:free_slots]
            if buyable:
                alloc = cash / float(free_slots)
                for ticker in buyable:
                    entry_open = price_lookup[(ticker, dt)][0]
                    buy_fee = alloc * VN_BUY_FEE
                    shares = (alloc - buy_fee) / entry_open
                    cash -= alloc
                    total_fees += buy_fee
                    positions.append(OpenPosition(ticker, idx, entry_open, shares, alloc, entry_open))

        # 2. quet dong lenh theo luat t+3 va sl/tp
        still_open: list[OpenPosition] = []
        for pos in positions:
            ohlc = price_lookup.get((pos.ticker, dt))
            if ohlc is None:
                still_open.append(pos)
                continue
            pos.last_close = ohlc[3]
            exit_px = evaluate_exit_price(pos.entry_price, idx - pos.entry_idx, ohlc, stop_loss, take_profit)
            if exit_px is not None:
                gross_val = pos.shares * exit_px
                sell_cost = gross_val * SELL_COST_RATE
                net_val = gross_val - sell_cost
                cash += net_val
                total_fees += sell_cost
                gross_returns.append((exit_px / pos.entry_price) - 1.0)
                net_returns.append((net_val / pos.cost_basis) - 1.0)
            else:
                still_open.append(pos)
        positions = still_open

        # 3. dinh gia nav cuoi phien theo gia dong cua
        equity_val = sum(pos.shares * pos.last_close for pos in positions)
        nav_records.append({"date": dt, "nav": cash + equity_val})

        # 4. tao danh sach tin hieu mua cho phien ke tiep (khong trung ma dang giu)
        held = {pos.ticker for pos in positions}
        day_pred = pred_by_date.get(dt)
        if day_pred is not None:
            sig = day_pred[(day_pred[proba_col] >= threshold) & (~day_pred["ticker"].isin(held))]
            sig = sig.sort_values(by=[proba_col, "ticker"], ascending=[False, True])
            pending_tickers = sig["ticker"].astype(str).head(top_k).tolist()
        else:
            pending_tickers = []

    equity_df = pd.DataFrame(nav_records)
    equity_df["drawdown_pct"] = compute_drawdown_series(equity_df["nav"])
    n_trades = len(net_returns)
    win_rate = (sum(r > 0.0 for r in net_returns) / n_trades * 100.0) if n_trades > 0 else 0.0
    precision = (sum(r > TARGET_THRESHOLD for r in gross_returns) / n_trades) if n_trades > 0 else 0.0
    metrics = summarize_nav_performance(
        equity_df, initial_capital_vnd, n_trades, win_rate, precision, total_fees, df_macro=df_macro
    )
    return metrics, equity_df
