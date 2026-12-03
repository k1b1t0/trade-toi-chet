"""
quy tac khop lenh va thoat lenh theo luat t+3 (xap xi bao thu luat t+2.5 san hose).
ho tro khoa ban 2 phien dau, cat lo gap-down theo gia open va uu tien stop-loss truoc take-profit.
"""

from dataclasses import dataclass

import pandas as pd

from src.config import HOLDING_DAYS, MIN_HOLD_T_PLUS


@dataclass
class OpenPosition:
    """thong tin mot vi the co phieu dang nam giu trong danh muc."""

    ticker: str
    entry_idx: int
    entry_price: float
    shares: float
    cost_basis: float
    last_close: float


def build_price_lookup(
    df_prices: pd.DataFrame,
) -> dict[tuple[str, pd.Timestamp], tuple[float, float, float, float]]:
    """tao tu dien tra cuu ohlc nhanh O(1) theo khoa (ticker, date)."""
    df = df_prices[["ticker", "date", "open", "high", "low", "close"]].copy()
    df["date"] = pd.to_datetime(df["date"])
    lookup: dict[tuple[str, pd.Timestamp], tuple[float, float, float, float]] = {}
    for row in df.itertuples(index=False):
        ts = pd.Timestamp(row.date)
        if not isinstance(ts, pd.Timestamp) or pd.isna(ts):
            continue
        lookup[(str(row.ticker), ts)] = (
            float(row.open),
            float(row.high),
            float(row.low),
            float(row.close),
        )
    return lookup


def evaluate_exit_price(
    entry_price: float,
    sessions_held: int,
    ohlc: tuple[float, float, float, float],
    stop_loss: float | None,
    take_profit: float | None,
) -> float | None:
    """xac dinh gia dong lenh theo luat t+3, uu tien stop-loss truoc take-profit."""
    if sessions_held < MIN_HOLD_T_PLUS:
        return None

    day_open, day_high, day_low, day_close = ohlc
    sl_price = entry_price * (1.0 + stop_loss) if stop_loss is not None else None
    tp_price = entry_price * (1.0 + take_profit) if take_profit is not None else None

    # uu tien cat lo: gap-down qua muc sl thi khop theo gia open thuc te
    if sl_price is not None and day_open <= sl_price:
        return day_open
    if sl_price is not None and day_low <= sl_price:
        return sl_price
    if tp_price is not None and day_open >= tp_price:
        return day_open
    if tp_price is not None and day_high >= tp_price:
        return tp_price
    if sessions_held >= HOLDING_DAYS:
        return day_close
    return None
