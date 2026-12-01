"""
hang so va danh sach dac trung cho phan he modeling (tang 3).
tuan thu tieu chuan kien truc va chong ro ri du lieu tuong lai.
"""

from src.config import HOLDING_DAYS

# cua so purge 10 phien cuoi tap train de triet tieu look-ahead bias
PURGE_WINDOW_SESSIONS: int = HOLDING_DAYS

# danh sach dac trung ty le %, khong don vi, chuan hoa dua vao mo hinh ml
FEATURE_COLS: list[str] = [
    # 1. lag returns (ty le loi nhuan qua khu)
    "return_1d",
    "return_3d",
    "return_5d",
    "return_10d",
    "return_20d",
    "return_60d",
    # 2. xu huong da chuan hoa % (trend normalized)
    "price_to_sma20",
    "sma10_to_sma50",
    "macd_norm",
    "macd_hist_norm",
    # 3. dong luong va bien dong (momentum & volatility)
    "rsi_14",
    "stoch_k",
    "stoch_d",
    "bb_upper_ratio",
    "bb_lower_ratio",
    "bb_width",
    "natr_14",
    "volatility_10d",
    "volatility_20d",
    # 4. khoi luong va dong tien (volume & flow)
    "ln_volume",
    "volume_to_sma20",
    "obv_slope_5d",
    # 5. cam xuc tin tuc va vi mo thi truong
    "sentiment_score",
    "sentiment_ma5",
    "news_count",
    "vnindex_return_1d",
    "vnindex_return_10d",
    "vnindex_volatility_20d",
    "relative_strength_vs_vnindex",
    "usd_vnd_rate",
    "sbv_policy_rate",
    # 6. tinh mua vu theo lich (seasonality)
    "month",
    "weekday",
    "quarter",
]

# cot nhan du bao
TARGET_REG_COL: str = "target_return_10d"
TARGET_CLF_COL: str = "target_class"

# cot dinh danh va gia tri thuc te can giu lai cho backtest
METADATA_COLS: list[str] = [
    "date",
    "ticker",
    "sector",
    "split",
    "close",
    "target_return_10d",
    "target_class",
    "max_high_next_10d",
    "min_low_next_10d",
    "vnindex_return_1d",
]

# anh xa tung dac trung sang nhom nghiep vu theo hop dong feature_importance.csv
FEATURE_GROUP_MAP: dict[str, str] = {
    "return_1d": "LagReturn",
    "return_3d": "LagReturn",
    "return_5d": "LagReturn",
    "return_10d": "LagReturn",
    "return_20d": "LagReturn",
    "return_60d": "LagReturn",
    "price_to_sma20": "Technical",
    "sma10_to_sma50": "Technical",
    "macd_norm": "Technical",
    "macd_hist_norm": "Technical",
    "rsi_14": "Technical",
    "stoch_k": "Technical",
    "stoch_d": "Technical",
    "bb_upper_ratio": "Technical",
    "bb_lower_ratio": "Technical",
    "bb_width": "Technical",
    "natr_14": "Technical",
    "volatility_10d": "Technical",
    "volatility_20d": "Technical",
    "ln_volume": "Volume",
    "volume_to_sma20": "Volume",
    "obv_slope_5d": "Volume",
    "sentiment_score": "Sentiment",
    "sentiment_ma5": "Sentiment",
    "news_count": "Sentiment",
    "vnindex_return_1d": "Macro",
    "vnindex_return_10d": "Macro",
    "vnindex_volatility_20d": "Macro",
    "relative_strength_vs_vnindex": "Macro",
    "usd_vnd_rate": "Macro",
    "sbv_policy_rate": "Macro",
    "month": "Seasonality",
    "weekday": "Seasonality",
    "quarter": "Seasonality",
}
