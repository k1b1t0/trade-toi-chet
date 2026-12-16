"""
hang so va schema chuan hop dong cho phan he processing (tang 2).
dinh nghia nguong bao ve chia 0, tham so pca/graph va thu tu 56 cot features_all.
"""

# nguong epsilon chong chia cho 0 va tham so lam sach / do thi
EPS: float = 1e-8
RETURN_1D_CLIP: float = 0.15
CORR_THRESHOLD: float = 0.60
N_CLUSTERS: int = 4
TRADING_DAYS_PER_YEAR: int = 252

# danh sach 4 cot nhan du bao (cho phep NaN/NA o 10 phien live)
TARGET_COLS: list[str] = [
    "target_return_10d",
    "target_class",
    "max_high_next_10d",
    "min_low_next_10d",
]

# thu tu 56 cot chuan hop dong cho data/processed/features_all.parquet
FEATURES_SCHEMA_COLS: list[str] = [
    "date",
    "ticker",
    "sector",
    "split",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "return_1d",
    "return_3d",
    "return_5d",
    "return_10d",
    "return_20d",
    "return_60d",
    "sma_10",
    "sma_20",
    "sma_50",
    "ema_12",
    "ema_26",
    "price_to_sma20",
    "sma10_to_sma50",
    "macd",
    "macd_signal",
    "macd_hist",
    "macd_norm",
    "macd_hist_norm",
    "rsi_14",
    "stoch_k",
    "stoch_d",
    "bb_upper_ratio",
    "bb_lower_ratio",
    "bb_width",
    "atr_14",
    "natr_14",
    "volatility_10d",
    "volatility_20d",
    "ln_volume",
    "volume_to_sma20",
    "obv_slope_5d",
    "sentiment_score",
    "sentiment_ma5",
    "news_count",
    "vnindex_return_1d",
    "vnindex_return_10d",
    "vnindex_volatility_20d",
    "relative_strength_vs_vnindex",
    "usd_vnd_rate",
    "sbv_policy_rate",
    "month",
    "weekday",
    "quarter",
    *TARGET_COLS,
]

CLUSTERS_SCHEMA_COLS: list[str] = [
    "ticker",
    "sector",
    "mean_annual_return",
    "annual_volatility",
    "sharpe_hist",
    "pca_1",
    "pca_2",
    "cluster_id",
    "cluster_name",
]

PAGERANK_SCHEMA_COLS: list[str] = [
    "ticker",
    "sector",
    "pagerank_score",
    "degree_centrality",
    "connected_peers",
]
