"""Stock direction prediction package."""

from stock_predictor.data import (
    ALL_STOCKS,
    INDIAN_NSE_STOCKS,
    MARKET_GROUPS,
    POPULAR_TICKERS,
    StockInfo,
    fetch_stock_data,
    generate_sample_ohlcv,
    load_indian_nse_stocks,
)
from stock_predictor.features import FEATURE_COLUMNS, build_feature_dataset, compute_technical_indicators
from stock_predictor.models import (
    EvaluationReport,
    ModelResult,
    PredictionSignal,
    classify_verdict,
    evaluate_and_predict,
    scan_watchlist,
)

__all__ = [
    "ALL_STOCKS",
    "FEATURE_COLUMNS",
    "INDIAN_NSE_STOCKS",
    "MARKET_GROUPS",
    "POPULAR_TICKERS",
    "EvaluationReport",
    "ModelResult",
    "PredictionSignal",
    "StockInfo",
    "build_feature_dataset",
    "classify_verdict",
    "compute_technical_indicators",
    "evaluate_and_predict",
    "fetch_stock_data",
    "generate_sample_ohlcv",
    "load_indian_nse_stocks",
    "scan_watchlist",
]
