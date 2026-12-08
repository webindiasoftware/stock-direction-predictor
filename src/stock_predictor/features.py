"""Technical indicator computation and supervised dataset builder."""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS: tuple[str, ...] = (
    "Return_1d",
    "Return_2d",
    "Return_5d",
    "Return_10d",
    "Intraday_Range",
    "Candle_Body",
    "Price_to_SMA5",
    "Price_to_SMA10",
    "Price_to_SMA20",
    "Price_to_SMA50",
    "SMA5_to_SMA20",
    "SMA10_to_SMA50",
    "RSI_14",
    "MACD_Hist",
    "BB_Position",
    "BB_Width",
    "ATR_Pct",
    "Volatility_10d",
    "Volatility_20d",
    "Volume_Ratio_20d",
    "DayOfWeek",
)


def _compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Compute Wilder-style Relative Strength Index bounded in [0, 100]."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # When avg_loss is 0 and avg_gain > 0, RSI is 100; when both are 0, neutral 50.
    rsi = rsi.where(avg_loss > 0, np.where(avg_gain > 0, 100.0, 50.0))
    return rsi.clip(0.0, 100.0)


def compute_technical_indicators(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Compute technical indicators strictly from past and current day OHLCV values."""
    df = ohlcv.copy()
    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    open_p = df["Open"]
    volume = df["Volume"]

    # Returns & candle geometry
    df["Return_1d"] = close.pct_change(1)
    df["Return_2d"] = close.pct_change(2)
    df["Return_5d"] = close.pct_change(5)
    df["Return_10d"] = close.pct_change(10)
    df["Intraday_Range"] = (high - low) / close
    df["Candle_Body"] = (close - open_p) / open_p.replace(0.0, np.nan)

    # Moving averages
    df["SMA_5"] = close.rolling(5).mean()
    df["SMA_10"] = close.rolling(10).mean()
    df["SMA_20"] = close.rolling(20).mean()
    df["SMA_50"] = close.rolling(50).mean()

    df["Price_to_SMA5"] = (close / df["SMA_5"]) - 1.0
    df["Price_to_SMA10"] = (close / df["SMA_10"]) - 1.0
    df["Price_to_SMA20"] = (close / df["SMA_20"]) - 1.0
    df["Price_to_SMA50"] = (close / df["SMA_50"]) - 1.0
    df["SMA5_to_SMA20"] = (df["SMA_5"] / df["SMA_20"]) - 1.0
    df["SMA10_to_SMA50"] = (df["SMA_10"] / df["SMA_50"]) - 1.0

    # Momentum oscillators
    df["RSI_14"] = _compute_rsi(close, window=14)

    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema_12 - ema_26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    # Normalize histogram by price so scale is comparable across price levels.
    df["MACD_Hist"] = (df["MACD"] - df["MACD_Signal"]) / close

    # Bollinger Bands (20-day, 2 std)
    bb_std = close.rolling(20).std()
    df["BB_Upper"] = df["SMA_20"] + 2.0 * bb_std
    df["BB_Lower"] = df["SMA_20"] - 2.0 * bb_std
    bb_span = (df["BB_Upper"] - df["BB_Lower"]).replace(0.0, np.nan)
    df["BB_Position"] = (close - df["BB_Lower"]) / bb_span
    df["BB_Width"] = bb_span / df["SMA_20"]

    # Average True Range (14-day) & Volatility
    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["ATR_14"] = true_range.rolling(14).mean()
    df["ATR_Pct"] = df["ATR_14"] / close
    df["Volatility_10d"] = df["Return_1d"].rolling(10).std()
    df["Volatility_20d"] = df["Return_1d"].rolling(20).std()

    # Volume participation
    vol_sma_20 = volume.rolling(20).mean().replace(0.0, np.nan)
    df["Volume_Ratio_20d"] = (volume / vol_sma_20).fillna(1.0)

    df["DayOfWeek"] = df.index.day_of_week.astype(float)
    return df


def build_feature_dataset(ohlcv: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build labeled historical dataset and extract latest unlabelled inference row.

    Returns:
        labeled_df: Historical rows containing FEATURE_COLUMNS, Next_Close, Next_Return, and Target (1=Up, 0=Down).
        latest_row: Single-row DataFrame (most recent trading day) with FEATURE_COLUMNS for next-day forecasting.
    """
    enriched = compute_technical_indicators(ohlcv)
    enriched["Next_Close"] = enriched["Close"].shift(-1)
    enriched["Next_Return"] = (enriched["Next_Close"] / enriched["Close"]) - 1.0
    enriched["Target"] = np.where(
        enriched["Next_Close"].notna(),
        (enriched["Next_Close"] > enriched["Close"]).astype(float),
        np.nan,
    )

    valid_features = enriched.dropna(subset=list(FEATURE_COLUMNS)).copy()
    if len(valid_features) < 60:
        raise ValueError(
            f"Not enough historical rows after computing indicators ({len(valid_features)} available, need at least 60)."
        )

    latest_row = valid_features.iloc[[-1]].copy()
    labeled_df = valid_features.dropna(subset=["Target"]).copy()
    labeled_df["Target"] = labeled_df["Target"].astype(int)

    if len(labeled_df) < 50:
        raise ValueError("Insufficient labeled trading days to train and evaluate models.")

    return labeled_df, latest_row
