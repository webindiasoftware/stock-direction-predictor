"""Market data fetching and normalization utilities."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

REQUIRED_OHLCV_COLUMNS = ("Open", "High", "Low", "Close", "Volume")

POPULAR_TICKERS: dict[str, str] = {
    "AAPL": "Apple Inc. (NASDAQ)",
    "MSFT": "Microsoft Corp. (NASDAQ)",
    "NVDA": "NVIDIA Corp. (NASDAQ)",
    "GOOGL": "Alphabet Inc. (NASDAQ)",
    "AMZN": "Amazon.com Inc. (NASDAQ)",
    "META": "Meta Platforms Inc. (NASDAQ)",
    "TSLA": "Tesla Inc. (NASDAQ)",
    "RELIANCE.NS": "Reliance Industries (NSE)",
    "TCS.NS": "Tata Consultancy Services (NSE)",
    "INFY.NS": "Infosys Ltd. (NSE)",
    "HDFCBANK.NS": "HDFC Bank Ltd. (NSE)",
    "ICICIBANK.NS": "ICICI Bank Ltd. (NSE)",
    "SBIN.NS": "State Bank of India (NSE)",
    "ITC.NS": "ITC Ltd. (NSE)",
    "BHARTIARTL.NS": "Bharti Airtel Ltd. (NSE)",
    "LT.NS": "Larsen & Toubro Ltd. (NSE)",
    "^GSPC": "S&P 500 Index",
    "^NSEI": "NIFTY 50 Index",
    "^BSESN": "BSE SENSEX Index",
}

INDIA_NIFTY_50: tuple[str, ...] = (
    "ADANIENT.NS",
    "ADANIPORTS.NS",
    "APOLLOHOSP.NS",
    "ASIANPAINT.NS",
    "AXISBANK.NS",
    "BAJAJ-AUTO.NS",
    "BAJFINANCE.NS",
    "BAJAJFINSV.NS",
    "BEL.NS",
    "BHARTIARTL.NS",
    "BPCL.NS",
    "BRITANNIA.NS",
    "CIPLA.NS",
    "COALINDIA.NS",
    "DRREDDY.NS",
    "EICHERMOT.NS",
    "GRASIM.NS",
    "HCLTECH.NS",
    "HDFCBANK.NS",
    "HDFCLIFE.NS",
    "HEROMOTOCO.NS",
    "HINDALCO.NS",
    "HINDUNILVR.NS",
    "ICICIBANK.NS",
    "INDUSINDBK.NS",
    "INFY.NS",
    "ITC.NS",
    "JIOFIN.NS",
    "JSWSTEEL.NS",
    "KOTAKBANK.NS",
    "LT.NS",
    "M&M.NS",
    "MARUTI.NS",
    "NESTLEIND.NS",
    "NTPC.NS",
    "ONGC.NS",
    "POWERGRID.NS",
    "RELIANCE.NS",
    "SBILIFE.NS",
    "SBIN.NS",
    "SHRIRAMFIN.NS",
    "SUNPHARMA.NS",
    "TATACONSUM.NS",
    "TATASTEEL.NS",
    "TCS.NS",
    "TECHM.NS",
    "TITAN.NS",
    "TRENT.NS",
    "ULTRACEMCO.NS",
    "WIPRO.NS",
)


def load_indian_nse_stocks() -> dict[str, str]:
    """Load all NSE-listed Indian equities from the bundled official directory."""
    csv_path = Path(__file__).resolve().parent / "nse_equities.csv"
    if not csv_path.exists():
        return {}
    stocks: dict[str, str] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            ticker = (row.get("ticker") or "").strip().upper()
            name = (row.get("name") or "").strip()
            if ticker and name:
                stocks[ticker] = name
    return stocks


INDIAN_NSE_STOCKS: dict[str, str] = load_indian_nse_stocks()
ALL_STOCKS: dict[str, str] = {**POPULAR_TICKERS, **INDIAN_NSE_STOCKS}

MARKET_GROUPS: dict[str, list[str]] = {
    "India NSE Top 10": [
        "RELIANCE.NS",
        "TCS.NS",
        "HDFCBANK.NS",
        "ICICIBANK.NS",
        "INFY.NS",
        "SBIN.NS",
        "BHARTIARTL.NS",
        "ITC.NS",
        "LT.NS",
        "HINDUNILVR.NS",
    ],
    "India NIFTY Large-Cap (50)": list(INDIA_NIFTY_50),
    "India NSE Banking & Finance (8)": [
        "HDFCBANK.NS",
        "ICICIBANK.NS",
        "SBIN.NS",
        "KOTAKBANK.NS",
        "AXISBANK.NS",
        "BAJFINANCE.NS",
        "BAJAJFINSV.NS",
        "JIOFIN.NS",
    ],
    "India NSE IT & Tech (5)": ["TCS.NS", "INFY.NS", "HCLTECH.NS", "WIPRO.NS", "TECHM.NS"],
    "US Top Shares (7)": ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA"],
    "All Popular Shares (19)": list(POPULAR_TICKERS.keys()),
    "Market Indices (3)": ["^GSPC", "^NSEI", "^BSESN"],
}


@dataclass(frozen=True)
class StockInfo:
    """Metadata describing the loaded ticker."""

    ticker: str
    name: str
    currency: str
    exchange: str


def normalize_ohlcv_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize downloaded OHLCV data into a clean single-index DataFrame."""
    if df is None or df.empty:
        raise ValueError("No price history returned for the requested ticker.")

    cleaned = df.copy()
    if isinstance(cleaned.columns, pd.MultiIndex):
        cleaned.columns = cleaned.columns.get_level_values(0)

    cleaned = cleaned.loc[:, ~cleaned.columns.duplicated()]
    missing = [col for col in REQUIRED_OHLCV_COLUMNS if col not in cleaned.columns]
    if missing:
        raise ValueError(f"Missing required OHLCV columns: {', '.join(missing)}")

    cleaned = cleaned[list(REQUIRED_OHLCV_COLUMNS)].copy()
    cleaned.index = pd.to_datetime(cleaned.index)
    if cleaned.index.tz is not None:
        cleaned.index = cleaned.index.tz_localize(None)
    cleaned = cleaned.sort_index()
    cleaned = cleaned.dropna(subset=["Open", "High", "Low", "Close"])
    cleaned["Volume"] = cleaned["Volume"].fillna(0.0)
    cleaned = cleaned[cleaned["Close"] > 0]

    if cleaned.empty:
        raise ValueError("Price history contains no valid positive closing prices.")
    return cleaned


def fetch_stock_data(ticker: str, period: str = "5y") -> tuple[pd.DataFrame, StockInfo]:
    """Download historical daily OHLCV data and metadata from Yahoo Finance."""
    symbol = ticker.strip().upper()
    if not symbol:
        raise ValueError("Ticker symbol cannot be empty.")

    import yfinance as yf

    raw = yf.download(
        tickers=symbol,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
    )
    ohlcv = normalize_ohlcv_dataframe(raw)

    name = ALL_STOCKS.get(symbol, symbol)
    currency = "INR" if symbol.endswith((".NS", ".BO")) or symbol == "^NSEI" else "USD"
    exchange = "NSE/BSE" if currency == "INR" else "Market"

    try:
        fast_info = yf.Ticker(symbol).fast_info
        if fast_info:
            currency = fast_info.get("currency") or currency
            exchange = fast_info.get("exchange") or exchange
    except Exception:
        # Metadata lookup is best-effort; price history is sufficient.
        pass

    info = StockInfo(ticker=symbol, name=name, currency=currency, exchange=exchange)
    return ohlcv, info


def generate_sample_ohlcv(days: int = 750, seed: int = 42, start_price: float = 150.0) -> pd.DataFrame:
    """Generate deterministic synthetic OHLCV data for offline demos and tests."""
    if days < 100:
        raise ValueError("days must be at least 100 to compute rolling indicators.")

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=pd.Timestamp("2026-12-08"), periods=days)

    # Combine mild drift, cyclical momentum, and noise to simulate realistic price swings.
    t = np.arange(days)
    regime = 0.0004 + 0.0012 * np.sin(2 * np.pi * t / 45.0)
    returns = regime + rng.normal(0.0, 0.015, size=days)
    close = start_price * np.cumprod(1.0 + returns)

    open_noise = rng.normal(0.0, 0.004, size=days)
    open_price = np.roll(close, 1) * (1.0 + open_noise)
    open_price[0] = start_price

    spread = np.abs(rng.normal(0.008, 0.004, size=days))
    high = np.maximum(open_price, close) * (1.0 + spread)
    low = np.minimum(open_price, close) * (1.0 - spread)
    volume = rng.integers(1_000_000, 12_000_000, size=days).astype(float)

    return pd.DataFrame(
        {
            "Open": open_price,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": volume,
        },
        index=dates,
    )
