# Share Market UP / DOWN Direction Predictor

A Python machine-learning project and interactive Streamlit dashboard that predicts whether a stock's next trading day close will move **UP** or **DOWN** using technical indicators and live market data from Yahoo Finance.

## Features

- **Live & Offline Data**: Fetches daily OHLCV data for US, Global, and Indian (NSE/BSE) tickers via `yfinance`, plus a deterministic offline sample mode.
- **Technical Indicators (No Lookahead Leakage)**: Computes returns, SMA/EMA crossovers, RSI (14), MACD histogram, Bollinger Band position & width, ATR %, rolling volatility, and volume ratio strictly from historical data.
- **Multi-Model Comparison**: Trains and compares **Logistic Regression**, **Random Forest**, and **Gradient Boosting** using chronological train/test splits and walk-forward `TimeSeriesSplit` cross-validation.
- **Interactive Dashboard**: Candlestick + indicator subplots, next-day consensus & per-model probability forecasts, confusion matrices, feature importances, and an out-of-sample strategy vs. Buy & Hold backtest.

## Quick Start

```powershell
# 1. Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Run the Streamlit web dashboard
streamlit run app.py

# 3. Run the automated test suite
pytest -v
```

## Install as a Windows Desktop App (No Daily Terminal Needed)

```powershell
# Install Desktop shortcut, Start Menu shortcut, and Windows boot auto-start
powershell -ExecutionPolicy Bypass -File .\scripts\install_windows_app.ps1 -AutoStart

# Remove shortcuts and auto-start
powershell -ExecutionPolicy Bypass -File .\scripts\uninstall_windows_app.ps1
```

## Deploy to the Cloud (Free via Streamlit Community Cloud)

1. Create a new repository on GitHub (e.g. `stock-direction-predictor`).
2. Push this folder to GitHub:
   ```powershell
   git remote add origin https://github.com/<your-username>/stock-direction-predictor.git
   git push -u origin main
   ```
3. Go to [share.streamlit.io](https://share.streamlit.io) (or click **Deploy → Deploy now** in the app), pick your repository, set **Main file path** to `app.py`, and click **Deploy**.

> **Disclaimer**: Financial markets are noisy and unpredictable. This project is intended strictly for educational and analytical exploration, not financial or investment advice.
