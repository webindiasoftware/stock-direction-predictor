"""Automated tests for data normalization, feature engineering, and ML pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from stock_predictor.data import (
    ALL_STOCKS,
    INDIAN_NSE_STOCKS,
    StockInfo,
    generate_sample_ohlcv,
    normalize_ohlcv_dataframe,
)
from stock_predictor.features import (
    FEATURE_COLUMNS,
    build_feature_dataset,
    compute_technical_indicators,
)
from stock_predictor.models import classify_verdict, evaluate_and_predict, scan_watchlist


def test_normalize_ohlcv_handles_multiindex_and_sorts() -> None:
    dates = pd.to_datetime(["2026-01-03", "2026-01-01", "2026-01-02"]).tz_localize("UTC")
    cols = pd.MultiIndex.from_product([["Open", "High", "Low", "Close", "Volume"], ["AAPL"]])
    raw = pd.DataFrame(
        [
            [102.0, 104.0, 101.0, 103.0, 2000.0],
            [100.0, 101.0, 99.0, 100.5, 1000.0],
            [101.0, 103.0, 100.0, 102.0, 1500.0],
        ],
        index=dates,
        columns=cols,
    )

    cleaned = normalize_ohlcv_dataframe(raw)
    assert list(cleaned.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert cleaned.index.tz is None
    assert cleaned.index.is_monotonic_increasing
    assert cleaned["Close"].iloc[0] == pytest.approx(100.5)


def test_normalize_ohlcv_rejects_empty_dataframe() -> None:
    with pytest.raises(ValueError, match="No price history"):
        normalize_ohlcv_dataframe(pd.DataFrame())


def test_technical_indicators_bounds_and_no_lookahead_leakage() -> None:
    ohlcv = generate_sample_ohlcv(days=300, seed=7)
    indicators = compute_technical_indicators(ohlcv)

    for col in FEATURE_COLUMNS:
        assert col in indicators.columns

    valid_rsi = indicators["RSI_14"].dropna()
    assert (valid_rsi >= 0.0).all()
    assert (valid_rsi <= 100.0).all()

    # Mutating the final day's price must not alter any prior day's feature values.
    mutated = ohlcv.copy()
    mutated.iloc[-1, mutated.columns.get_loc("Close")] *= 1.35
    mutated.iloc[-1, mutated.columns.get_loc("High")] *= 1.35
    mutated_ind = compute_technical_indicators(mutated)

    pd.testing.assert_frame_equal(
        indicators.iloc[:-1][list(FEATURE_COLUMNS)],
        mutated_ind.iloc[:-1][list(FEATURE_COLUMNS)],
    )


def test_build_feature_dataset_separates_latest_row() -> None:
    ohlcv = generate_sample_ohlcv(days=250, seed=11)
    labeled_df, latest_row = build_feature_dataset(ohlcv)

    assert len(latest_row) == 1
    assert latest_row.index[0] == ohlcv.index[-1]
    assert labeled_df.index[-1] < latest_row.index[0]
    assert set(labeled_df["Target"].unique()).issubset({0, 1})
    assert not labeled_df[list(FEATURE_COLUMNS)].isna().any().any()
    assert not latest_row[list(FEATURE_COLUMNS)].isna().any().any()


def test_evaluate_and_predict_multi_model_report() -> None:
    ohlcv = generate_sample_ohlcv(days=400, seed=21)
    report = evaluate_and_predict(ohlcv, test_ratio=0.2, confidence_threshold=0.5, random_state=42)

    assert set(report.results.keys()) == {
        "Logistic Regression",
        "Random Forest",
        "Gradient Boosting",
    }
    assert report.best_model_name in report.results
    assert report.consensus_direction in {"UP", "DOWN"}
    assert 0.0 <= report.consensus_prob_up <= 1.0
    assert report.train_size > report.test_size > 0

    for name, res in report.results.items():
        assert 0.0 <= res.accuracy <= 1.0
        assert 0.0 <= res.cv_accuracy <= 1.0
        assert 0.0 <= res.roc_auc <= 1.0
        assert res.confusion.shape == (2, 2)
        assert int(res.confusion.sum()) == report.test_size
        assert len(res.strategy_cumulative_return) == report.test_size
        assert len(res.feature_importances) == len(FEATURE_COLUMNS)
        assert res.next_day_signal.model_name == name
        assert res.next_day_signal.direction in {"UP", "DOWN"}
        assert res.next_day_signal.prob_up + res.next_day_signal.prob_down == pytest.approx(1.0)


def test_dashboard_helpers_and_plotly_chart_generation() -> None:
    import plotly.graph_objects as go
    import app as dashboard_app

    ohlcv, info = dashboard_app.load_market_data("DEMO", "5y", use_demo=True)
    assert info.ticker == "DEMO"
    assert len(ohlcv) == 750

    report, indicators = dashboard_app.run_pipeline(
        ohlcv,
        test_ratio=0.2,
        confidence_threshold=0.5,
    )
    assert report.best_model_name in report.results
    fig = dashboard_app.plot_price_and_technicals(indicators, lookback_days=126, ticker=info.ticker)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) >= 8

    kind, title, body = classify_verdict(report)
    assert kind in {"success", "warning", "error"}
    assert title
    assert body


def test_scan_watchlist_ranks_and_handles_bad_ticker() -> None:
    def _mock_loader(sym: str, _period: str) -> tuple[pd.DataFrame, StockInfo]:
        if sym == "BAD":
            raise ValueError("Ticker not found")
        seed = 10 if sym == "AAA" else 20
        return (
            generate_sample_ohlcv(days=300, seed=seed),
            StockInfo(ticker=sym, name=f"{sym} Corp", currency="USD", exchange="MOCK"),
        )

    df, errors = scan_watchlist(
        ["AAA", "aaa", "BAD", "BBB"],
        data_loader=_mock_loader,
    )
    assert len(df) == 2
    assert set(df["Ticker"]) == {"AAA", "BBB"}
    assert len(errors) == 1
    assert "BAD" in errors[0]
    assert df["Edge vs Base"].iloc[0] >= df["Edge vs Base"].iloc[1]


def test_indian_nse_directory_loaded() -> None:
    assert len(INDIAN_NSE_STOCKS) > 2000
    assert "RELIANCE.NS" in INDIAN_NSE_STOCKS
    assert "TCS.NS" in INDIAN_NSE_STOCKS
    assert "AAPL" in ALL_STOCKS
    assert "RELIANCE.NS" in ALL_STOCKS

