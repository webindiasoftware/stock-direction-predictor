"""Streamlit web dashboard for Share Market UP/DOWN Direction Prediction."""

from __future__ import annotations

from pathlib import Path
import importlib
import sys

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# Ensure src/ is importable even if package is not editable-installed.
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import stock_predictor.data as _data_mod  # noqa: E402
import stock_predictor.models as _models_mod  # noqa: E402

# Reload submodules if a long-running Streamlit server cached older versions in sys.modules.
if not hasattr(_data_mod, "INDIAN_NSE_STOCKS"):
    importlib.reload(_data_mod)
if not hasattr(_models_mod, "scan_watchlist"):
    importlib.reload(_models_mod)

from stock_predictor.data import (  # noqa: E402
    ALL_STOCKS,
    INDIAN_NSE_STOCKS,
    MARKET_GROUPS,
    POPULAR_TICKERS,
    StockInfo,
    fetch_stock_data,
    generate_sample_ohlcv,
)
from stock_predictor.features import compute_technical_indicators  # noqa: E402
from stock_predictor.models import (  # noqa: E402
    EvaluationReport,
    classify_verdict,
    evaluate_and_predict,
    scan_watchlist,
)

def _configure_page() -> None:
    st.set_page_config(
        page_title="Share Market Direction Predictor",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .signal-card {
            padding: 1rem 1.2rem;
            border-radius: 0.75rem;
            border: 1px solid rgba(128, 128, 128, 0.25);
            background-color: rgba(128, 128, 128, 0.06);
            margin-bottom: 0.5rem;
        }
        .badge-up {
            color: #0f9d58;
            font-weight: 700;
            font-size: 1.25rem;
        }
        .badge-down {
            color: #d93025;
            font-weight: 700;
            font-size: 1.25rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(ttl=900, show_spinner=False)
def load_market_data(ticker: str, period: str, use_demo: bool) -> tuple[pd.DataFrame, StockInfo]:
    if use_demo:
        ohlcv = generate_sample_ohlcv(days=750, seed=42)
        info = StockInfo(
            ticker="DEMO",
            name="Simulated Equity (Offline Sample)",
            currency="USD",
            exchange="SIM",
        )
        return ohlcv, info
    return fetch_stock_data(ticker, period=period)


@st.cache_data(ttl=900, show_spinner=False)
def run_pipeline(
    ohlcv: pd.DataFrame,
    test_ratio: float,
    confidence_threshold: float,
) -> tuple[EvaluationReport, pd.DataFrame]:
    report = evaluate_and_predict(
        ohlcv,
        test_ratio=test_ratio,
        confidence_threshold=confidence_threshold,
    )
    indicators = compute_technical_indicators(ohlcv)
    return report, indicators


def plot_price_and_technicals(indicators: pd.DataFrame, lookback_days: int, ticker: str) -> go.Figure:
    """Build multi-panel Plotly chart for price, Bollinger Bands, Volume, RSI, and MACD."""
    view = indicators.tail(lookback_days) if lookback_days > 0 else indicators

    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.5, 0.14, 0.18, 0.18],
        subplot_titles=(
            f"{ticker} Price, Moving Averages & Bollinger Bands",
            "Volume",
            "RSI (14)",
            "MACD (12, 26, 9)",
        ),
    )

    fig.add_trace(
        go.Candlestick(
            x=view.index,
            open=view["Open"],
            high=view["High"],
            low=view["Low"],
            close=view["Close"],
            name="OHLC",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=view.index, y=view["SMA_20"], name="SMA 20", line=dict(color="#1f77b4", width=1.4)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=view.index, y=view["SMA_50"], name="SMA 50", line=dict(color="#ff7f0e", width=1.4)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=view.index,
            y=view["BB_Upper"],
            name="BB Upper",
            line=dict(color="rgba(150, 150, 150, 0.5)", dash="dot", width=1),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=view.index,
            y=view["BB_Lower"],
            name="BB Lower",
            line=dict(color="rgba(150, 150, 150, 0.5)", dash="dot", width=1),
            fill="tonexty",
            fillcolor="rgba(150, 150, 150, 0.08)",
        ),
        row=1,
        col=1,
    )

    vol_colors = [
        "#0f9d58" if c >= o else "#d93025" for c, o in zip(view["Close"], view["Open"])
    ]
    fig.add_trace(
        go.Bar(x=view.index, y=view["Volume"], name="Volume", marker_color=vol_colors, showlegend=False),
        row=2,
        col=1,
    )

    fig.add_trace(
        go.Scatter(x=view.index, y=view["RSI_14"], name="RSI 14", line=dict(color="#9467bd", width=1.6)),
        row=3,
        col=1,
    )
    fig.add_hline(y=70, line_dash="dash", line_color="rgba(217, 48, 37, 0.6)", row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="rgba(15, 157, 88, 0.6)", row=3, col=1)

    macd_hist = view["MACD"] - view["MACD_Signal"]
    hist_colors = ["#0f9d58" if v >= 0 else "#d93025" for v in macd_hist.fillna(0.0)]
    fig.add_trace(
        go.Bar(x=view.index, y=macd_hist, name="MACD Hist", marker_color=hist_colors, showlegend=False),
        row=4,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=view.index, y=view["MACD"], name="MACD", line=dict(color="#1f77b4", width=1.3)),
        row=4,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=view.index, y=view["MACD_Signal"], name="Signal", line=dict(color="#ff7f0e", width=1.3)),
        row=4,
        col=1,
    )

    fig.update_layout(
        height=760,
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def main() -> None:
    _configure_page()
    st.title("📈 Share Market UP / DOWN Direction Predictor")
    st.caption(
        "Compares Logistic Regression, Random Forest, and Gradient Boosting on technical indicators "
        "with chronological train/test validation and walk-forward cross-validation."
    )

    with st.sidebar:
        st.header("Configuration")
        data_mode = st.radio(
            "Data Source",
            options=["Live (Yahoo Finance)", "Demo (Offline Sample)"],
            index=0,
        )
        use_demo = data_mode.startswith("Demo")

        nse_count = len(INDIAN_NSE_STOCKS)
        market_scope = st.radio(
            "Stock Directory",
            options=[
                f"All India NSE ({nse_count:,})",
                "Popular (India + US)",
                f"All Combined ({len(ALL_STOCKS):,})",
            ],
            index=0,
            disabled=use_demo,
        )
        if market_scope.startswith("All India"):
            catalog = INDIAN_NSE_STOCKS or POPULAR_TICKERS
            default_sym = "RELIANCE.NS" if "RELIANCE.NS" in catalog else next(iter(catalog))
        elif market_scope.startswith("Popular"):
            catalog = POPULAR_TICKERS
            default_sym = "AAPL"
        else:
            catalog = ALL_STOCKS
            default_sym = "RELIANCE.NS" if "RELIANCE.NS" in catalog else next(iter(catalog))

        preset_options = list(catalog.keys())
        default_idx = preset_options.index(default_sym) if default_sym in preset_options else 0
        selected_preset = st.selectbox(
            "Search Stock by Name or Symbol",
            options=preset_options,
            index=default_idx,
            format_func=lambda sym: f"{sym} — {catalog[sym]}",
            disabled=use_demo,
            help="Click and start typing any company name or NSE symbol (e.g., TATA, MRF, ZOMATO, HDFC).",
        )
        custom_ticker = st.text_input(
            "Or enter any Yahoo Finance / BSE ticker",
            value="",
            placeholder="e.g. RELIANCE.BO, TSLA, BTC-USD",
            disabled=use_demo,
        )
        ticker = (custom_ticker.strip() or selected_preset).upper()

        period = st.selectbox(
            "Historical Window",
            options=["1y", "2y", "5y", "10y"],
            index=2,
            disabled=use_demo,
        )
        test_pct = st.slider("Out-of-Sample Test Split (%)", min_value=15, max_value=35, value=20, step=5)
        threshold = st.slider(
            "UP Probability Threshold",
            min_value=0.50,
            max_value=0.65,
            value=0.50,
            step=0.01,
            help="Higher thresholds trade fewer days in the backtest, requiring stronger UP conviction.",
        )

        st.divider()
        st.info(
            "**Disclaimer:** Stock market prediction is inherently noisy and uncertain. "
            "This project is for educational and analytical exploration only — not financial advice."
        )

    try:
        with st.spinner(f"Loading market data for {ticker}..."):
            ohlcv, info = load_market_data(ticker, period, use_demo)
    except Exception as exc:
        st.error(f"Could not load market data for **{ticker}**: {exc}")
        st.caption(
            "Tip: Check your internet connection and ticker symbol (use `.NS` for NSE India, `.BO` for BSE), "
            "or switch to **Demo (Offline Sample)** in the sidebar."
        )
        return

    report: EvaluationReport | None = None
    model_error: str | None = None
    try:
        with st.spinner("Computing indicators and training ML models..."):
            report, indicators = run_pipeline(
                ohlcv,
                test_ratio=test_pct / 100.0,
                confidence_threshold=threshold,
            )
    except Exception as exc:
        indicators = compute_technical_indicators(ohlcv)
        model_error = str(exc)

    latest_date = pd.Timestamp(ohlcv.index[-1])
    latest_close = float(ohlcv["Close"].iloc[-1])
    prev_close = float(ohlcv["Close"].iloc[-2]) if len(ohlcv) >= 2 else latest_close
    daily_change_pct = ((latest_close / prev_close) - 1.0) * 100.0 if prev_close > 0 else 0.0

    st.subheader(f"{info.name} ({info.ticker})")
    if report is not None:
        st.caption(
            f"Exchange: {info.exchange} • Currency: {info.currency} • "
            f"Latest Trading Day: {report.latest_date.strftime('%Y-%m-%d')} • "
            f"Train: {report.train_size} days / Test: {report.test_size} days"
        )

        best_res = report.results[report.best_model_name]
        consensus_emoji = "🟢 UP" if report.consensus_direction == "UP" else "🔴 DOWN"
        best_emoji = "🟢 UP" if best_res.next_day_signal.direction == "UP" else "🔴 DOWN"

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            label=f"Latest Close ({info.currency})",
            value=f"{report.latest_close:,.2f}",
            delta=f"{report.latest_daily_change_pct:+.2f}%",
        )
        k2.metric(
            label="Next-Day Consensus",
            value=consensus_emoji,
            delta=f"Avg P(UP): {report.consensus_prob_up * 100:.1f}%",
        )
        k3.metric(
            label=f"Best Model ({report.best_model_name})",
            value=best_emoji,
            delta=f"Confidence: {best_res.next_day_signal.confidence * 100:.1f}%",
        )
        k4.metric(
            label="Best Test Accuracy",
            value=f"{best_res.accuracy * 100:.1f}%",
            delta=f"Base UP rate: {report.baseline_up_rate * 100:.1f}%",
        )

        verdict_kind, verdict_title, verdict_body = classify_verdict(report)
        verdict_msg = f"**{verdict_title}** — {verdict_body}"
        if verdict_kind == "success":
            st.success(verdict_msg)
        elif verdict_kind == "error":
            st.error(verdict_msg)
        else:
            st.warning(verdict_msg)

        st.markdown("#### Next-Trading-Day Model Forecasts")
        vote_cols = st.columns(len(report.results))
        for col, (model_name, res) in zip(vote_cols, report.results.items()):
            sig = res.next_day_signal
            badge_cls = "badge-up" if sig.direction == "UP" else "badge-down"
            arrow = "▲ UP" if sig.direction == "UP" else "▼ DOWN"
            is_best = " ⭐ Best" if model_name == report.best_model_name else ""
            with col:
                st.markdown(
                    f"""
                    <div class="signal-card">
                        <div><strong>{model_name}</strong>{is_best}</div>
                        <div class="{badge_cls}">{arrow}</div>
                        <div>P(UP): {sig.prob_up * 100:.1f}% | P(DOWN): {sig.prob_down * 100:.1f}%</div>
                        <div style="font-size:0.85rem; opacity:0.8;">Test Acc: {res.accuracy * 100:.1f}% • CV: {res.cv_accuracy * 100:.1f}%</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    else:
        st.caption(
            f"Exchange: {info.exchange} • Currency: {info.currency} • "
            f"Latest Trading Day: {latest_date.strftime('%Y-%m-%d')} • "
            f"Available Days: {len(ohlcv)}"
        )
        st.metric(
            label=f"Latest Close ({info.currency})",
            value=f"{latest_close:,.2f}",
            delta=f"{daily_change_pct:+.2f}%",
        )
        st.warning(
            f"**Not enough trading history for ML prediction on {info.ticker}:** {model_error} "
            f"At least ~110 trading days (~5 months) are needed for 50-day indicators and train/test validation. "
            f"You can still inspect the price chart and recent data below, or pick another stock / use **All Shares Scanner**."
        )

    tab_chart, tab_scanner, tab_models, tab_backtest, tab_data = st.tabs(
        [
            "📊 Price & Technicals",
            "🔍 All Shares Scanner",
            "🤖 Model Comparison",
            "📈 Backtest & Drivers",
            "🧾 Recent Data",
        ]
    )

    with tab_chart:
        range_label = st.radio(
            "Chart Range",
            options=["3M", "6M", "1Y", "All"],
            index=2,
            horizontal=True,
        )
        lookback_map = {"3M": 63, "6M": 126, "1Y": 252, "All": 0}
        fig_price = plot_price_and_technicals(indicators, lookback_map[range_label], info.ticker)
        st.plotly_chart(fig_price, use_container_width=True)

    with tab_scanner:
        st.markdown("#### Multi-Share Direction Scanner")
        st.caption(
            "Scan multiple US and Indian NSE/BSE shares together in one ranked table. "
            "Add any Yahoo Finance ticker (use `.NS` for NSE India, `.BO` for BSE India)."
        )
        scan_col1, scan_col2 = st.columns([1.1, 1.4])
        with scan_col1:
            group_choice = st.selectbox(
                "Market Basket",
                options=list(MARKET_GROUPS.keys()) + ["Pick From All Stocks / Custom"],
                index=0,
            )
        with scan_col2:
            picked_stocks = st.multiselect(
                "Search & Add Any Indian NSE / US Stocks",
                options=list(ALL_STOCKS.keys()),
                format_func=lambda sym: f"{sym} — {ALL_STOCKS[sym]}",
                placeholder="Type any company name or symbol...",
            )

        extra_tickers = st.text_input(
            "Or paste extra comma-separated tickers (e.g. BSE `.BO`)",
            value="",
            placeholder="e.g. RELIANCE.BO, TCS.BO, AMD",
        )

        selected_tickers = [] if group_choice == "Pick From All Stocks / Custom" else list(MARKET_GROUPS[group_choice])
        selected_tickers.extend(picked_stocks)
        if extra_tickers.strip():
            selected_tickers.extend([t.strip() for t in extra_tickers.split(",") if t.strip()])

        if st.button("Scan Shares Now", type="primary", disabled=len(selected_tickers) == 0):
            prog = st.progress(0.0, text="Starting multi-share scan...")

            def _on_progress(done: int, total: int, sym: str) -> None:
                prog.progress(done / total, text=f"Evaluating {sym} ({done}/{total})...")

            demo_loader = None
            if use_demo:
                def _demo_loader(sym: str, _period: str) -> tuple[pd.DataFrame, StockInfo]:
                    seed = sum(ord(ch) for ch in sym) + 42
                    return (
                        generate_sample_ohlcv(days=400, seed=seed),
                        StockInfo(ticker=sym, name=f"{sym} (Sample)", currency="USD", exchange="SIM"),
                    )

                demo_loader = _demo_loader

            scan_df, scan_errors = scan_watchlist(
                selected_tickers,
                period=period,
                test_ratio=test_pct / 100.0,
                confidence_threshold=threshold,
                data_loader=demo_loader,
                progress_callback=_on_progress,
            )
            prog.empty()
            st.session_state["scan_df"] = scan_df
            st.session_state["scan_errors"] = scan_errors

        cached_scan = st.session_state.get("scan_df")
        cached_errors = st.session_state.get("scan_errors", [])
        if isinstance(cached_scan, pd.DataFrame) and not cached_scan.empty:
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Shares Scanned", len(cached_scan))
            s2.metric("Clear UP", int((cached_scan["_verdict_kind"] == "success").sum()))
            s3.metric("Clear DOWN", int((cached_scan["_verdict_kind"] == "error").sum()))
            s4.metric("Mixed / Weak", int((cached_scan["_verdict_kind"] == "warning").sum()))

            display_scan = cached_scan.drop(columns=["_verdict_kind"])
            st.dataframe(
                display_scan.style.format(
                    {
                        "Latest Close": "{:,.2f}",
                        "Daily %": "{:+.2%}",
                        "Avg P(UP)": "{:.1%}",
                        "Best Acc": "{:.1%}",
                        "Base UP Rate": "{:.1%}",
                        "Edge vs Base": "{:+.1%}",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
            st.download_button(
                label="Download Scan Results (CSV)",
                data=display_scan.to_csv(index=False).encode("utf-8"),
                file_name="all_shares_scan.csv",
                mime="text/csv",
            )
        elif isinstance(cached_scan, pd.DataFrame):
            st.info("No shares returned valid predictions.")

        if cached_errors:
            with st.expander(f"Skipped tickers ({len(cached_errors)})"):
                for err in cached_errors:
                    st.write(f"- {err}")

    with tab_models:
        if report is None:
            st.info("Model comparison requires at least ~110 trading days of history.")
        else:
            metrics_rows = []
            for name, res in report.results.items():
                metrics_rows.append(
                    {
                        "Model": name,
                        "Test Accuracy": res.accuracy,
                        "Walk-Forward CV": res.cv_accuracy,
                        "Precision (UP)": res.precision,
                        "Recall (UP)": res.recall,
                        "F1 Score": res.f1,
                        "ROC-AUC": res.roc_auc,
                    }
                )
            metrics_df = pd.DataFrame(metrics_rows)
            st.dataframe(
                metrics_df.style.format(
                    {
                        "Test Accuracy": "{:.2%}",
                        "Walk-Forward CV": "{:.2%}",
                        "Precision (UP)": "{:.2%}",
                        "Recall (UP)": "{:.2%}",
                        "F1 Score": "{:.2%}",
                        "ROC-AUC": "{:.3f}",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

            col_bar, col_cm = st.columns([1.3, 1.0])
            with col_bar:
                fig_cmp = go.Figure()
                for metric_col in ["Test Accuracy", "Walk-Forward CV", "F1 Score", "ROC-AUC"]:
                    fig_cmp.add_trace(
                        go.Bar(
                            name=metric_col,
                            x=metrics_df["Model"],
                            y=metrics_df[metric_col] * 100.0,
                        )
                    )
                fig_cmp.update_layout(
                    title="Model Performance Comparison (%)",
                    barmode="group",
                    yaxis_title="Score (%)",
                    yaxis_range=[0, 100],
                    height=380,
                    margin=dict(l=20, r=20, t=50, b=20),
                )
                st.plotly_chart(fig_cmp, use_container_width=True)

            with col_cm:
                selected_cm_model = st.selectbox(
                    "Confusion Matrix Model",
                    options=list(report.results.keys()),
                    index=list(report.results.keys()).index(report.best_model_name),
                )
                cm = report.results[selected_cm_model].confusion
                fig_cm = go.Figure(
                    data=go.Heatmap(
                        z=cm,
                        x=["Pred DOWN", "Pred UP"],
                        y=["Actual DOWN", "Actual UP"],
                        text=cm,
                        texttemplate="%{text}",
                        colorscale="Blues",
                        showscale=False,
                    )
                )
                fig_cm.update_layout(
                    title=f"Confusion Matrix — {selected_cm_model}",
                    height=330,
                    margin=dict(l=20, r=20, t=50, b=20),
                )
                st.plotly_chart(fig_cm, use_container_width=True)

    with tab_backtest:
        if report is None:
            st.info("Backtesting and feature drivers require at least ~110 trading days of history.")
        else:
            best_res = report.results[report.best_model_name]
            fig_bt = go.Figure()
            fig_bt.add_trace(
                go.Scatter(
                    x=best_res.test_dates,
                    y=best_res.buy_hold_cumulative_return * 100.0,
                    name="Buy & Hold",
                    line=dict(color="#636efa", width=2.2, dash="dash"),
                )
            )
            for name, res in report.results.items():
                fig_bt.add_trace(
                    go.Scatter(
                        x=res.test_dates,
                        y=res.strategy_cumulative_return * 100.0,
                        name=f"{name} Strategy",
                        line=dict(width=2.0),
                    )
                )
            fig_bt.update_layout(
                title="Out-of-Sample Cumulative Return: Long-When-UP Strategy vs Buy & Hold",
                yaxis_title="Cumulative Return (%)",
                height=400,
                margin=dict(l=20, r=20, t=50, b=20),
            )
            st.plotly_chart(fig_bt, use_container_width=True)

            selected_imp_model = st.selectbox(
                "Feature Importance Model",
                options=list(report.results.keys()),
                index=list(report.results.keys()).index(report.best_model_name),
                key="imp_model_select",
            )
            top_imp = report.results[selected_imp_model].feature_importances.head(12).iloc[::-1]
            fig_imp = go.Figure(
                go.Bar(
                    x=top_imp.values * 100.0,
                    y=top_imp.index,
                    orientation="h",
                    marker_color="#00a67d",
                )
            )
            fig_imp.update_layout(
                title=f"Top 12 Predictive Features — {selected_imp_model}",
                xaxis_title="Relative Importance (%)",
                height=380,
                margin=dict(l=20, r=20, t=50, b=20),
            )
            st.plotly_chart(fig_imp, use_container_width=True)

    with tab_data:
        display_cols = [
            "Open",
            "High",
            "Low",
            "Close",
            "Volume",
            "Return_1d",
            "RSI_14",
            "MACD_Hist",
            "BB_Position",
        ]
        recent_df = indicators[display_cols].tail(25).iloc[::-1].copy()
        st.dataframe(recent_df, use_container_width=True)
        csv_bytes = indicators.to_csv().encode("utf-8")
        st.download_button(
            label="Download Full Indicator Dataset (CSV)",
            data=csv_bytes,
            file_name=f"{info.ticker}_indicators.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
