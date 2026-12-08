"""Chronological training, walk-forward validation, and next-day prediction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from stock_predictor.data import StockInfo, fetch_stock_data
from stock_predictor.features import FEATURE_COLUMNS, build_feature_dataset


@dataclass(frozen=True)
class PredictionSignal:
    """Next-trading-day directional forecast from a trained model."""

    model_name: str
    direction: str  # "UP" or "DOWN"
    prob_up: float
    prob_down: float
    confidence: float


@dataclass
class ModelResult:
    """Evaluation metrics, test predictions, and next-day forecast for one model."""

    name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    cv_accuracy: float
    confusion: np.ndarray
    test_dates: pd.DatetimeIndex
    y_true: np.ndarray
    y_pred: np.ndarray
    y_prob_up: np.ndarray
    strategy_cumulative_return: pd.Series
    buy_hold_cumulative_return: pd.Series
    feature_importances: pd.Series
    next_day_signal: PredictionSignal


@dataclass
class EvaluationReport:
    """Complete multi-model comparison and consensus prediction."""

    results: dict[str, ModelResult]
    best_model_name: str
    consensus_direction: str
    consensus_prob_up: float
    train_size: int
    test_size: int
    latest_date: pd.Timestamp
    latest_close: float
    prev_close: float
    latest_daily_change_pct: float
    baseline_up_rate: float


def build_candidate_models(random_state: int = 42) -> dict[str, object]:
    """Create the suite of classification models to compare."""
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=random_state)),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=6,
            min_samples_leaf=10,
            random_state=random_state,
            n_jobs=1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.85,
            random_state=random_state,
        ),
    }


def _extract_feature_importance(fitted_model: object, feature_names: list[str]) -> pd.Series:
    """Extract normalized importance scores across linear and tree-based models."""
    estimator = fitted_model
    if isinstance(fitted_model, Pipeline):
        estimator = fitted_model.named_steps["clf"]

    if hasattr(estimator, "feature_importances_"):
        raw = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        raw = np.abs(np.asarray(estimator.coef_, dtype=float)).ravel()
    else:
        raw = np.zeros(len(feature_names), dtype=float)

    total = raw.sum()
    if total > 0:
        raw = raw / total
    return pd.Series(raw, index=feature_names).sort_values(ascending=False)


def _walk_forward_cv_accuracy(model_proto: object, X_train: pd.DataFrame, y_train: pd.Series) -> float:
    """Compute walk-forward TimeSeriesSplit accuracy on the training window."""
    n_splits = min(5, max(2, len(X_train) // 40))
    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores: list[float] = []
    for tr_idx, val_idx in tscv.split(X_train):
        y_fold_train = y_train.iloc[tr_idx]
        if y_fold_train.nunique() < 2:
            continue
        fold_model = clone(model_proto)
        fold_model.fit(X_train.iloc[tr_idx], y_fold_train)
        preds = fold_model.predict(X_train.iloc[val_idx])
        scores.append(float(accuracy_score(y_train.iloc[val_idx], preds)))
    return float(np.mean(scores)) if scores else 0.5


def evaluate_and_predict(
    ohlcv: pd.DataFrame,
    test_ratio: float = 0.2,
    confidence_threshold: float = 0.5,
    random_state: int = 42,
) -> EvaluationReport:
    """Run chronological train/test evaluation and generate next-day UP/DOWN forecasts."""
    if not 0.1 <= test_ratio <= 0.4:
        raise ValueError("test_ratio must be between 0.1 and 0.4.")
    if not 0.5 <= confidence_threshold <= 0.75:
        raise ValueError("confidence_threshold must be between 0.5 and 0.75.")

    labeled_df, latest_row = build_feature_dataset(ohlcv)
    feature_names = list(FEATURE_COLUMNS)

    split_idx = int(len(labeled_df) * (1.0 - test_ratio))
    split_idx = max(30, min(split_idx, len(labeled_df) - 15))

    train_df = labeled_df.iloc[:split_idx]
    test_df = labeled_df.iloc[split_idx:]

    X_train = train_df[feature_names]
    y_train = train_df["Target"]
    X_test = test_df[feature_names]
    y_test = test_df["Target"]
    X_latest = latest_row[feature_names]

    if y_train.nunique() < 2:
        raise ValueError("Training split contains only a single class; try a longer history period.")

    candidates = build_candidate_models(random_state=random_state)
    results: dict[str, ModelResult] = {}

    test_returns = test_df["Next_Return"].fillna(0.0)
    buy_hold_cum = (1.0 + test_returns).cumprod() - 1.0

    for name, proto in candidates.items():
        cv_acc = _walk_forward_cv_accuracy(proto, X_train, y_train)

        # Evaluate on the held-out chronological test window.
        eval_model = clone(proto)
        eval_model.fit(X_train, y_train)
        y_prob_up = eval_model.predict_proba(X_test)[:, 1]
        y_pred = (y_prob_up >= confidence_threshold).astype(int)

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        try:
            auc = float(roc_auc_score(y_test, y_prob_up)) if y_test.nunique() > 1 else 0.5
        except ValueError:
            auc = 0.5
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

        # Long-only strategy: hold when model predicts UP with sufficient confidence.
        positions = pd.Series((y_prob_up >= confidence_threshold).astype(float), index=test_df.index)
        strategy_cum = (1.0 + positions * test_returns).cumprod() - 1.0

        # Refit on all labeled historical data before predicting the next trading day.
        full_model = clone(proto)
        full_model.fit(labeled_df[feature_names], labeled_df["Target"])
        latest_prob_up = float(full_model.predict_proba(X_latest)[0, 1])
        latest_prob_down = 1.0 - latest_prob_up
        direction = "UP" if latest_prob_up >= 0.5 else "DOWN"
        confidence = max(latest_prob_up, latest_prob_down)

        importances = _extract_feature_importance(full_model, feature_names)

        results[name] = ModelResult(
            name=name,
            accuracy=acc,
            precision=prec,
            recall=rec,
            f1=f1,
            roc_auc=auc,
            cv_accuracy=cv_acc,
            confusion=cm,
            test_dates=test_df.index,
            y_true=y_test.to_numpy(),
            y_pred=y_pred,
            y_prob_up=y_prob_up,
            strategy_cumulative_return=strategy_cum,
            buy_hold_cumulative_return=buy_hold_cum,
            feature_importances=importances,
            next_day_signal=PredictionSignal(
                model_name=name,
                direction=direction,
                prob_up=latest_prob_up,
                prob_down=latest_prob_down,
                confidence=confidence,
            ),
        )

    best_model_name = max(
        results.keys(),
        key=lambda m: (results[m].accuracy, results[m].roc_auc, results[m].cv_accuracy),
    )

    consensus_prob_up = float(np.mean([r.next_day_signal.prob_up for r in results.values()]))
    consensus_direction = "UP" if consensus_prob_up >= 0.5 else "DOWN"

    latest_close = float(ohlcv["Close"].iloc[-1])
    prev_close = float(ohlcv["Close"].iloc[-2]) if len(ohlcv) >= 2 else latest_close
    latest_daily_change_pct = ((latest_close / prev_close) - 1.0) * 100.0 if prev_close > 0 else 0.0

    return EvaluationReport(
        results=results,
        best_model_name=best_model_name,
        consensus_direction=consensus_direction,
        consensus_prob_up=consensus_prob_up,
        train_size=len(train_df),
        test_size=len(test_df),
        latest_date=pd.Timestamp(ohlcv.index[-1]),
        latest_close=latest_close,
        prev_close=prev_close,
        latest_daily_change_pct=latest_daily_change_pct,
        baseline_up_rate=float(y_test.mean()),
    )


def classify_verdict(report: EvaluationReport) -> tuple[str, str, str]:
    """Translate multi-model consensus and test accuracy into a plain-English verdict."""
    best_res = report.results[report.best_model_name]
    directions = {res.next_day_signal.direction for res in report.results.values()}
    unanimous = len(directions) == 1
    beats_coin_flip = best_res.accuracy >= 0.52 and best_res.accuracy > report.baseline_up_rate

    if unanimous and beats_coin_flip:
        direction = next(iter(directions))
        pct = (
            report.consensus_prob_up * 100.0
            if direction == "UP"
            else (1.0 - report.consensus_prob_up) * 100.0
        )
        if direction == "UP":
            return (
                "success",
                f"Clear UP Signal ({pct:.1f}% avg confidence)",
                f"All 3 models agree on UP, and {report.best_model_name} achieved {best_res.accuracy * 100:.1f}% out-of-sample accuracy (above the {report.baseline_up_rate * 100:.1f}% baseline).",
            )
        return (
            "error",
            f"Clear DOWN Signal ({pct:.1f}% avg confidence)",
            f"All 3 models agree on DOWN, and {report.best_model_name} achieved {best_res.accuracy * 100:.1f}% out-of-sample accuracy (above the {report.baseline_up_rate * 100:.1f}% baseline).",
        )

    if not unanimous:
        return (
            "warning",
            "Mixed / Unclear Signal (Models Disagree)",
            f"The 3 models split between UP and DOWN (Consensus P(UP): {report.consensus_prob_up * 100:.1f}%, while {report.best_model_name} says {best_res.next_day_signal.direction}). "
            f"Best test accuracy is {best_res.accuracy * 100:.1f}% (baseline {report.baseline_up_rate * 100:.1f}%) — treat as neutral.",
        )

    direction = next(iter(directions))
    return (
        "warning",
        f"Weak {direction} Signal (Low Historical Accuracy)",
        f"All 3 models lean {direction}, but {report.best_model_name} only scored {best_res.accuracy * 100:.1f}% test accuracy vs. {report.baseline_up_rate * 100:.1f}% baseline. Treat with caution.",
    )


def scan_watchlist(
    tickers: list[str],
    period: str = "5y",
    test_ratio: float = 0.2,
    confidence_threshold: float = 0.5,
    data_loader: Callable[[str, str], tuple[pd.DataFrame, StockInfo]] | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Evaluate a list of tickers and return a ranked summary table plus any error notes."""
    cleaned_tickers: list[str] = []
    seen: set[str] = set()
    for raw in tickers:
        sym = raw.strip().upper()
        if sym and sym not in seen:
            seen.add(sym)
            cleaned_tickers.append(sym)

    loader = data_loader or fetch_stock_data
    rows: list[dict[str, object]] = []
    errors: list[str] = []
    total = len(cleaned_tickers)

    for idx, sym in enumerate(cleaned_tickers, start=1):
        if progress_callback is not None:
            progress_callback(idx, total, sym)
        try:
            ohlcv, info = loader(sym, period)
            report = evaluate_and_predict(
                ohlcv,
                test_ratio=test_ratio,
                confidence_threshold=confidence_threshold,
            )
            best_res = report.results[report.best_model_name]
            verdict_kind, verdict_title, _ = classify_verdict(report)
            short_verdict = verdict_title.split("(")[0].strip()

            rows.append(
                {
                    "Ticker": info.ticker,
                    "Name": info.name,
                    "Currency": info.currency,
                    "Latest Close": round(report.latest_close, 2),
                    "Daily %": report.latest_daily_change_pct / 100.0,
                    "Verdict": short_verdict,
                    "Consensus": report.consensus_direction,
                    "Avg P(UP)": report.consensus_prob_up,
                    "Best Model": report.best_model_name,
                    "Best Acc": best_res.accuracy,
                    "Base UP Rate": report.baseline_up_rate,
                    "Edge vs Base": best_res.accuracy - report.baseline_up_rate,
                    "_verdict_kind": verdict_kind,
                }
            )
        except Exception as exc:
            errors.append(f"{sym}: {exc}")

    if not rows:
        return pd.DataFrame(), errors

    df = pd.DataFrame(rows)
    df = df.sort_values(by=["Edge vs Base", "Best Acc"], ascending=[False, False]).reset_index(drop=True)
    return df, errors
