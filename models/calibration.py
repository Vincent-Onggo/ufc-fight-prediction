"""Calibration methods for probability models.

Provides multiple calibration strategies and auto-selection based on ECE.
For betting, calibration must be near-perfect (ECE < 0.02).
"""

from typing import Optional

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit


class IsotonicCalibrator:
    """Isotonic regression calibrator (non-parametric).

    Best with large calibration sets (500+ samples).
    Can overfit with small samples.
    """

    def __init__(self):
        self.ir = IsotonicRegression(out_of_bounds="clip")

    def fit(self, raw_proba: np.ndarray, y_true: np.ndarray) -> "IsotonicCalibrator":
        self.ir.fit(raw_proba, y_true)
        return self

    def predict(self, raw_proba: np.ndarray) -> np.ndarray:
        return self.ir.predict(raw_proba)


class PlattCalibrator:
    """Platt scaling (logistic regression on logits).

    Only 2 parameters — less prone to overfitting than isotonic.
    Good default for small calibration sets.
    """

    def __init__(self):
        self.lr = LogisticRegression(C=1e10, solver="lbfgs", max_iter=1000)

    def fit(self, raw_proba: np.ndarray, y_true: np.ndarray) -> "PlattCalibrator":
        # Clip to avoid logit of 0/1
        clipped = np.clip(raw_proba, 1e-7, 1 - 1e-7)
        logits = logit(clipped).reshape(-1, 1)
        self.lr.fit(logits, y_true)
        return self

    def predict(self, raw_proba: np.ndarray) -> np.ndarray:
        clipped = np.clip(raw_proba, 1e-7, 1 - 1e-7)
        logits = logit(clipped).reshape(-1, 1)
        return self.lr.predict_proba(logits)[:, 1]


class BetaCalibrator:
    """Beta calibration: cal_p = sigmoid(a*log(p) + b*log(1-p) + c).

    Three-parameter parametric calibrator. Typically outperforms Platt on
    non-symmetric miscalibration, while being more robust than isotonic on
    small calibration sets.
    """

    def __init__(self):
        self.lr = LogisticRegression(C=1e10, solver="lbfgs", max_iter=1000)

    def fit(self, raw_proba: np.ndarray, y_true: np.ndarray) -> "BetaCalibrator":
        p = np.clip(raw_proba, 1e-7, 1 - 1e-7)
        X = np.column_stack([np.log(p), np.log(1 - p)])
        self.lr.fit(X, y_true)
        return self

    def predict(self, raw_proba: np.ndarray) -> np.ndarray:
        p = np.clip(raw_proba, 1e-7, 1 - 1e-7)
        X = np.column_stack([np.log(p), np.log(1 - p)])
        return self.lr.predict_proba(X)[:, 1]


class EnsembleCalibrator:
    """Mean of Platt + Isotonic + Beta predictions.

    Picked over auto-select in Step 2 of the 2026-04 calibration audit:
    averaging three complementary calibrators reduces aggregate ECE by
    ~0.2 pp over best-per-fold selection because individual calibrators
    have complementary blind spots.
    """

    def __init__(self):
        self.components = [PlattCalibrator(), IsotonicCalibrator(), BetaCalibrator()]

    def fit(self, raw_proba: np.ndarray, y_true: np.ndarray) -> "EnsembleCalibrator":
        for c in self.components:
            c.fit(raw_proba, y_true)
        return self

    def predict(self, raw_proba: np.ndarray) -> np.ndarray:
        return np.column_stack(
            [c.predict(raw_proba) for c in self.components]
        ).mean(axis=1)


class TemperatureScaler:
    """Temperature scaling — learns a single scalar T.

    Simplest calibration method (1 parameter). Preserves ranking.
    calibrated_p = sigmoid(logit(raw_p) / T)
    T > 1: softens probabilities (less confident)
    T < 1: sharpens probabilities (more confident)
    """

    def __init__(self):
        self.temperature = 1.0

    def fit(self, raw_proba: np.ndarray, y_true: np.ndarray) -> "TemperatureScaler":
        clipped = np.clip(raw_proba, 1e-7, 1 - 1e-7)
        logits = logit(clipped)

        def nll(t):
            scaled = expit(logits / t)
            scaled = np.clip(scaled, 1e-7, 1 - 1e-7)
            return -np.mean(
                y_true * np.log(scaled) + (1 - y_true) * np.log(1 - scaled)
            )

        result = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
        self.temperature = result.x
        return self

    def predict(self, raw_proba: np.ndarray) -> np.ndarray:
        clipped = np.clip(raw_proba, 1e-7, 1 - 1e-7)
        logits = logit(clipped)
        return expit(logits / self.temperature)


def compute_ece(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 10,
    strategy: str = "quantile",
) -> float:
    """Compute Expected Calibration Error.

    Args:
        strategy: "uniform" for equal-width bins, "quantile" for equal-count bins.
                  Quantile is more conservative and recommended for betting.
    """
    if strategy == "quantile":
        # Equal-count bins
        quantiles = np.linspace(0, 1, n_bins + 1)
        bin_edges = np.quantile(y_proba, quantiles)
        bin_edges[0] = 0.0
        bin_edges[-1] = 1.0 + 1e-8
    else:
        bin_edges = np.linspace(0, 1 + 1e-8, n_bins + 1)

    ece = 0.0
    total = len(y_proba)

    for i in range(len(bin_edges) - 1):
        mask = (y_proba >= bin_edges[i]) & (y_proba < bin_edges[i + 1])
        count = mask.sum()
        if count == 0:
            continue
        bin_true = y_true[mask].mean()
        bin_pred = y_proba[mask].mean()
        ece += (count / total) * abs(bin_true - bin_pred)

    return ece


def select_best_calibrator(
    raw_proba: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 10,
    strategy: str = "quantile",
) -> tuple:
    """Fit all calibrators and return the one with lowest ECE.

    Uses 80/20 split of the calibration data to avoid overfitting the selection.

    Returns:
        (best_calibrator, best_name, best_ece)
    """
    n = len(raw_proba)
    split = int(0.8 * n)

    # Shuffle with fixed seed for reproducibility
    rng = np.random.RandomState(42)
    indices = rng.permutation(n)
    train_idx, eval_idx = indices[:split], indices[split:]

    candidates = {
        "isotonic": IsotonicCalibrator(),
        "platt": PlattCalibrator(),
        "temperature": TemperatureScaler(),
        "beta": BetaCalibrator(),
    }

    best_name = "none"
    best_ece = compute_ece(y_true[eval_idx], raw_proba[eval_idx], n_bins, strategy)
    best_calibrator = None

    for name, calibrator in candidates.items():
        calibrator.fit(raw_proba[train_idx], y_true[train_idx])
        cal_proba = calibrator.predict(raw_proba[eval_idx])
        ece = compute_ece(y_true[eval_idx], cal_proba, n_bins, strategy)

        if ece < best_ece:
            best_ece = ece
            best_name = name
            best_calibrator = calibrator

    # Refit the best calibrator on all data
    if best_calibrator is not None:
        best_calibrator.fit(raw_proba, y_true)

    return best_calibrator, best_name, best_ece


def cross_fit_oof_predictions(
    model_factory,
    X: np.ndarray,
    y: np.ndarray,
    event_dates,
    sample_weights: Optional[np.ndarray] = None,
    n_splits: int = 5,
) -> np.ndarray:
    """Generate time-based out-of-fold predictions on the training set.

    Splits rows into ``n_splits`` chunks in chronological order. For each chunk
    after the first, trains ``model_factory()`` on all earlier chunks and
    predicts the current chunk. Rows in the first chunk have no OOF prediction
    and are returned as NaN.

    Args:
        model_factory: Zero-arg callable returning a fresh estimator with
            ``fit(X, y, sample_weight=...)`` and ``predict_proba(X)``.
        X: Feature matrix.
        y: Target vector.
        event_dates: Datetime-like Series aligned with X.
        sample_weights: Optional recency weights aligned with X.
        n_splits: Number of chronological chunks.

    Returns:
        Array of OOF predictions aligned with X (NaN for the first chunk).
    """
    import pandas as pd

    order = np.argsort(pd.to_datetime(event_dates).values)
    X_s, y_s = X[order], y[order]
    w_s = sample_weights[order] if sample_weights is not None else None
    splits = np.array_split(np.arange(len(order)), n_splits)

    oof_sorted = np.full(len(order), np.nan)
    for i in range(1, n_splits):
        tr_idx = np.concatenate(splits[:i])
        va_idx = splits[i]
        m = model_factory()
        if w_s is not None:
            m.fit(X_s[tr_idx], y_s[tr_idx], sample_weight=w_s[tr_idx])
        else:
            m.fit(X_s[tr_idx], y_s[tr_idx])
        oof_sorted[va_idx] = m.predict_proba(X_s[va_idx])[:, 1]

    # Undo the sort so output aligns with input order
    oof = np.full(len(order), np.nan)
    oof[order] = oof_sorted
    return oof
