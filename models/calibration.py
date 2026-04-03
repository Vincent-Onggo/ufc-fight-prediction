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
