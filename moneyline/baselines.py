"""Floor baselines for the moneyline model.

Two reference predictors that anything substantive must beat on
walk-forward Brier *and* CLV:

* ``MarketOnlyBaseline``: predict P(favorite wins) = no-vig closing
  implied probability. This is what the market thinks. Anything that
  ships must demonstrably do better than this.

* ``LogisticMarketBaseline``: a tiny logistic regression on the few
  market-derived features we *do* have (closing no-vig, log odds ratio).
  Intentionally minimal — exists to absorb any cheap nonlinearity in
  the closing-price-to-truth mapping that the raw market price misses.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


@dataclass
class MarketOnlyBaseline:
    """Predict the favorite-side no-vig implied probability, verbatim.

    This is the no-information null. If a feature can't beat this on
    walk-forward Brier *and* the model's predictions don't sit
    consistently closer to truth than the closing line (CLV > 0), the
    feature isn't earning its place.
    """

    name: str = "market_only"

    def fit(self, df: pd.DataFrame) -> "MarketOnlyBaseline":  # noqa: ARG002
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return df["p_fav_no_vig"].to_numpy(dtype=float)


class LogisticMarketBaseline:
    """Logistic regression on closing no-vig + log odds ratio.

    Two features only:
        * ``p_fav_no_vig``
        * ``log_odds_ratio`` = log(p_fav / (1 - p_fav))

    Fit once on the training window; the closing line is already very
    informative, so we expect this to be ~indistinguishable from the
    market baseline on Brier — its purpose is to flag any miscalibration
    in the closing line (e.g. the favorite-longshot bias) that the
    market price misses.
    """

    def __init__(self) -> None:
        self.lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)

    @staticmethod
    def _features(df: pd.DataFrame) -> np.ndarray:
        p = np.clip(df["p_fav_no_vig"].to_numpy(dtype=float), 1e-6, 1 - 1e-6)
        lor = np.log(p / (1 - p))
        return np.column_stack([p, lor])

    def fit(self, df: pd.DataFrame) -> "LogisticMarketBaseline":
        self.lr.fit(self._features(df), df["favorite_won"].astype(int).to_numpy())
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.lr.predict_proba(self._features(df))[:, 1]


def evaluate_walk_forward_baseline(
    df: pd.DataFrame,
    baseline,
    *,
    start: str = "2022-01-01",
    end: str | None = None,
) -> dict[str, Any]:
    """Walk-forward evaluation of a baseline using the same windows as
    ``moneyline.walk_forward.run_walk_forward``.

    Computes per-window Brier / log-loss / ECE and size-weighted aggregates.
    """
    from sklearn.metrics import brier_score_loss, log_loss

    from models.calibration import compute_ece
    from moneyline.walk_forward import quarterly_windows

    df = df.copy()
    df["event_date"] = df["event_date"].astype(str)

    pairs_brier: list[tuple[int, float]] = []
    pairs_ll: list[tuple[int, float]] = []
    pairs_ece: list[tuple[int, float]] = []
    n_total = 0

    per_window: list[dict[str, Any]] = []
    for label, w_start, w_end in quarterly_windows(start, end):
        train_df = df[df["event_date"] < w_start]
        val_df = df[(df["event_date"] >= w_start) & (df["event_date"] < w_end)]
        if len(train_df) < 200 or len(val_df) < 5:
            continue

        baseline.fit(train_df)
        p = np.clip(baseline.predict_proba(val_df), 1e-6, 1 - 1e-6)
        y = val_df["favorite_won"].astype(int).to_numpy()

        b = float(brier_score_loss(y, p))
        ll = float(log_loss(y, p))
        ece = float(compute_ece(y, p))
        per_window.append({
            "label": label, "n": int(len(val_df)),
            "brier": b, "log_loss": ll, "ece": ece,
            "base_rate": float(y.mean()),
        })
        pairs_brier.append((len(val_df), b))
        pairs_ll.append((len(val_df), ll))
        pairs_ece.append((len(val_df), ece))
        n_total += len(val_df)

    def wavg(pairs: list[tuple[int, float]]) -> float | None:
        ws = sum(n for n, _ in pairs)
        return sum(n * v for n, v in pairs) / ws if ws else None

    return {
        "name": getattr(baseline, "name", baseline.__class__.__name__),
        "n_windows": len(per_window),
        "n_val_total": n_total,
        "brier": wavg(pairs_brier),
        "log_loss": wavg(pairs_ll),
        "ece": wavg(pairs_ece),
        "windows": per_window,
    }
