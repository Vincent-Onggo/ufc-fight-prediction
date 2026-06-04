"""Bagged LightGBM ensemble for the moneyline model.

Trains N LightGBMs with different seeds and averages their probabilities.
Side benefit: per-row standard deviation across the ensemble gives a
confidence signal. Selective prediction can use this — skip bets where
ensemble disagreement is high (prediction unstable).

The class follows the sklearn ``predict_proba`` shape so it slots into
the existing ``_fit_calibrated`` pipeline without changes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from lightgbm import LGBMClassifier


@dataclass
class _BaseLGBMSpec:
    """Hyperparameters for the per-seed base learner. Held separately so
    bagging can vary the seed without re-typing the whole config."""
    n_estimators: int = 400
    max_depth: int = 4
    learning_rate: float = 0.03
    num_leaves: int = 15
    min_child_samples: int = 30
    subsample: float = 0.8
    colsample_bytree: float = 0.7
    reg_alpha: float = 0.1
    reg_lambda: float = 1.0

    def make(self, seed: int) -> LGBMClassifier:
        return LGBMClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            min_child_samples=self.min_child_samples,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            objective="binary",
            metric="binary_logloss",
            random_state=int(seed),
            verbose=-1,
        )


class BaggedLightGBM:
    """N-model LightGBM bag with averaged predict_proba.

    Drop-in replacement for a single ``LGBMClassifier`` — same fit /
    predict_proba interface so the WF harness, calibrator, and OOF
    cross-fit don't need any changes. The per-seed estimators are
    fit on full data with different random seeds (bagging via the
    LightGBM internal subsample of 0.8, not on a separate bootstrap).

    The instance retains the per-model probabilities after the last
    `predict_proba` call as `.last_member_proba_` (shape (M, N, 2))
    so callers can compute disagreement metrics for selective
    prediction without retraining.
    """

    def __init__(self, n_models: int = 30, seed_base: int = 1000,
                 spec: _BaseLGBMSpec | None = None):
        self.n_models = int(n_models)
        self.seed_base = int(seed_base)
        self.spec = spec or _BaseLGBMSpec()
        self.models_: list[LGBMClassifier] = []
        self.classes_: np.ndarray | None = None

    def fit(self, X, y, sample_weight=None) -> "BaggedLightGBM":
        self.models_ = []
        for i in range(self.n_models):
            m = self.spec.make(self.seed_base + i)
            if sample_weight is not None:
                m.fit(X, y, sample_weight=sample_weight)
            else:
                m.fit(X, y)
            self.models_.append(m)
        # Use first model's classes_ as canonical (binary, [0, 1]).
        self.classes_ = self.models_[0].classes_
        return self

    def predict_proba(self, X) -> np.ndarray:
        if not self.models_:
            raise RuntimeError("BaggedLightGBM not fit yet")
        all_proba = np.stack(
            [m.predict_proba(X) for m in self.models_], axis=0
        )  # shape (n_models, n_rows, 2)
        self.last_member_proba_ = all_proba
        return all_proba.mean(axis=0)

    def predict_proba_with_variance(self, X) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean_proba, std_per_row_class1).

        std is computed over the bag dimension on the positive-class
        column only — that's the column the betting loop actually
        consumes, so it's the confidence signal we need.
        """
        all_proba = np.stack(
            [m.predict_proba(X) for m in self.models_], axis=0
        )
        self.last_member_proba_ = all_proba
        mean = all_proba.mean(axis=0)
        std_pos = all_proba[:, :, 1].std(axis=0)
        return mean, std_pos


def make_bagged_factory(n_models: int = 30, seed_base: int = 1000):
    """Return a zero-arg factory matching ``ModelFactory`` shape used
    by ``moneyline.walk_forward._fit_calibrated``."""

    def factory():
        return BaggedLightGBM(n_models=n_models, seed_base=seed_base)

    return factory
