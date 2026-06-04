"""Train the moneyline classifier — entry point.

Builds the unified moneyline feature matrix, trains a LightGBM binary
classifier on every fight up to ``train_cutoff``, calibrates via OOF
isotonic on the chronological cross-fit, and saves the bundle (model +
calibrator + feature_cols + fitted decline curves + mismatch matrix +
GMM scaler/components needed for inference).

Walk-forward evaluation is run separately via
``python -m moneyline.walk_forward`` (called from this script's
``--wf`` flag for the side-by-side three-way comparison).

Usage:
    python -m train_moneyline                        # train + report
    python -m train_moneyline --preset fundamentals  # default
    python -m train_moneyline --preset market        # baseline only
    python -m train_moneyline --wf                   # also run WF compare
"""

from __future__ import annotations

import argparse
import os
import pickle
from dataclasses import asdict
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

import config
from models.calibration import (
    IsotonicCalibrator,
    compute_ece,
    cross_fit_oof_predictions,
    select_best_calibrator,
)
from models.train_over_under import compute_sample_weights
from moneyline.features.builder import build_moneyline_feature_matrix
from moneyline.walk_forward import run_walk_forward, aggregate


SAVED_PATH = os.path.join(config.MODELS_DIR, "moneyline.pkl")


def _default_lgbm() -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=30,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_alpha=0.1,
        reg_lambda=1.0,
        objective="binary",
        metric="binary_logloss",
        random_state=42,
        verbose=-1,
    )


def train_final_model(
    bundle,
    preset: str = "fundamentals",
    train_cutoff: str = "2026-01-01",
) -> dict[str, Any]:
    """Train a final LightGBM + isotonic calibrator on data up to ``train_cutoff``."""
    df = bundle.df.copy()
    df["event_date"] = df["event_date"].astype(str)
    df = df.dropna(subset=["favorite_won"]).copy()
    df["favorite_won"] = df["favorite_won"].astype(int)

    feature_cols = bundle.cols[preset]
    train_mask = df["event_date"] < train_cutoff
    test_mask = ~train_mask

    X_tr = df.loc[train_mask, feature_cols].to_numpy(dtype=float)
    y_tr = df.loc[train_mask, "favorite_won"].to_numpy(dtype=int)
    X_te = df.loc[test_mask, feature_cols].to_numpy(dtype=float)
    y_te = df.loc[test_mask, "favorite_won"].to_numpy(dtype=int)

    print(f"[train] preset={preset}  features={len(feature_cols)}")
    print(f"[train] train n={train_mask.sum()}  holdout n={test_mask.sum()}")

    # OOF cross-fit for the calibrator. Reuses the same recency-weight
    # policy as the WF harness (controlled by
    # config.MONEYLINE_USE_RECENCY_WEIGHTS) so the saved bundle's
    # calibrator matches what walk-forward saw.
    train_dates = df.loc[train_mask, "event_date"]
    sample_weights = (
        compute_sample_weights(train_dates)
        if getattr(config, "MONEYLINE_USE_RECENCY_WEIGHTS", False)
        else None
    )
    oof = cross_fit_oof_predictions(
        _default_lgbm, X_tr, y_tr, train_dates,
        sample_weights=sample_weights, n_splits=5,
    )
    mask = ~np.isnan(oof)
    if mask.sum() >= 50 and len(np.unique(y_tr[mask])) > 1:
        calibrator, name, oof_ece = select_best_calibrator(oof[mask], y_tr[mask])
        if calibrator is None:
            # Force isotonic per spec — "Calibration is non-negotiable for a
            # betting model". A dropout from select_best_calibrator means
            # nothing improved over raw, but for the moneyline we still
            # want a calibrator on the path to absorb training-set bias.
            calibrator = IsotonicCalibrator().fit(oof[mask], y_tr[mask])
            name = "isotonic_forced"
            oof_ece = compute_ece(y_tr[mask], calibrator.predict(oof[mask]))
    else:
        calibrator = None
        name = "none"
        oof_ece = None

    base = _default_lgbm()
    if sample_weights is not None:
        base.fit(X_tr, y_tr, sample_weight=sample_weights)
    else:
        base.fit(X_tr, y_tr)

    def _predict(X):
        raw = base.predict_proba(X)[:, 1]
        return calibrator.predict(raw) if calibrator is not None else raw

    p_tr = np.clip(_predict(X_tr), 1e-6, 1 - 1e-6)
    metrics_tr = {
        "n": int(train_mask.sum()),
        "brier": float(brier_score_loss(y_tr, p_tr)),
        "log_loss": float(log_loss(y_tr, p_tr)),
        "auc": float(roc_auc_score(y_tr, p_tr)) if len(set(y_tr)) > 1 else None,
        "ece": float(compute_ece(y_tr, p_tr)),
    }
    print(f"[train] in-sample (post-cal): {metrics_tr}")

    metrics_te = None
    if len(y_te) > 0:
        p_te = np.clip(_predict(X_te), 1e-6, 1 - 1e-6)
        metrics_te = {
            "n": int(test_mask.sum()),
            "brier": float(brier_score_loss(y_te, p_te)),
            "log_loss": float(log_loss(y_te, p_te)),
            "auc": float(roc_auc_score(y_te, p_te)) if len(set(y_te)) > 1 else None,
            "ece": float(compute_ece(y_te, p_te)),
        }
        print(f"[train] holdout:             {metrics_te}")

    print(f"[train] calibrator={name}  oof_ece={oof_ece}")

    return {
        "model": base,
        "calibrator": calibrator,
        "calibrator_name": name,
        "oof_ece": oof_ece,
        "feature_cols": feature_cols,
        "preset": preset,
        "metrics_train": metrics_tr,
        "metrics_holdout": metrics_te,
        "train_cutoff": train_cutoff,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }


def save_bundle(saved: dict[str, Any], extras: dict[str, Any]) -> str:
    payload = {**saved, **extras}
    os.makedirs(os.path.dirname(SAVED_PATH), exist_ok=True)
    with open(SAVED_PATH, "wb") as f:
        pickle.dump(payload, f)
    return SAVED_PATH


def run_walk_forward_compare(bundle) -> dict[str, dict]:
    """Three-way WF compare: market / fundamentals / full."""
    out: dict[str, dict] = {}
    for preset_name, cols in bundle.cols.items():
        results = run_walk_forward(bundle.df, cols, start="2022-01-01")
        out[preset_name] = aggregate(results)
        print(f"[wf] {preset_name:13s}: {out[preset_name]}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--preset", default="fundamentals",
        choices=("market", "fundamentals", "full"),
    )
    ap.add_argument("--train-cutoff", default="2026-01-01")
    ap.add_argument(
        "--wf", action="store_true",
        help="Also run the three-way walk-forward comparison.",
    )
    args = ap.parse_args()

    bundle = build_moneyline_feature_matrix()
    print(f"[build] feature frame n={len(bundle.df)}, "
          f"presets={list(bundle.cols.keys())}")

    saved = train_final_model(
        bundle, preset=args.preset, train_cutoff=args.train_cutoff,
    )
    path = save_bundle(saved, extras={
        "decline_curves": {g: asdict(c) for g, c in bundle.decline_curves.items()},
        # mismatch_matrix is a small dataclass with a ndarray; let pickle
        # handle it directly. (saved already has feature_cols.)
        "mismatch_matrix": bundle.mismatch_matrix,
    })
    print(f"[save] wrote bundle → {path}")

    if args.wf:
        print("\n[wf] three-way comparison")
        run_walk_forward_compare(bundle)


if __name__ == "__main__":
    main()
