"""A/B compare: O/U 2.5 model with vs without opponent-quality (Elo) features.

Trains the same model (same hyperparams, same calibration kernel) twice:
once after stripping every elo_* / quality_adj_* / *_opp_elo column from
the feature set, once with all columns. Reports metrics side-by-side.

Run: python -m scripts.compare_elo_features
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, brier_score_loss, log_loss, roc_auc_score, f1_score
)

import config
from features.engineer import (
    build_feature_matrix, get_feature_columns,
    impute_with_weight_class_averages, split_by_date,
)
from models.calibration import (
    EnsembleCalibrator, compute_ece, cross_fit_oof_predictions,
)
from models.train_over_under import (
    CalibratedModel, _create_model, _default_params,
    compute_sample_weights, drop_dead_weight_features,
)


ELO_FEATURE_TOKENS = (
    "elo",  # matches f1_elo, f2_elo, elo_differential, avg_elo, diff_elo
    "_opp_elo",  # f1_avg_opp_elo, max_opp_elo_finished, etc.
    "quality_adj_",  # quality_adj_finish_rate, combined_quality_adj_*
    "num_finishes_vs_top_opponents",
)


def is_elo_col(col: str) -> bool:
    """Return True if a feature column is one of the new Elo-derived cols."""
    lc = col.lower()
    if "elo" in lc and (
        lc == "elo"
        or lc.endswith("_elo")
        or lc.startswith("elo_")
        or "_elo_" in lc
        or lc.endswith("_elo_finished")
        or lc.endswith("_elo_finished_by")
    ):
        return True
    for tok in ELO_FEATURE_TOKENS:
        if tok in lc:
            return True
    return False


def train_and_eval(
    train_df, val_df, test_df, feature_cols, target, label,
):
    """Mirrors train_over_under_model end-to-end but takes a pre-split frame
    and returns metrics. No model is persisted — pure evaluation."""
    X_train = train_df[feature_cols].values
    y_train = train_df[target].values
    X_val = val_df[feature_cols].values
    y_val = val_df[target].values
    X_test = test_df[feature_cols].values
    y_test = test_df[target].values

    w_train = compute_sample_weights(train_df["event_date"])

    model_type = "xgboost"
    params = _default_params(model_type)
    base = _create_model(model_type, params)
    base.fit(X_train, y_train, sample_weight=w_train)

    # OOF cross-fit for honest calibration set, mirroring production.
    n_splits = getattr(config, "OOF_CALIBRATION_SPLITS", 10)

    def _factory(mt=model_type, pp=params):
        return _create_model(mt, pp)

    oof_proba = cross_fit_oof_predictions(
        _factory, X_train, y_train,
        train_df["event_date"], sample_weights=w_train,
        n_splits=n_splits,
    )
    mask = ~np.isnan(oof_proba)
    raw_proba = oof_proba[mask]
    y_cal = y_train[mask]

    # Honest held-out OOF ECE: 80/20 split.
    rng = np.random.RandomState(42)
    perm = rng.permutation(len(raw_proba))
    split = int(0.8 * len(raw_proba))
    tr, ev = perm[:split], perm[split:]
    probe = EnsembleCalibrator().fit(raw_proba[tr], y_cal[tr])
    oof_ece = compute_ece(y_cal[ev], probe.predict(raw_proba[ev]))

    calibrator = EnsembleCalibrator().fit(raw_proba, y_cal)
    model = CalibratedModel(base, calibrator)

    out = {"label": label, "n_features": len(feature_cols), "oof_ece": float(oof_ece)}
    for split_name, X, y in [("val", X_val, y_val), ("test", X_test, y_test)]:
        proba = model.predict_proba(X)[:, 1]
        preds = (proba >= 0.5).astype(int)
        out[split_name] = {
            "n": int(len(y)),
            "log_loss": float(log_loss(y, proba)),
            "brier": float(brier_score_loss(y, proba)),
            "auc": float(roc_auc_score(y, proba)) if len(set(y)) > 1 else None,
            "accuracy": float(accuracy_score(y, preds)),
            "f1": float(f1_score(y, preds)),
            "ece": float(compute_ece(y, proba)),
        }
    return out


def main(target: str = "over_2_5_rounds"):
    print(f"Building feature matrix with new Elo columns (will rebuild cache)...")
    df = build_feature_matrix(rebuild=True)
    df = impute_with_weight_class_averages(df)
    df = df.dropna(subset=[target])
    df[target] = df[target].astype(int)

    train_df, val_df, test_df = split_by_date(df)
    all_cols = get_feature_columns(df)
    if getattr(config, "DROP_DEAD_WEIGHT_FEATURES", False):
        all_cols = drop_dead_weight_features(all_cols)

    elo_cols = [c for c in all_cols if is_elo_col(c)]
    base_cols = [c for c in all_cols if c not in elo_cols]

    print(f"\nTotal features: {len(all_cols)}")
    print(f"Elo-derived features: {len(elo_cols)}")
    for c in sorted(elo_cols):
        print(f"  + {c}")

    print("\n[1/2] Training BASELINE (Elo features stripped)...")
    baseline = train_and_eval(
        train_df, val_df, test_df, base_cols, target, label="baseline",
    )

    print("\n[2/2] Training WITH ELO FEATURES...")
    with_elo = train_and_eval(
        train_df, val_df, test_df, all_cols, target, label="with_elo",
    )

    # Pretty side-by-side
    print("\n" + "=" * 78)
    print(f"A/B comparison — target={target}")
    print("=" * 78)
    rows = []
    for split in ("val", "test"):
        for metric in ("log_loss", "brier", "auc", "accuracy", "f1", "ece"):
            b = baseline[split][metric]
            e = with_elo[split][metric]
            if b is None or e is None:
                rows.append((split, metric, b, e, ""))
                continue
            delta = e - b
            # For loss-style metrics, lower is better (so negative delta = win).
            better = (
                "lower→better" if metric in ("log_loss", "brier", "ece")
                else "higher→better"
            )
            rows.append((split, metric, b, e, f"Δ={delta:+.4f} ({better})"))
    rows.append(("oof", "ece", baseline["oof_ece"], with_elo["oof_ece"],
                 f"Δ={with_elo['oof_ece'] - baseline['oof_ece']:+.4f}"))

    print(f"{'split':6s} {'metric':10s} {'baseline':>12s} {'+elo':>12s}  delta")
    for r in rows:
        split, metric, b, e, note = r
        bs = f"{b:>12.4f}" if isinstance(b, float) else f"{str(b):>12s}"
        es = f"{e:>12.4f}" if isinstance(e, float) else f"{str(e):>12s}"
        print(f"{split:6s} {metric:10s} {bs} {es}  {note}")

    out_path = Path("data/elo_ab_comparison.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(
        {"baseline": baseline, "with_elo": with_elo, "elo_cols": sorted(elo_cols)},
        indent=2,
    ))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "over_2_5_rounds"
    main(target)
