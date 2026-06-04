"""Model D — Over/Under classifier.

Predicts whether a fight will go over or under a round threshold.
Unified model for both 3-round and 5-round fights using scheduled_rounds as a feature.
"""

import os
import pickle
from datetime import datetime
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score,
    accuracy_score,
    f1_score,
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from rich.console import Console

import config
from features.engineer import (
    build_feature_matrix,
    get_feature_columns,
    impute_with_weight_class_averages,
    split_by_date,
)

from sklearn.isotonic import IsotonicRegression

console = Console()


def drop_dead_weight_features(feature_cols: list[str]) -> list[str]:
    """Drop venue / commission / referee features.

    Step 3 of the 2026-04 calibration audit found these 9 features carry
    <1 % of |SHAP| attribution and their presence inflates per-window
    ECE by ~0.01 without contributing signal. Controlled by
    ``config.DROP_DEAD_WEIGHT_FEATURES``.
    """
    def _is_dead(c: str) -> bool:
        lc = c.lower()
        return (
            lc.startswith("venue_")
            or lc.startswith("commission_")
            or lc == "is_international_card"
            or lc.startswith("referee_")
        )
    return [c for c in feature_cols if not _is_dead(c)]


def compute_sample_weights(event_dates: pd.Series, reference_date: str | None = None) -> np.ndarray:
    """Compute exponential decay sample weights based on fight date.

    More recent fights get higher weight. Uses half-life from config so that
    a fight from SAMPLE_WEIGHT_HALF_LIFE_YEARS ago gets weight 0.5.

    Args:
        event_dates: Series of date strings (YYYY-MM-DD).
        reference_date: Date to measure recency from. Defaults to the max date in the series.

    Returns:
        Array of weights in [0, 1], with the most recent fight(s) at 1.0.
    """
    half_life_years = getattr(config, "SAMPLE_WEIGHT_HALF_LIFE_YEARS", 5.0)
    dates = pd.to_datetime(event_dates)
    ref = pd.to_datetime(reference_date) if reference_date else dates.max()
    years_ago = (ref - dates).dt.total_seconds() / (365.25 * 86400)
    decay_rate = np.log(2) / half_life_years
    weights = np.exp(-decay_rate * years_ago)
    return weights


class CalibratedModel:
    """Wrapper that applies calibration to a base classifier.

    Supports any calibrator with fit()/predict() interface
    (IsotonicCalibrator, PlattCalibrator, TemperatureScaler, or legacy IsotonicRegression).
    """

    def __init__(self, base_model, calibrator):
        self.base_model = base_model
        self.calibrator = calibrator
        # Legacy attribute name for backward compatibility with pickled models
        self.iso_reg = calibrator

    def predict_proba(self, X):
        raw = self.base_model.predict_proba(X)[:, 1]
        cal = self.calibrator.predict(raw)
        return np.column_stack([1 - cal, cal])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def train_over_under_model(
    target: str = "over_2_5_rounds",
    model_type: str = "xgboost",
    calibrate: bool = True,
    params: Optional[dict[str, Any]] = None,
    market_blind: bool = False,
) -> dict[str, Any]:
    """Train and evaluate the over/under classifier.

    Args:
        target: Target column. "over_2_5_rounds" or "over_1_5_rounds".
        model_type: "xgboost", "lightgbm", or "logistic".
        calibrate: Whether to apply isotonic calibration on validation set.
        params: Optional hyperparameters. If None, uses defaults.

    Returns:
        Dict with model, metrics, feature importances, and predictions.
    """
    # Build features
    console.print(f"\n[bold]Training Over/Under model — target: {target}[/]")
    df = build_feature_matrix()
    df = impute_with_weight_class_averages(df)

    # Filter rows with valid target
    df = df.dropna(subset=[target])
    df[target] = df[target].astype(int)

    # Split
    train_df, val_df, test_df = split_by_date(df)

    feature_cols = get_feature_columns(df)
    if getattr(config, "DROP_DEAD_WEIGHT_FEATURES", False):
        before = len(feature_cols)
        feature_cols = drop_dead_weight_features(feature_cols)
        console.print(
            f"  [prune] dropped {before - len(feature_cols)} dead-weight "
            f"(venue/commission/referee) features; {len(feature_cols)} retained"
        )
    if market_blind:
        from features.market_features import get_market_feature_columns
        blind_drop = set(get_market_feature_columns())
        feature_cols = [c for c in feature_cols if c not in blind_drop]
        console.print(
            f"  [market-blind] dropped {len(blind_drop)} market cols; "
            f"{len(feature_cols)} features remain"
        )

    # Market features are kept as NaN for tree models (handled natively).
    # Logistic regression can't accept NaN, so for that model only we
    # fill market probabilities with 0.5 (neutral) and flags with 0.
    if model_type == "logistic":
        from features.market_features import get_market_feature_columns
        from features.cardio_pace import get_cardio_diff_and_f1_f2_columns
        from features.venue_commission import get_venue_commission_feature_columns

        fill_map = {c: 0.5 for c in get_market_feature_columns()}
        fill_map["market_has_any_odds"] = 0
        fill_map["market_line_count"] = 0
        # Logistic can't consume NaN. Cardio NaN means "no late-round data";
        # neutral fill (median of healthy values) is acceptable for LR as
        # a base learner. Trees keep NaN and route natively.
        for c in get_cardio_diff_and_f1_f2_columns():
            fill_map[c] = 0.0
        for c in get_venue_commission_feature_columns():
            fill_map[c] = 0.0
        for name_df in (train_df, val_df, test_df):
            for col, val in fill_map.items():
                if col in name_df.columns:
                    name_df[col] = name_df[col].fillna(val)

    X_train = train_df[feature_cols].values
    y_train = train_df[target].values
    X_val = val_df[feature_cols].values
    y_val = val_df[target].values
    X_test = test_df[feature_cols].values
    y_test = test_df[target].values

    # Compute recency sample weights for training
    w_train = compute_sample_weights(train_df["event_date"])
    console.print(
        f"  Sample weights: min={w_train.min():.3f}, median={np.median(w_train):.3f}, "
        f"max={w_train.max():.3f} (half-life={config.SAMPLE_WEIGHT_HALF_LIFE_YEARS}y)"
    )

    # Default params
    if params is None:
        params = _default_params(model_type)

    # Train
    console.print(f"Training {model_type} model...")
    base_model = _create_model(model_type, params)
    base_model.fit(X_train, y_train, sample_weight=w_train)

    # Calibrate
    if calibrate and model_type != "logistic":
        from models.calibration import (
            IsotonicCalibrator, PlattCalibrator, TemperatureScaler, BetaCalibrator,
            EnsembleCalibrator, select_best_calibrator, compute_ece,
            cross_fit_oof_predictions,
        )

        use_oof = getattr(config, "USE_OOF_CALIBRATION", False)
        if use_oof:
            n_splits = getattr(config, "OOF_CALIBRATION_SPLITS", 5)
            console.print(
                f"  Generating OOF calibration set via {n_splits}-fold time-based cross-fit..."
            )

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
            console.print(
                f"  OOF calibration set: {len(y_cal)} samples "
                f"(vs {len(y_val)} val-only samples)"
            )
        else:
            raw_proba = base_model.predict_proba(X_val)[:, 1]
            y_cal = y_val

        cal_method = getattr(config, "CALIBRATION_METHOD", "auto")

        if cal_method == "auto":
            calibrator, cal_name, cal_ece = select_best_calibrator(raw_proba, y_cal)
            if calibrator is None:
                console.print("  No calibrator improved ECE; using raw probabilities.")
                model = base_model
            else:
                console.print(f"  Auto-selected: [bold]{cal_name}[/] (ECE={cal_ece:.4f})")
                model = CalibratedModel(base_model, calibrator)
        elif cal_method == "isotonic":
            calibrator = IsotonicCalibrator().fit(raw_proba, y_cal)
            model = CalibratedModel(base_model, calibrator)
        elif cal_method == "platt":
            calibrator = PlattCalibrator().fit(raw_proba, y_cal)
            model = CalibratedModel(base_model, calibrator)
        elif cal_method == "temperature":
            calibrator = TemperatureScaler().fit(raw_proba, y_cal)
            model = CalibratedModel(base_model, calibrator)
        elif cal_method == "beta":
            calibrator = BetaCalibrator().fit(raw_proba, y_cal)
            model = CalibratedModel(base_model, calibrator)
        elif cal_method == "ensemble":
            # Honest held-out OOF ECE: 80/20 split so the reported ECE
            # isn't the in-sample fit (isotonic drives self-ECE to ~0).
            _rng = np.random.RandomState(42)
            _perm = _rng.permutation(len(raw_proba))
            _split = int(0.8 * len(raw_proba))
            _tr, _ev = _perm[:_split], _perm[_split:]
            _probe = EnsembleCalibrator().fit(raw_proba[_tr], y_cal[_tr])
            cal_ece = compute_ece(y_cal[_ev], _probe.predict(raw_proba[_ev]))
            # Refit on all OOF for the production calibrator.
            calibrator = EnsembleCalibrator().fit(raw_proba, y_cal)
            model = CalibratedModel(base_model, calibrator)
            console.print(
                f"  Using ensemble calibrator "
                f"(held-out OOF ECE={cal_ece:.4f}, n_eval={len(_ev)})"
            )
        else:
            calibrator = IsotonicCalibrator().fit(raw_proba, y_cal)
            model = CalibratedModel(base_model, calibrator)

        # ECE hard gate — refuse to persist a miscalibrated model since
        # Kelly sizing on bad probabilities is a ruin risk. The OOF ECE
        # (computed on ~6k cross-fit train preds) is the reliable signal;
        # the val-set ECE has too few samples to be stable. We report
        # both and gate on the OOF figure. Override with ALLOW_BAD_ECE=1
        # only for exploratory runs that won't be used for live betting.
        ece_threshold = getattr(config, "ECE_THRESHOLD", 0.05)
        cal_proba = model.predict_proba(X_val)[:, 1]
        val_ece = compute_ece(y_val, cal_proba)
        # cal_ece is returned by select_best_calibrator whether or not a
        # calibrator was selected (it's the raw-OOF ECE when none helped).
        # Trust it as the OOF gating signal either way.
        oof_ece = cal_ece if cal_method in ("auto", "ensemble") else None
        final_ece = oof_ece if oof_ece is not None else val_ece
        console.print(
            f"  ECE report: OOF={oof_ece if oof_ece is None else f'{oof_ece:.4f}'} "
            f"val={val_ece:.4f} (gate checks OOF when available)"
        )
        if final_ece > ece_threshold:
            msg = (
                f"Calibrated ECE ({final_ece:.4f}) > threshold ({ece_threshold}). "
                f"Refusing to save model — set ALLOW_BAD_ECE=1 to override."
            )
            if os.environ.get("ALLOW_BAD_ECE") == "1":
                console.print(f"  [bold yellow]WARNING: {msg}[/]")
            else:
                raise RuntimeError(msg)
    else:
        model = base_model
        final_ece = None

    # Predictions
    train_proba = model.predict_proba(X_train)[:, 1]
    val_proba = model.predict_proba(X_val)[:, 1]
    test_proba = model.predict_proba(X_test)[:, 1]

    # Metrics
    metrics = {}
    for split_name, y_true, y_proba in [
        ("train", y_train, train_proba),
        ("val", y_val, val_proba),
        ("test", y_test, test_proba),
    ]:
        preds = (y_proba >= 0.5).astype(int)
        metrics[split_name] = {
            "log_loss": log_loss(y_true, y_proba),
            "brier_score": brier_score_loss(y_true, y_proba),
            "roc_auc": roc_auc_score(y_true, y_proba) if len(set(y_true)) > 1 else None,
            "accuracy": accuracy_score(y_true, preds),
            "f1": f1_score(y_true, preds),
            "n_samples": len(y_true),
            "positive_rate": y_true.mean(),
        }

    _print_metrics(metrics)

    # Feature importance
    importances = _get_feature_importances(base_model, feature_cols, model_type)

    # Save model (with calibration ECE so score-time gates can enforce it)
    model_path = os.path.join(config.MODELS_DIR, f"over_under_{target}_{model_type}.pkl")
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump({
            "model": model,
            "feature_cols": feature_cols,
            "target": target,
            "val_ece": final_ece,
            "trained_at": datetime.now().isoformat(timespec="seconds"),
        }, f)
    console.print(f"Model saved to {model_path}")

    return {
        "model": model,
        "base_model": base_model,
        "feature_cols": feature_cols,
        "metrics": metrics,
        "importances": importances,
        "predictions": {
            "train": pd.DataFrame({"fight_id": train_df["fight_id"], "y_true": y_train, "y_proba": train_proba}),
            "val": pd.DataFrame({"fight_id": val_df["fight_id"], "y_true": y_val, "y_proba": val_proba}),
            "test": pd.DataFrame({"fight_id": test_df["fight_id"], "y_true": y_test, "y_proba": test_proba}),
        },
    }


def walk_forward_cv(
    target: str = "over_2_5_rounds",
    model_type: str = "xgboost",
    params: Optional[dict[str, Any]] = None,
) -> list[dict[str, float]]:
    """Walk-forward expanding window cross-validation.

    Uses the folds defined in config.CV_FOLDS.

    Returns:
        List of metric dicts, one per fold.
    """
    console.print(f"\n[bold]Walk-forward CV — target: {target}, model: {model_type}[/]")

    df = build_feature_matrix()
    df = impute_with_weight_class_averages(df)
    df = df.dropna(subset=[target])
    df[target] = df[target].astype(int)

    feature_cols = get_feature_columns(df)
    if params is None:
        params = _default_params(model_type)

    fold_results = []
    for fold_idx, fold in enumerate(config.CV_FOLDS):
        train_end = fold["train_end"]
        val_end = fold["val_end"]

        train_mask = df["event_date"] < train_end
        val_mask = (df["event_date"] >= train_end) & (df["event_date"] < val_end)

        X_train = df.loc[train_mask, feature_cols].values
        y_train = df.loc[train_mask, target].values
        X_val = df.loc[val_mask, feature_cols].values
        y_val = df.loc[val_mask, target].values

        if len(y_train) < 50 or len(y_val) < 10:
            console.print(f"  Fold {fold_idx + 1}: skipped (insufficient data)")
            continue

        # Split training data: 80% train, 20% calibration (by date)
        from models.calibration import select_best_calibrator, compute_ece

        train_dates = df.loc[train_mask, "event_date"].sort_values()
        cal_cutoff = train_dates.iloc[int(len(train_dates) * 0.8)]
        cal_mask = train_mask & (df["event_date"] >= cal_cutoff)
        fit_mask = train_mask & (df["event_date"] < cal_cutoff)

        X_fit = df.loc[fit_mask, feature_cols].values
        y_fit = df.loc[fit_mask, target].values
        X_cal = df.loc[cal_mask, feature_cols].values
        y_cal = df.loc[cal_mask, target].values

        if len(y_fit) < 50 or len(y_cal) < 10:
            # Not enough data to split — train on all, no calibration
            w_train_fold = compute_sample_weights(df.loc[train_mask, "event_date"])
            base_model = _create_model(model_type, params)
            base_model.fit(X_train, y_train, sample_weight=w_train_fold)
            y_proba = base_model.predict_proba(X_val)[:, 1]
        else:
            w_fit = compute_sample_weights(df.loc[fit_mask, "event_date"])
            base_model = _create_model(model_type, params)
            base_model.fit(X_fit, y_fit, sample_weight=w_fit)

            # Calibrate within fold
            raw_cal = base_model.predict_proba(X_cal)[:, 1]
            calibrator, cal_name, _ = select_best_calibrator(raw_cal, y_cal)
            if calibrator is not None:
                fold_model = CalibratedModel(base_model, calibrator)
            else:
                fold_model = base_model
            y_proba = fold_model.predict_proba(X_val)[:, 1]

        preds = (y_proba >= 0.5).astype(int)
        fold_ece = compute_ece(y_val, y_proba)

        fold_metrics = {
            "fold": fold_idx + 1,
            "train_end": train_end,
            "val_end": val_end,
            "n_train": len(y_train),
            "n_val": len(y_val),
            "log_loss": log_loss(y_val, y_proba),
            "brier_score": brier_score_loss(y_val, y_proba),
            "roc_auc": roc_auc_score(y_val, y_proba) if len(set(y_val)) > 1 else None,
            "accuracy": accuracy_score(y_val, preds),
            "ece": fold_ece,
        }
        fold_results.append(fold_metrics)
        console.print(
            f"  Fold {fold_idx + 1}: train<{train_end}, val<{val_end} | "
            f"n={len(y_val)}, AUC={fold_metrics['roc_auc']:.3f}, "
            f"Brier={fold_metrics['brier_score']:.4f}, ECE={fold_ece:.4f}"
        )

    if fold_results:
        avg_auc = np.mean([f["roc_auc"] for f in fold_results if f["roc_auc"]])
        avg_brier = np.mean([f["brier_score"] for f in fold_results])
        avg_ece = np.mean([f["ece"] for f in fold_results])
        console.print(f"  [bold]Avg AUC: {avg_auc:.3f}, Avg Brier: {avg_brier:.4f}, Avg ECE: {avg_ece:.4f}[/]")

    return fold_results


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _default_params(model_type: str) -> dict[str, Any]:
    """Default hyperparameters."""
    if model_type == "xgboost":
        # Optuna-tuned (80 trials, walk-forward CV, 2026-04 retune after
        # market + cardio + referee + style + venue + recency features).
        # Deeper trees + much lower reg_lambda reflect the wider signal
        # landscape — previous shallow/heavy-reg config was fighting weak
        # features rather than expressing model capacity.
        return {
            "n_estimators": 731,
            "max_depth": 4,
            "learning_rate": 0.0195,
            "min_child_weight": 5,
            "subsample": 0.553,
            "colsample_bytree": 0.491,
            "reg_alpha": 0.058,
            "reg_lambda": 0.102,
            "gamma": 7.481,
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "random_state": 42,
            "verbosity": 0,
        }
    elif model_type == "lightgbm":
        # Optuna-tuned (150 trials, walk-forward CV)
        return {
            "n_estimators": 695,
            "max_depth": 2,
            "learning_rate": 0.011,
            "min_child_samples": 86,
            "subsample": 0.838,
            "colsample_bytree": 0.374,
            "reg_alpha": 0.097,
            "reg_lambda": 8.357,
            "num_leaves": 17,
            "objective": "binary",
            "metric": "binary_logloss",
            "random_state": 42,
            "verbose": -1,
        }
    elif model_type == "logistic":
        return {"C": 0.1, "max_iter": 2000, "random_state": 42}
    return {}


def _create_model(model_type: str, params: dict[str, Any]) -> Any:
    """Create a model instance."""
    if model_type == "xgboost":
        return XGBClassifier(**params)
    elif model_type == "lightgbm":
        return LGBMClassifier(**params)
    elif model_type == "logistic":
        return LogisticRegression(**params)
    raise ValueError(f"Unknown model type: {model_type}")


def _get_feature_importances(
    model: Any, feature_cols: list[str], model_type: str
) -> pd.DataFrame:
    """Extract feature importances from the model."""
    if model_type in ("xgboost", "lightgbm"):
        importances = model.feature_importances_
    elif model_type == "logistic":
        importances = np.abs(model.coef_[0])
    else:
        return pd.DataFrame()

    imp_df = pd.DataFrame({
        "feature": feature_cols,
        "importance": importances,
    }).sort_values("importance", ascending=False)

    return imp_df


def _print_metrics(metrics: dict[str, dict]) -> None:
    """Pretty-print metrics for all splits."""
    console.print("\n[bold]Model Metrics:[/]")
    for split, m in metrics.items():
        auc = f"{m['roc_auc']:.3f}" if m['roc_auc'] else "N/A"
        console.print(
            f"  {split:5s}: n={m['n_samples']:5d} | "
            f"AUC={auc} | Brier={m['brier_score']:.4f} | "
            f"LogLoss={m['log_loss']:.4f} | Acc={m['accuracy']:.3f} | "
            f"F1={m['f1']:.3f} | Base rate={m['positive_rate']:.2f}"
        )


if __name__ == "__main__":
    # Train all three model types for comparison
    for mt in ["logistic", "xgboost", "lightgbm"]:
        result = train_over_under_model(target="over_2_5_rounds", model_type=mt)
        console.print(f"\nTop 10 features ({mt}):")
        console.print(result["importances"].head(10).to_string(index=False))
        console.print()
