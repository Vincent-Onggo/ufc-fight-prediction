"""Model D — Over/Under classifier.

Predicts whether a fight will go over or under a round threshold.
Unified model for both 3-round and 5-round fights using scheduled_rounds as a feature.
"""

import os
import pickle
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
    X_train = train_df[feature_cols].values
    y_train = train_df[target].values
    X_val = val_df[feature_cols].values
    y_val = val_df[target].values
    X_test = test_df[feature_cols].values
    y_test = test_df[target].values

    # Default params
    if params is None:
        params = _default_params(model_type)

    # Train
    console.print(f"Training {model_type} model...")
    base_model = _create_model(model_type, params)
    base_model.fit(X_train, y_train)

    # Calibrate
    if calibrate and model_type != "logistic":
        from models.calibration import (
            IsotonicCalibrator, PlattCalibrator, TemperatureScaler,
            select_best_calibrator, compute_ece,
        )

        raw_proba = base_model.predict_proba(X_val)[:, 1]
        cal_method = getattr(config, "CALIBRATION_METHOD", "auto")

        if cal_method == "auto":
            calibrator, cal_name, cal_ece = select_best_calibrator(raw_proba, y_val)
            if calibrator is None:
                console.print("  No calibrator improved ECE; using raw probabilities.")
                model = base_model
            else:
                console.print(f"  Auto-selected: [bold]{cal_name}[/] (ECE={cal_ece:.4f})")
                model = CalibratedModel(base_model, calibrator)
        elif cal_method == "isotonic":
            calibrator = IsotonicCalibrator().fit(raw_proba, y_val)
            model = CalibratedModel(base_model, calibrator)
        elif cal_method == "platt":
            calibrator = PlattCalibrator().fit(raw_proba, y_val)
            model = CalibratedModel(base_model, calibrator)
        elif cal_method == "temperature":
            calibrator = TemperatureScaler().fit(raw_proba, y_val)
            model = CalibratedModel(base_model, calibrator)
        else:
            # Fallback to isotonic
            calibrator = IsotonicCalibrator().fit(raw_proba, y_val)
            model = CalibratedModel(base_model, calibrator)

        # ECE warning
        ece_threshold = getattr(config, "ECE_THRESHOLD", 0.05)
        cal_proba = model.predict_proba(X_val)[:, 1]
        final_ece = compute_ece(y_val, cal_proba)
        if final_ece > ece_threshold:
            console.print(
                f"  [bold yellow]WARNING: Calibrated ECE ({final_ece:.4f}) > "
                f"threshold ({ece_threshold}). Consider more calibration data.[/]"
            )
    else:
        model = base_model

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

    # Save model
    model_path = os.path.join(config.MODELS_DIR, f"over_under_{target}_{model_type}.pkl")
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump({"model": model, "feature_cols": feature_cols, "target": target}, f)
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
            base_model = _create_model(model_type, params)
            base_model.fit(X_train, y_train)
            y_proba = base_model.predict_proba(X_val)[:, 1]
        else:
            base_model = _create_model(model_type, params)
            base_model.fit(X_fit, y_fit)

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
        # Optuna-tuned (150 trials, walk-forward CV)
        return {
            "n_estimators": 282,
            "max_depth": 2,
            "learning_rate": 0.049,
            "min_child_weight": 9,
            "subsample": 0.657,
            "colsample_bytree": 0.582,
            "reg_alpha": 0.256,
            "reg_lambda": 3.594,
            "gamma": 8.372,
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
