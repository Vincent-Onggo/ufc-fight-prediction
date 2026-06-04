"""Hyperparameter tuning with Optuna using walk-forward cross-validation."""

from typing import Any, Optional

import numpy as np
import optuna
from sklearn.metrics import log_loss
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from rich.console import Console

import config
from features.engineer import (
    build_feature_matrix,
    get_feature_columns,
    impute_with_weight_class_averages,
)
from models.train_over_under import compute_sample_weights

console = Console()

# Suppress Optuna info logging
optuna.logging.set_verbosity(optuna.logging.WARNING)


def tune_over_under(
    target: str = "over_2_5_rounds",
    model_type: str = "xgboost",
    n_trials: int = config.OPTUNA_N_TRIALS,
) -> dict[str, Any]:
    """Tune hyperparameters for the over/under model using walk-forward CV.

    Args:
        target: Target column name.
        model_type: "xgboost" or "lightgbm".
        n_trials: Number of Optuna trials.

    Returns:
        Dict with best_params, best_score, and study.
    """
    console.print(f"\n[bold]Tuning {model_type} for {target} ({n_trials} trials)...[/]")

    # Pre-build feature matrix (expensive, do once)
    df = build_feature_matrix()
    df = impute_with_weight_class_averages(df)
    df = df.dropna(subset=[target])
    df[target] = df[target].astype(int)
    feature_cols = get_feature_columns(df)

    def objective(trial: optuna.Trial) -> float:
        if model_type == "xgboost":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
                "max_depth": trial.suggest_int("max_depth", 2, 6),
                "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
                "min_child_weight": trial.suggest_int("min_child_weight", 5, 50),
                "subsample": trial.suggest_float("subsample", 0.5, 0.9),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 0.8),
                "reg_alpha": trial.suggest_float("reg_alpha", 0.01, 20.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 20.0, log=True),
                "gamma": trial.suggest_float("gamma", 0, 10.0),
                "objective": "binary:logistic",
                "eval_metric": "logloss",
                "random_state": 42,
                "verbosity": 0,
            }
        elif model_type == "lightgbm":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
                "max_depth": trial.suggest_int("max_depth", 2, 6),
                "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
                "min_child_samples": trial.suggest_int("min_child_samples", 20, 100),
                "subsample": trial.suggest_float("subsample", 0.5, 0.9),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 0.8),
                "reg_alpha": trial.suggest_float("reg_alpha", 0.01, 20.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 20.0, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 8, 63),
                "objective": "binary",
                "metric": "binary_logloss",
                "random_state": 42,
                "verbose": -1,
            }
        else:
            raise ValueError(f"Tuning not supported for {model_type}")

        # Walk-forward CV
        fold_losses = []
        for fold in config.CV_FOLDS:
            train_mask = df["event_date"] < fold["train_end"]
            val_mask = (df["event_date"] >= fold["train_end"]) & (df["event_date"] < fold["val_end"])

            X_train = df.loc[train_mask, feature_cols].values
            y_train = df.loc[train_mask, target].values
            X_val = df.loc[val_mask, feature_cols].values
            y_val = df.loc[val_mask, target].values

            if len(y_train) < 50 or len(y_val) < 10:
                continue

            w_train = compute_sample_weights(df.loc[train_mask, "event_date"])

            if model_type == "xgboost":
                model = XGBClassifier(**params)
            else:
                model = LGBMClassifier(**params)

            model.fit(X_train, y_train, sample_weight=w_train)
            y_proba = model.predict_proba(X_val)[:, 1]
            fold_losses.append(log_loss(y_val, y_proba))

        return np.mean(fold_losses) if fold_losses else float("inf")

    study = optuna.create_study(direction="minimize", study_name=f"{model_type}_{target}")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best = study.best_trial
    console.print(f"\n[bold green]Best trial:[/]")
    console.print(f"  Log-loss: {best.value:.4f}")
    console.print(f"  Params: {best.params}")

    return {
        "best_params": best.params,
        "best_score": best.value,
        "study": study,
    }


if __name__ == "__main__":
    result = tune_over_under(target="over_2_5_rounds", model_type="xgboost", n_trials=50)
