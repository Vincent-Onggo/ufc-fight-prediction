"""Model A — Duration regression.

Predicts total_fight_time_seconds as a continuous variable.
"""

import os
import pickle
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from rich.console import Console

import config
from features.engineer import (
    build_feature_matrix,
    get_feature_columns,
    impute_with_weight_class_averages,
    split_by_date,
)

console = Console()


def train_duration_model(
    model_type: str = "xgboost",
    params: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Train a duration regression model.

    Returns dict with model, metrics, feature importances, and predictions.
    """
    console.print(f"\n[bold]Training Duration Regression — {model_type}[/]")
    df = build_feature_matrix()
    df = impute_with_weight_class_averages(df)

    target = "total_time_seconds"
    df = df.dropna(subset=[target])

    train_df, val_df, test_df = split_by_date(df)
    feature_cols = get_feature_columns(df)

    X_train = train_df[feature_cols].values
    y_train = train_df[target].values
    X_val = val_df[feature_cols].values
    y_val = val_df[target].values
    X_test = test_df[feature_cols].values
    y_test = test_df[target].values

    if params is None:
        params = _default_params(model_type)

    model = _create_model(model_type, params)
    model.fit(X_train, y_train)

    # Evaluate
    metrics = {}
    for name, X, y in [("train", X_train, y_train), ("val", X_val, y_val), ("test", X_test, y_test)]:
        preds = model.predict(X)
        metrics[name] = {
            "mae": mean_absolute_error(y, preds),
            "rmse": np.sqrt(mean_squared_error(y, preds)),
            "r2": r2_score(y, preds),
            "n": len(y),
            "mae_rounds": mean_absolute_error(y, preds) / config.ROUND_DURATION_SECONDS,
        }

    _print_metrics(metrics)

    # Save
    model_path = os.path.join(config.MODELS_DIR, f"duration_{model_type}.pkl")
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump({"model": model, "feature_cols": feature_cols}, f)

    return {"model": model, "metrics": metrics, "feature_cols": feature_cols}


def _default_params(model_type: str) -> dict:
    if model_type == "xgboost":
        return {
            "n_estimators": 500, "max_depth": 3, "learning_rate": 0.03,
            "min_child_weight": 20, "subsample": 0.7, "colsample_bytree": 0.5,
            "reg_alpha": 1.0, "reg_lambda": 5.0, "gamma": 1.0,
            "random_state": 42, "verbosity": 0,
        }
    elif model_type == "lightgbm":
        return {
            "n_estimators": 500, "max_depth": 3, "learning_rate": 0.03,
            "min_child_samples": 50, "subsample": 0.7, "colsample_bytree": 0.5,
            "reg_alpha": 1.0, "reg_lambda": 5.0,
            "random_state": 42, "verbose": -1,
        }
    elif model_type == "ridge":
        return {"alpha": 10.0}
    return {}


def _create_model(model_type: str, params: dict):
    if model_type == "xgboost":
        return XGBRegressor(**params)
    elif model_type == "lightgbm":
        return LGBMRegressor(**params)
    elif model_type == "ridge":
        return Ridge(**params)
    raise ValueError(f"Unknown model type: {model_type}")


def _print_metrics(metrics: dict) -> None:
    console.print("\n[bold]Duration Regression Metrics:[/]")
    for split, m in metrics.items():
        console.print(
            f"  {split:5s}: n={m['n']:5d} | MAE={m['mae']:.0f}s ({m['mae_rounds']:.2f} rds) | "
            f"RMSE={m['rmse']:.0f}s | R²={m['r2']:.3f}"
        )


def train_duration_quantile_model(
    alphas: tuple[float, ...] = (0.1, 0.5, 0.9),
) -> dict[str, Any]:
    """Train XGBoost quantile-regression models at the given alphas.

    Uses ``reg:quantileerror`` (XGBoost >= 2.0). One model per alpha,
    saved as a single bundle so ``score_card`` can render a duration
    band without re-training. Display-only; NEVER fed into betting.
    """
    console.print(f"\n[bold]Training Duration Quantile Regression α={alphas}[/]")
    df = build_feature_matrix()
    df = impute_with_weight_class_averages(df)
    target = "total_time_seconds"
    df = df.dropna(subset=[target])
    train_df, val_df, test_df = split_by_date(df)
    feature_cols = get_feature_columns(df)

    X_train = train_df[feature_cols].values
    y_train = train_df[target].values
    X_test = test_df[feature_cols].values
    y_test = test_df[target].values

    models: dict[float, Any] = {}
    for a in alphas:
        params = {
            "n_estimators": 500, "max_depth": 3, "learning_rate": 0.03,
            "min_child_weight": 20, "subsample": 0.7, "colsample_bytree": 0.5,
            "reg_alpha": 1.0, "reg_lambda": 5.0, "gamma": 1.0,
            "random_state": 42, "verbosity": 0,
            "objective": "reg:quantileerror",
            "quantile_alpha": a,
        }
        m = XGBRegressor(**params)
        m.fit(X_train, y_train)
        models[a] = m

    # Coverage check on test: fraction of actuals inside [p10, p90] band.
    p_lo = models[alphas[0]].predict(X_test)
    p_hi = models[alphas[-1]].predict(X_test)
    inside = float(np.mean((y_test >= p_lo) & (y_test <= p_hi)))
    console.print(
        f"  Test coverage for α[{alphas[0]},{alphas[-1]}] band: {inside:.1%}  "
        f"(target = {alphas[-1] - alphas[0]:.0%})"
    )

    bundle = {"alphas": list(alphas), "models": models, "feature_cols": feature_cols}
    out_path = os.path.join(config.MODELS_DIR, "duration_quantile.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(bundle, f)
    console.print(f"  Saved bundle → {out_path}")
    return bundle


if __name__ == "__main__":
    for mt in ["ridge", "xgboost", "lightgbm"]:
        train_duration_model(model_type=mt)
    train_duration_quantile_model()
