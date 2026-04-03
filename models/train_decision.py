"""Model B — Goes-to-decision binary classifier."""

import os
import pickle
from typing import Any, Optional

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, accuracy_score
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

console = Console()


class CalibratedModel:
    """Wrapper that applies isotonic calibration to a base classifier."""

    def __init__(self, base_model, iso_reg):
        self.base_model = base_model
        self.iso_reg = iso_reg

    def predict_proba(self, X):
        raw = self.base_model.predict_proba(X)[:, 1]
        calibrated = self.iso_reg.predict(raw)
        return np.column_stack([1 - calibrated, calibrated])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def train_decision_model(
    model_type: str = "xgboost",
    calibrate: bool = True,
    params: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Train a goes-to-decision classifier."""
    console.print(f"\n[bold]Training Goes-to-Decision Classifier — {model_type}[/]")
    df = build_feature_matrix()
    df = impute_with_weight_class_averages(df)

    target = "goes_to_decision"
    df = df.dropna(subset=[target])
    df[target] = df[target].astype(int)

    train_df, val_df, test_df = split_by_date(df)
    feature_cols = get_feature_columns(df)

    X_train, y_train = train_df[feature_cols].values, train_df[target].values
    X_val, y_val = val_df[feature_cols].values, val_df[target].values
    X_test, y_test = test_df[feature_cols].values, test_df[target].values

    if params is None:
        if model_type == "xgboost":
            params = {"n_estimators": 500, "max_depth": 3, "learning_rate": 0.03,
                      "min_child_weight": 20, "subsample": 0.7, "colsample_bytree": 0.5,
                      "reg_alpha": 1.0, "reg_lambda": 5.0, "gamma": 1.0,
                      "objective": "binary:logistic", "random_state": 42, "verbosity": 0}
        else:
            params = {"n_estimators": 500, "max_depth": 3, "learning_rate": 0.03,
                      "min_child_samples": 50, "subsample": 0.7, "colsample_bytree": 0.5,
                      "reg_alpha": 1.0, "reg_lambda": 5.0,
                      "objective": "binary", "random_state": 42, "verbose": -1}

    base_model = XGBClassifier(**params) if model_type == "xgboost" else LGBMClassifier(**params)
    base_model.fit(X_train, y_train)

    if calibrate:
        # Calibrate on validation set using isotonic regression
        raw_proba = base_model.predict_proba(X_val)[:, 1]
        iso_reg = IsotonicRegression(out_of_bounds="clip")
        iso_reg.fit(raw_proba, y_val)
        model = CalibratedModel(base_model, iso_reg)
    else:
        model = base_model

    # Metrics
    for name, X, y in [("train", X_train, y_train), ("val", X_val, y_val), ("test", X_test, y_test)]:
        proba = model.predict_proba(X)[:, 1]
        auc = roc_auc_score(y, proba) if len(set(y)) > 1 else 0
        console.print(
            f"  {name:5s}: n={len(y)} | AUC={auc:.3f} | "
            f"Brier={brier_score_loss(y, proba):.4f} | Acc={accuracy_score(y, (proba >= 0.5).astype(int)):.3f}"
        )

    model_path = os.path.join(config.MODELS_DIR, f"decision_{model_type}.pkl")
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump({"model": model, "feature_cols": feature_cols}, f)

    return {"model": model, "feature_cols": feature_cols}


if __name__ == "__main__":
    train_decision_model(model_type="xgboost")
