"""Model C — Round of finish multi-class classifier."""

import os
import pickle
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, accuracy_score
from xgboost import XGBClassifier
from rich.console import Console

import config
from features.engineer import (
    build_feature_matrix,
    get_feature_columns,
    impute_with_weight_class_averages,
    split_by_date,
)

console = Console()

# Classes: R1, R2, R3, R4, R5, Decision
ROUND_CLASSES = ["R1", "R2", "R3", "R4", "R5", "Decision"]


def train_round_model(
    params: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Train a round-of-finish multi-class classifier."""
    console.print("\n[bold]Training Round of Finish Classifier[/]")
    df = build_feature_matrix()
    df = impute_with_weight_class_averages(df)

    # Build target: map finish_round to class, decision = "Decision"
    def _round_class(row: pd.Series) -> Optional[str]:
        method = (row.get("method") or "").upper()
        if method in ("U-DEC", "S-DEC", "M-DEC") or "decision" in method.lower():
            return "Decision"
        fr = row.get("finish_round")
        if fr and 1 <= fr <= 5:
            return f"R{int(fr)}"
        return None

    # Get feature columns before adding target columns
    feature_cols = get_feature_columns(df)

    df["round_class"] = df.apply(_round_class, axis=1)
    df = df.dropna(subset=["round_class"])

    # Encode
    class_map = {c: i for i, c in enumerate(ROUND_CLASSES)}
    df["round_class_encoded"] = df["round_class"].map(class_map)
    df = df.dropna(subset=["round_class_encoded"])
    df["round_class_encoded"] = df["round_class_encoded"].astype(int)

    train_df, val_df, test_df = split_by_date(df)

    X_train, y_train = train_df[feature_cols].values, train_df["round_class_encoded"].values
    X_val, y_val = val_df[feature_cols].values, val_df["round_class_encoded"].values
    X_test, y_test = test_df[feature_cols].values, test_df["round_class_encoded"].values

    if params is None:
        params = {
            "n_estimators": 500, "max_depth": 3, "learning_rate": 0.03,
            "min_child_weight": 20, "subsample": 0.7, "colsample_bytree": 0.5,
            "reg_alpha": 1.0, "reg_lambda": 5.0, "gamma": 1.0,
            "objective": "multi:softprob", "num_class": len(ROUND_CLASSES),
            "random_state": 42, "verbosity": 0,
        }

    model = XGBClassifier(**params)
    model.fit(X_train, y_train)

    # Evaluate
    for name, X, y in [("train", X_train, y_train), ("val", X_val, y_val), ("test", X_test, y_test)]:
        proba = model.predict_proba(X)
        preds = model.predict(X)
        ll = log_loss(y, proba, labels=list(range(len(ROUND_CLASSES))))
        acc = accuracy_score(y, preds)
        console.print(f"  {name:5s}: n={len(y)} | LogLoss={ll:.4f} | Acc={acc:.3f}")

    # Show class distribution
    console.print("\nClass distribution (test):")
    for i, cls in enumerate(ROUND_CLASSES):
        count = (y_test == i).sum()
        console.print(f"  {cls}: {count} ({count / len(y_test):.1%})")

    model_path = os.path.join(config.MODELS_DIR, f"round_xgboost.pkl")
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump({"model": model, "feature_cols": feature_cols, "classes": ROUND_CLASSES}, f)

    return {"model": model, "feature_cols": feature_cols, "classes": ROUND_CLASSES}


if __name__ == "__main__":
    train_round_model()
