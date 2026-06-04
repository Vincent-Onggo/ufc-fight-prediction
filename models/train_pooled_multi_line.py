"""Direction 1: Pooled multi-line model.

Hypothesis: O/U 1.5, 2.5, 3.5, 4.5 share underlying signal (fighter cardio, 
finish rate, referee tendency, pace). A single model with line as a feature 
may find structure that per-line models miss, especially for sparse lines.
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
from models.train_over_under import (
    compute_sample_weights,
    CalibratedModel,
    drop_dead_weight_features,
    _default_params,
    _create_model,
    _get_feature_importances,
)

console = Console()


def build_pooled_dataset() -> pd.DataFrame:
    """Build pooled dataset where each (fight, line) is a row.
    
    Creates separate rows for each O/U line that the fight has data for,
    with line_threshold as a feature.
    """
    console.print("[bold]Building pooled multi-line dataset...[/]")
    
    # Get base feature matrix
    df = build_feature_matrix()
    df = impute_with_weight_class_averages(df)
    
    # Lines to pool
    lines = ["over_1_5_rounds", "over_2_5_rounds", "over_3_5_rounds", "over_4_5_rounds"]
    
    pooled_rows = []
    
    for _, fight_row in df.iterrows():
        fight_id = fight_row["fight_id"]
        event_date = fight_row["event_date"]
        
        # For each line, create a row if target exists
        for line in lines:
            target_val = fight_row.get(line)
            if pd.notna(target_val):
                # Copy all base features
                row_data = fight_row.to_dict()
                
                # Add line-specific features
                row_data["target_line"] = line
                line_threshold = float(line.split("_")[1] + "." + line.split("_")[2])
                row_data["line_threshold"] = line_threshold
                row_data["target"] = int(target_val)
                
                # Add line context features
                row_data["is_main_event_line"] = row_data.get("scheduled_rounds", 3) == 5 and line_threshold >= 2.5
                row_data["is_prelim_line"] = row_data.get("scheduled_rounds", 3) == 3 and line_threshold <= 2.5
                
                pooled_rows.append(row_data)
    
    pooled_df = pd.DataFrame(pooled_rows)
    console.print(f"  Created {len(pooled_df)} pooled rows from {len(df)} fights")
    
    # Show line distribution
    line_counts = pooled_df["target_line"].value_counts()
    console.print("  Line distribution:")
    for line, count in line_counts.items():
        console.print(f"    {line}: {count} rows")
    
    return pooled_df


def create_pooled_feature_columns(df: pd.DataFrame) -> list[str]:
    """Create feature columns for pooled model, including line features."""
    base_features = get_feature_columns(df)
    
    # Remove line-specific targets and non-numeric columns from features
    exclude_cols = [
        "over_1_5_rounds", "over_2_5_rounds", "over_3_5_rounds", "over_4_5_rounds",
        "target_line", "target"  # target is the label, not a feature
    ]
    base_features = [f for f in base_features if f not in exclude_cols]
    
    # Add pooled-specific features
    pooled_features = base_features + [
        "line_threshold",
        "is_main_event_line", 
        "is_prelim_line"
    ]
    
    # Filter to only columns that exist and are numeric
    pooled_features = [f for f in pooled_features if f in df.columns and df[f].dtype != 'object']
    
    console.print(f"  Pooled features: {len(pooled_features)} ({len(base_features)} base + line features)")
    
    return pooled_features


def train_pooled_model(
    model_type: str = "xgboost",
    calibrate: bool = True,
    params: Optional[dict[str, Any]] = None,
    market_blind: bool = False,
) -> dict[str, Any]:
    """Train pooled multi-line model."""
    console.print(f"\n[bold]Training Pooled Multi-Line Model — {model_type}[/]")
    
    # Build pooled dataset
    df = build_pooled_dataset()
    
    # Split by date (use fight event date)
    train_df, val_df, test_df = split_by_date(df)
    
    feature_cols = create_pooled_feature_columns(df)
    if getattr(config, "DROP_DEAD_WEIGHT_FEATURES", False):
        before = len(feature_cols)
        feature_cols = drop_dead_weight_features(feature_cols)
        console.print(
            f"  [prune] dropped {before - len(feature_cols)} dead-weight features; {len(feature_cols)} retained"
        )
    
    if market_blind:
        from features.market_features import get_market_feature_columns
        blind_drop = set(get_market_feature_columns())
        feature_cols = [c for c in feature_cols if c not in blind_drop]
        console.print(
            f"  [market-blind] dropped {len(blind_drop)} market cols; {len(feature_cols)} features remain"
        )
    
    # Handle NaN filling for logistic regression
    if model_type == "logistic":
        from features.market_features import get_market_feature_columns
        from features.cardio_pace import get_cardio_diff_and_f1_f2_columns
        from features.venue_commission import get_venue_commission_feature_columns

        fill_map = {c: 0.5 for c in get_market_feature_columns()}
        fill_map["market_has_any_odds"] = 0
        fill_map["market_line_count"] = 0
        for c in get_cardio_diff_and_f1_f2_columns():
            fill_map[c] = 0.0
        for c in get_venue_commission_feature_columns():
            fill_map[c] = 0.0
        for name_df in (train_df, val_df, test_df):
            for col, val in fill_map.items():
                if col in name_df.columns:
                    name_df[col] = name_df[col].fillna(val)
    
    # Prepare data
    X_train = train_df[feature_cols].values
    y_train = train_df["target"].values
    X_val = val_df[feature_cols].values
    y_val = val_df["target"].values
    X_test = test_df[feature_cols].values
    y_test = test_df["target"].values
    
    # Sample weights
    w_train = compute_sample_weights(train_df["event_date"])
    console.print(
        f"  Sample weights: min={w_train.min():.3f}, median={np.median(w_train):.3f}, "
        f"max={w_train.max():.3f}"
    )
    
    # Default params
    if params is None:
        params = _default_params(model_type)
    
    # Train model
    console.print(f"Training {model_type} model...")
    base_model = _create_model(model_type, params)
    base_model.fit(X_train, y_train, sample_weight=w_train)
    
    # Calibration (same logic as original)
    if calibrate and model_type != "logistic":
        from models.calibration import (
            select_best_calibrator, compute_ece,
        )
        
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
        else:
            from models.calibration import IsotonicCalibrator
            calibrator = IsotonicCalibrator().fit(raw_proba, y_cal)
            model = CalibratedModel(base_model, calibrator)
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
    
    # Feature importance
    importances = _get_feature_importances(base_model, feature_cols, model_type)
    
    # Save model
    model_path = os.path.join(config.MODELS_DIR, f"pooled_multi_line_{model_type}.pkl")
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump({
            "model": model,
            "base_model": base_model,
            "feature_cols": feature_cols,
            "metrics": metrics,
            "importances": importances,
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
            "train": pd.DataFrame({
                "fight_id": train_df["fight_id"], 
                "target_line": train_df["target_line"],
                "y_true": y_train, 
                "y_proba": train_proba
            }),
            "val": pd.DataFrame({
                "fight_id": val_df["fight_id"], 
                "target_line": val_df["target_line"],
                "y_true": y_val, 
                "y_proba": val_proba
            }),
            "test": pd.DataFrame({
                "fight_id": test_df["fight_id"], 
                "target_line": test_df["target_line"],
                "y_true": y_test, 
                "y_proba": test_proba
            }),
        },
    }


def evaluate_pooled_by_line(model_result: dict[str, Any]) -> pd.DataFrame:
    """Evaluate pooled model performance broken down by individual lines."""
    console.print("\n[bold]Pooled Model Performance by Line:[/]")
    
    lines = ["over_1_5_rounds", "over_2_5_rounds", "over_3_5_rounds", "over_4_5_rounds"]
    results = []
    
    for split in ["val", "test"]:
        preds = model_result["predictions"][split]
        
        for line in lines:
            line_mask = preds["target_line"] == line
            line_preds = preds[line_mask]
            
            if len(line_preds) == 0:
                continue
            
            y_true = line_preds["y_true"].values
            y_proba = line_preds["y_proba"].values
            y_pred = (y_proba >= 0.5).astype(int)
            
            metrics = {
                "split": split,
                "line": line.replace("over_", "O/U ").replace("_rounds", "").replace("_", "."),
                "n_samples": len(y_true),
                "positive_rate": y_true.mean(),
                "roc_auc": roc_auc_score(y_true, y_proba) if len(set(y_true)) > 1 else None,
                "brier_score": brier_score_loss(y_true, y_proba),
                "log_loss": log_loss(y_true, y_proba),
                "accuracy": accuracy_score(y_true, y_pred),
                "f1": f1_score(y_true, y_pred),
            }
            results.append(metrics)
    
    df = pd.DataFrame(results)
    
    # Display results
    table = Table(title="Pooled Model — Per-Line Performance")
    table.add_column("Split")
    table.add_column("Line")
    table.add_column("Samples", justify="right")
    table.add_column("Base Rate", justify="right")
    table.add_column("AUC", justify="right")
    table.add_column("Brier", justify="right")
    
    for _, row in df.iterrows():
        auc = f"{row['roc_auc']:.3f}" if row['roc_auc'] else "N/A"
        table.add_row(
            row["split"], row["line"], str(row["n_samples"]),
            f"{row['positive_rate']:.2f}", auc, f"{row['brier_score']:.4f}"
        )
    console.print(table)
    
    return df


if __name__ == "__main__":
    from rich.table import Table
    
    # Train pooled model
    result = train_pooled_model(model_type="xgboost")
    
    # Evaluate by line
    line_results = evaluate_pooled_by_line(result)
    
    console.print(f"\nTop 15 features:")
    console.print(result["importances"].head(15).to_string(index=False))
