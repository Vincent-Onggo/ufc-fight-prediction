"""Main feature engineering pipeline.

Builds a feature matrix from the database with strict temporal filtering
to prevent data leakage. Every feature for a given fight uses only data
from fights that occurred before it.
"""

import os
import sqlite3
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, MofNCompleteColumn

import config
from database.db import get_connection, get_all_fights
from features.duration_features import compute_fighter_features, compute_fight_level_features
from cardio.fatigue_features import compute_cardio_features
from styles.cluster import compute_style_vector

console = Console()

FEATURE_CACHE_PATH = Path("data/feature_matrix.parquet")


def _cache_is_fresh() -> bool:
    """Check if the parquet cache exists and is newer than the database."""
    if not FEATURE_CACHE_PATH.exists():
        return False
    db_path = Path(config.DB_PATH)
    if not db_path.exists():
        return False
    cache_mtime = FEATURE_CACHE_PATH.stat().st_mtime
    db_mtime = db_path.stat().st_mtime
    return cache_mtime > db_mtime


def build_feature_matrix(
    conn: Optional[sqlite3.Connection] = None,
    min_fights: int = config.MIN_FIGHTS_THRESHOLD,
    rebuild: bool = False,
) -> pd.DataFrame:
    """Build the complete feature matrix for all fights in the database.

    Each row = one fight. Features are computed using only pre-fight data.
    Results are cached as a parquet file; use rebuild=True to force recompute.

    Args:
        conn: Database connection. If None, creates one.
        min_fights: Minimum prior fights for a fighter to have valid features.
            Fighters below this threshold get imputed with weight-class averages.
        rebuild: If True, ignore cache and rebuild from scratch.

    Returns:
        DataFrame with columns: fight_id, event_date, target variables, and all features.
    """
    # Try loading from cache
    if not rebuild and _cache_is_fresh():
        console.print(f"Loading cached feature matrix from {FEATURE_CACHE_PATH}")
        df = pd.read_parquet(FEATURE_CACHE_PATH)
        console.print(f"Feature matrix: {len(df)} fights x {len(df.columns)} columns (cached)")
        return df

    should_close = False
    if conn is None:
        conn = get_connection()
        should_close = True

    fights = get_all_fights(conn)
    fights = [dict(f) for f in fights]
    console.print(f"Building features for {len(fights)} fights...")

    rows = []
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Feature engineering", total=len(fights))
        for fight in fights:
            row = _build_fight_features(conn, fight, min_fights)
            if row is not None:
                rows.append(row)
            progress.update(task, advance=1)

    if should_close:
        conn.close()

    df = pd.DataFrame(rows)

    # Save to cache
    FEATURE_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(FEATURE_CACHE_PATH, index=False)
    console.print(f"Feature matrix: {len(df)} fights x {len(df.columns)} columns (saved to cache)")
    return df


def _build_fight_features(
    conn: sqlite3.Connection,
    fight: dict,
    min_fights: int,
) -> Optional[dict]:
    """Build feature row for a single fight."""
    fight_id = fight["fight_id"]
    event_date = fight.get("event_date", "")
    if not event_date:
        return None

    f1_id = fight["fighter1_id"]
    f2_id = fight["fighter2_id"]

    # Compute fighter-level features
    f1_feats = compute_fighter_features(conn, f1_id, event_date)
    f2_feats = compute_fighter_features(conn, f2_id, event_date)

    # Compute fight-level features
    fight_feats = compute_fight_level_features(conn, fight, f1_feats, f2_feats)

    # Build the row
    row: dict = {
        "fight_id": fight_id,
        "event_date": event_date,
        "fighter1_id": f1_id,
        "fighter2_id": f2_id,
        "weight_class": fight.get("weight_class", ""),
    }

    # Target variables
    row["total_time_seconds"] = fight.get("total_time_seconds")
    row["finish_round"] = fight.get("finish_round")
    row["method"] = fight.get("method", "")
    row["scheduled_rounds"] = fight.get("scheduled_rounds", 3)

    # Binary targets
    method = (fight.get("method") or "").upper()
    is_decision = 1 if method in ("U-DEC", "S-DEC", "M-DEC") or "decision" in method.lower() else 0
    row["goes_to_decision"] = is_decision

    total_time = fight.get("total_time_seconds")
    if total_time is not None:
        row["over_1_5_rounds"] = 1 if total_time > 1.5 * config.ROUND_DURATION_SECONDS else 0
        row["over_2_5_rounds"] = 1 if total_time > 2.5 * config.ROUND_DURATION_SECONDS else 0
        row["over_3_5_rounds"] = 1 if total_time > 3.5 * config.ROUND_DURATION_SECONDS else 0
        row["over_4_5_rounds"] = 1 if total_time > 4.5 * config.ROUND_DURATION_SECONDS else 0
    else:
        row["over_1_5_rounds"] = None
        row["over_2_5_rounds"] = None
        row["over_3_5_rounds"] = None
        row["over_4_5_rounds"] = None

    # Fighter features (prefixed)
    for prefix, feats in [("f1_", f1_feats), ("f2_", f2_feats)]:
        for key, val in feats.items():
            row[prefix + key] = val

    # Differentials (f1 - f2 for key features)
    for key in [
        "avg_fight_duration", "finish_rate", "decision_rate",
        "been_finished_rate", "sig_strikes_per_min", "sig_strike_accuracy",
        "takedowns_per_15min", "takedown_accuracy", "takedown_defense",
        "absorbed_per_min", "age",
        # Recency-weighted differentials
        "recent_finish_rate", "recent_decision_rate",
        "recent_been_finished_rate", "recent_sig_strikes_per_min",
        "recent_sig_strike_accuracy", "recent_takedowns_per_15min",
        "recent_takedown_accuracy", "recent_takedown_defense",
        "recent_absorbed_per_min",
    ]:
        f1_val = f1_feats.get(key)
        f2_val = f2_feats.get(key)
        if f1_val is not None and f2_val is not None:
            row[f"diff_{key}"] = f1_val - f2_val
        else:
            row[f"diff_{key}"] = None

    # Fight-level features
    for key, val in fight_feats.items():
        row[key] = val

    # --- Cardio features ---
    cardio_feats = compute_cardio_features(conn, f1_id, f2_id, event_date)
    for key, val in cardio_feats.items():
        row[key] = val

    # --- Style vector features (raw dimensions, no clustering needed) ---
    f1_style = compute_style_vector(conn, f1_id, event_date)
    f2_style = compute_style_vector(conn, f2_id, event_date)
    style_keys = [
        "striking_rate", "striking_accuracy", "head_pct", "body_pct",
        "leg_pct", "distance_pct", "clinch_pct", "ground_pct",
        "td_rate", "td_accuracy", "sub_rate", "ctrl_per_fight", "kd_rate",
    ]
    for key in style_keys:
        row[f"f1_style_{key}"] = f1_style.get(key) if f1_style else None
        row[f"f2_style_{key}"] = f2_style.get(key) if f2_style else None
        f1_val = f1_style.get(key) if f1_style else None
        f2_val = f2_style.get(key) if f2_style else None
        if f1_val is not None and f2_val is not None:
            row[f"diff_style_{key}"] = f1_val - f2_val
        else:
            row[f"diff_style_{key}"] = None

    # Flag: both fighters have enough history
    row["f1_has_history"] = 1 if f1_feats.get("num_fights", 0) >= min_fights else 0
    row["f2_has_history"] = 1 if f2_feats.get("num_fights", 0) >= min_fights else 0

    return row


def impute_with_weight_class_averages(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing features with weight class averages, then global averages.

    For fighters with fewer than MIN_FIGHTS_THRESHOLD prior fights,
    fill missing features with the average value from their weight class.
    Also handles fight-level features (referee stats, combined metrics, etc.).
    """
    exclude = {
        "fight_id", "event_date", "fighter1_id", "fighter2_id", "weight_class",
        "total_time_seconds", "finish_round", "method", "scheduled_rounds",
        "goes_to_decision", "over_1_5_rounds", "over_2_5_rounds", "over_3_5_rounds", "over_4_5_rounds",
        "f1_has_history", "f2_has_history",
    }
    all_feature_cols = [c for c in df.columns if c not in exclude]

    for wc in df["weight_class"].unique():
        mask = df["weight_class"] == wc
        wc_df = df.loc[mask, all_feature_cols]
        wc_means = wc_df.mean()

        for col in all_feature_cols:
            df.loc[mask, col] = df.loc[mask, col].fillna(wc_means.get(col, 0))

    # Fill remaining NaN with global averages
    for col in all_feature_cols:
        df[col] = df[col].fillna(df[col].mean())

    # Fill any remaining NaN with 0
    df[all_feature_cols] = df[all_feature_cols].fillna(0)

    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Get the list of feature columns (excluding targets and metadata)."""
    exclude = {
        "fight_id", "event_date", "fighter1_id", "fighter2_id", "weight_class",
        "total_time_seconds", "finish_round", "method", "scheduled_rounds",
        "goes_to_decision", "over_1_5_rounds", "over_2_5_rounds", "over_3_5_rounds", "over_4_5_rounds",
        "f1_has_history", "f2_has_history",
    }
    return [c for c in df.columns if c not in exclude]


def split_by_date(
    df: pd.DataFrame,
    train_cutoff: str = config.TRAIN_CUTOFF,
    val_cutoff: str = config.VAL_CUTOFF,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split data by date into train/val/test sets."""
    train = df[df["event_date"] < train_cutoff].copy()
    val = df[(df["event_date"] >= train_cutoff) & (df["event_date"] < val_cutoff)].copy()
    test = df[df["event_date"] >= val_cutoff].copy()

    console.print(f"Train: {len(train)} fights (before {train_cutoff})")
    console.print(f"Val:   {len(val)} fights ({train_cutoff} to {val_cutoff})")
    console.print(f"Test:  {len(test)} fights (after {val_cutoff})")

    return train, val, test
