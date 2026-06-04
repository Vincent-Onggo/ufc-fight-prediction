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
from features.market_features import compute_market_features, get_market_feature_columns
from features.cardio_pace import (
    compute_cardio_pace_features,
    get_cardio_diff_and_f1_f2_columns,
)
from features.venue_commission import (
    compute_venue_commission_features,
    get_venue_commission_feature_columns,
    log_unmatched_locations,
)
from features.fight_context import (
    compute_fight_context_features,
    get_fight_context_feature_columns,
)
from features.elo import build_elo_table, EloTable
from cardio.fatigue_features import compute_cardio_features
from styles.cluster import compute_style_vector

console = Console()

FEATURE_CACHE_PATH = Path("data/feature_matrix.parquet")


# ---------------------------------------------------------------------------
# Style-clash scoring (gated by config.USE_FIXED_STYLE_CLASH)
# ---------------------------------------------------------------------------

def _legacy_style_clash_score(f1_style: dict, f2_style: dict) -> float:
    """Original formula (P1.4). Kept for the A/B and as a regression anchor.

    Algebra: ``(f1_strike * f2_strike) - (f1_grap * f2_grap)`` where
    ``strike = striking_rate * distance_pct`` and
    ``grap = td_rate * ground_pct``.

    De-facto sign: positive → striker-vs-striker, negative → grappler-
    vs-grappler. The header comment in the original site claimed the
    opposite; the algebra is the source of truth. Audited 2026-04-26
    (data/diag_style_clash output): 70 % of fights with both fighters
    at td_rate ≥ 4 scored positive, i.e. were miscoded as striker fights.
    Root cause: distance_pct and ground_pct are *strike-share* metrics,
    not *time-share*; a wrestler who lands his few strikes at distance
    looks identical to a kickboxer.
    """
    f1_strike = (f1_style.get("striking_rate") or 0) * (f1_style.get("distance_pct") or 0)
    f2_strike = (f2_style.get("striking_rate") or 0) * (f2_style.get("distance_pct") or 0)
    f1_grap = (f1_style.get("td_rate") or 0) * (f1_style.get("ground_pct") or 0)
    f2_grap = (f2_style.get("td_rate") or 0) * (f2_style.get("ground_pct") or 0)
    return float((f1_strike * f2_strike) - (f1_grap * f2_grap))


def _fighter_archetype_score(style: dict | None) -> float:
    """Map a fighter's style vector to a single archetype scalar in (-1, +1).

    +1 ⇒ pure striker, -1 ⇒ pure grappler, 0 ⇒ balanced.

    Combines striking-side and grappling-side indicators. tanh squashes
    the raw difference into a bounded, smooth response so trees don't
    have to memorize hard thresholds. Scale factors are hand-tuned
    against population characteristics (median striker has
    striking_rate ≈ 4 sig/min and distance_pct > 0.6; median wrestler
    has td_rate ≥ 4 attempts/15min and ctrl_per_fight ≥ 120s).

    Critically, this DOES condition on td_rate, sub_rate, and
    ctrl_per_fight — fixing the legacy bug where two fighters with
    td_rate ≈ 6 would still score as strikers because they happened
    to land their strikes at distance.
    """
    if not style:
        return 0.0

    # Striker pull: more strikes per minute, larger share at range.
    striker = (
        (style.get("striking_rate") or 0) / 4.0
        + max(0.0, (style.get("distance_pct") or 0) - 0.6)
    )
    # Grappler pull: takedowns, sub attempts, and control time —
    # the three "what does this person *actually do* in the cage" metrics
    # the legacy formula ignored.
    grappler = (
        (style.get("td_rate") or 0) / 4.0
        + (style.get("sub_rate") or 0) / 1.0
        + (style.get("ctrl_per_fight") or 0) / 120.0
        + max(0.0, (style.get("ground_pct") or 0) - 0.10)
    )
    raw = striker - grappler
    return float(np.tanh(raw))


def _fixed_style_clash_score(f1_style: dict, f2_style: dict) -> float:
    """Fixed style_clash_score with documented sign convention.

    Per-fighter archetype scores s1, s2 ∈ (-1, +1) (see
    `_fighter_archetype_score`) are summed and negated.

    Sign convention (single source of truth):
        +2.0   ≈ both fighters lean grappler  → expect longer / decision
         0     ≈ mixed matchup OR two balanced generalists
        -2.0   ≈ both fighters lean striker   → expect shorter / finish

    Aligned with the over/under target: higher clash_score ⇒ longer
    fight ⇒ more likely OVER. This makes the feature directly
    interpretable for human review.
    """
    s1 = _fighter_archetype_score(f1_style)
    s2 = _fighter_archetype_score(f2_style)
    return float(-(s1 + s2))


def compute_style_clash_score(
    f1_style: dict | None, f2_style: dict | None,
) -> float | None:
    """Dispatcher: return None when style data missing; otherwise route by flag."""
    if not f1_style or not f2_style:
        return None
    if getattr(config, "USE_FIXED_STYLE_CLASH", False):
        return _fixed_style_clash_score(f1_style, f2_style)
    return _legacy_style_clash_score(f1_style, f2_style)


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

    # Pre-load event_id → location so venue/commission features can look
    # up location without joining on every fight.
    event_location = {
        r[0]: r[1] for r in conn.execute("SELECT event_id, location FROM events").fetchall()
    }
    # Event name (for title-fight heuristic) + fights-on-card (card size).
    event_name_map = {
        r[0]: r[1] for r in conn.execute("SELECT event_id, name FROM events").fetchall()
    }
    fights_on_card_map = {
        r[0]: r[1] for r in conn.execute(
            "SELECT event_id, COUNT(*) FROM fights GROUP BY event_id"
        ).fetchall()
    }
    # Coverage log: surface any unmatched locations so thin-coverage
    # features aren't trusted silently.
    log_unmatched_locations(conn)

    # Build the Elo table once for the entire matrix build. Walking all
    # fights chronologically is O(N) and would be wasteful to repeat per
    # row inside compute_fighter_features. Gated by config: when off,
    # the matrix returns to its pre-Elo column shape.
    if getattr(config, "USE_ELO_FEATURES", False):
        console.print("Building Elo table for opponent-quality features...")
        elo_table = build_elo_table(conn)
    else:
        elo_table = None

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
            eid = fight.get("event_id")
            location = event_location.get(eid)
            event_name = event_name_map.get(eid)
            fights_on_card = fights_on_card_map.get(eid)
            row = _build_fight_features(
                conn, fight, min_fights, location,
                event_name=event_name, fights_on_card=fights_on_card,
                elo_table=elo_table,
            )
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
    location: Optional[str] = None,
    event_name: Optional[str] = None,
    fights_on_card: Optional[int] = None,
    elo_table: Optional[EloTable] = None,
) -> Optional[dict]:
    """Build feature row for a single fight."""
    from features.feature_config import EXCLUDED_METHODS

    fight_id = fight["fight_id"]
    event_date = fight.get("event_date", "")
    if not event_date:
        return None

    # Skip fights with unreliable outcomes — they can't serve as training
    # labels (duration / who won is ambiguous or void).
    method = fight.get("method") or ""
    if method in EXCLUDED_METHODS:
        return None

    f1_id = fight["fighter1_id"]
    f2_id = fight["fighter2_id"]

    # Compute fighter-level features
    f1_feats = compute_fighter_features(conn, f1_id, event_date, elo_table=elo_table)
    f2_feats = compute_fighter_features(conn, f2_id, event_date, elo_table=elo_table)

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
    diff_keys = [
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
        # P1.6 recency expansion: arithmetic last-3 features + layoff
        "last_3_fights_avg_duration", "last_3_fights_finish_rate",
        "days_since_last_fight",
    ]
    if getattr(config, "USE_ELO_FEATURES", False):
        diff_keys += [
            "elo", "avg_opp_elo",
            "quality_adj_finish_rate", "quality_adj_been_finished_rate",
        ]
    for key in diff_keys:
        f1_val = f1_feats.get(key)
        f2_val = f2_feats.get(key)
        if f1_val is not None and f2_val is not None:
            row[f"diff_{key}"] = f1_val - f2_val
        else:
            row[f"diff_{key}"] = None

    # Fight-level features
    for key, val in fight_feats.items():
        row[key] = val

    # --- Cardio features (legacy fatigue index) ---
    cardio_feats = compute_cardio_features(conn, f1_id, f2_id, event_date)
    for key, val in cardio_feats.items():
        row[key] = val

    # --- Cardio/pace features (per-fighter round-level pace decay) ---
    f1_cp = compute_cardio_pace_features(conn, f1_id, event_date)
    f2_cp = compute_cardio_pace_features(conn, f2_id, event_date)
    for key in f1_cp.keys():
        v1 = f1_cp.get(key)
        v2 = f2_cp.get(key)
        row[f"f1_{key}"] = v1
        row[f"f2_{key}"] = v2
        # Diff is NaN if either side is missing — trees route natively.
        if v1 is not None and v2 is not None and not np.isnan(v1) and not np.isnan(v2):
            row[f"diff_{key}"] = v1 - v2
        else:
            row[f"diff_{key}"] = np.nan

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

    # --- Style matchup interactions (P1.4) ---
    # `style_clash_score` formula gated by config.USE_FIXED_STYLE_CLASH —
    # see compute_style_clash_score docstring. `style_distance_advantage`
    # is a separate reach × wrestling-gap interaction kept inline.
    row["style_clash_score"] = compute_style_clash_score(f1_style, f2_style)

    if f1_style and f2_style:
        reach_diff = row.get("reach_differential")
        wrestle_diff = (f1_style.get("td_rate") or 0) - (f2_style.get("td_rate") or 0)
        striker_indicator = ((f1_style.get("distance_pct") or 0) + (f2_style.get("distance_pct") or 0)) / 2
        if reach_diff is not None:
            row["style_distance_advantage"] = float(reach_diff * wrestle_diff * striker_indicator)
        else:
            row["style_distance_advantage"] = None
    else:
        row["style_distance_advantage"] = None

    # Flag: both fighters have enough history
    row["f1_has_history"] = 1 if f1_feats.get("num_fights", 0) >= min_fights else 0
    row["f2_has_history"] = 1 if f2_feats.get("num_fights", 0) >= min_fights else 0

    # --- Market features (sportsbook O/U odds, de-vigged) ---
    market_feats = compute_market_features(conn, fight_id)
    for key, val in market_feats.items():
        row[key] = val

    # --- Venue / commission features (temporal; NaN when sample thin) ---
    venue_feats = compute_venue_commission_features(conn, event_date, location)
    for key, val in venue_feats.items():
        row[key] = val

    # --- Fight context features (card position, main event, gender, etc.) ---
    # Gated off by default: ablation on 2026-04-22 found every subset of these
    # 7 features degraded size-weighted ECE or ROI under the composite kernel.
    # Tree already captures segment through weight_class_encoded / is_main_event
    # proxies, so explicit flags were redundant and added split-point noise.
    # See data/context_ablation_sweep.json for the measurement.
    if getattr(config, "USE_FIGHT_CONTEXT_FEATURES", False):
        context_feats = compute_fight_context_features(fight, event_name, fights_on_card)
        for key, val in context_feats.items():
            row[key] = val

    return row


def impute_with_weight_class_averages(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing features with time-aware weight-class averages.

    For each fight, missing features are filled with the weight-class mean
    computed from fights *strictly before* that fight's event_date
    (expanding window within weight class). The prior implementation used
    whole-df means, leaking future fight data into past rows (~45% of
    fights were affected). Market/cardio/venue features are kept NaN so
    tree models can route missingness natively.

    Note: rows are returned sorted by event_date ASC. Callers must not
    depend on the input row order.
    """
    exclude = {
        "fight_id", "event_date", "fighter1_id", "fighter2_id", "weight_class",
        "total_time_seconds", "finish_round", "method", "scheduled_rounds",
        "goes_to_decision", "over_1_5_rounds", "over_2_5_rounds", "over_3_5_rounds", "over_4_5_rounds",
        "f1_has_history", "f2_has_history",
    }
    nan_preserve = set(get_market_feature_columns())
    nan_preserve.update(get_cardio_diff_and_f1_f2_columns())
    nan_preserve.update(get_venue_commission_feature_columns())
    all_feature_cols = [
        c for c in df.columns if c not in exclude and c not in nan_preserve
    ]

    df = df.sort_values("event_date", kind="stable").reset_index(drop=True)

    def _prior_mean(s: pd.Series) -> pd.Series:
        # Expanding mean up to and including row, then shift(1) so the
        # current row is excluded from its own imputation.
        return s.expanding().mean().shift(1)

    for col in all_feature_cols:
        # Per-weight-class prior mean.
        wc_prior = df.groupby("weight_class", sort=False)[col].transform(_prior_mean)
        df[col] = df[col].fillna(wc_prior)
        # Global prior mean for rows where the weight-class prior is still
        # NaN (first fight in a weight class, or all prior rows NaN).
        global_prior = df[col].expanding().mean().shift(1)
        df[col] = df[col].fillna(global_prior)

    # Any remaining NaN (earliest rows with no prior data) → 0.
    df[all_feature_cols] = df[all_feature_cols].fillna(0)

    if "market_has_any_odds" in df.columns:
        df["market_has_any_odds"] = df["market_has_any_odds"].fillna(0).astype(int)
    if "market_line_count" in df.columns:
        df["market_line_count"] = df["market_line_count"].fillna(0).astype(int)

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
