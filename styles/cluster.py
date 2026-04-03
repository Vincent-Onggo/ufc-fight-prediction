"""Fighter style archetype clustering using K-Means/GMM."""

import json
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from rich.console import Console

from database.db import get_connection

console = Console()

# Default archetype labels (assigned after clustering based on centroid analysis)
DEFAULT_ARCHETYPE_LABELS = {
    0: "Pressure Boxer",
    1: "Counter Striker",
    2: "Volume Striker",
    3: "Wrestling-Heavy",
    4: "Grappler/Sub Artist",
    5: "Wrestler-Boxer",
    6: "Brawler/Finisher",
    7: "Point Fighter",
}


def compute_style_vector(
    conn: Any,
    fighter_id: str,
    before_date: str,
) -> Optional[dict[str, float]]:
    """Compute a fighter's style vector from their historical fight stats.

    Uses only fights before the specified date.

    Returns:
        Dict with normalized style features, or None if insufficient data.
    """
    rows = conn.execute(
        """SELECT fs.*, f.total_time_seconds FROM fight_stats fs
           JOIN fights f ON fs.fight_id = f.fight_id
           WHERE fs.fighter_id = ?
             AND f.event_date < ?""",
        (fighter_id, before_date),
    ).fetchall()

    if len(rows) < 3:
        return None

    rows = [dict(r) for r in rows]
    total_time_min = sum((r["total_time_seconds"] or 0) / 60.0 for r in rows)
    total_time_15min = total_time_min / 15.0 if total_time_min > 0 else 1.0
    n_fights = len(rows)

    # Striking
    total_sig_landed = sum(r["sig_strikes_landed"] or 0 for r in rows)
    total_sig_attempted = sum(r["sig_strikes_attempted"] or 0 for r in rows)

    striking_rate = total_sig_landed / total_time_min if total_time_min > 0 else 0
    striking_accuracy = total_sig_landed / total_sig_attempted if total_sig_attempted > 0 else 0

    # Target distribution
    total_head = sum(r.get("head_strikes_landed", 0) or 0 for r in rows)
    total_body = sum(r.get("body_strikes_landed", 0) or 0 for r in rows)
    total_leg = sum(r.get("leg_strikes_landed", 0) or 0 for r in rows)
    total_target = total_head + total_body + total_leg
    head_pct = total_head / total_target if total_target > 0 else 0.33
    body_pct = total_body / total_target if total_target > 0 else 0.33
    leg_pct = total_leg / total_target if total_target > 0 else 0.34

    # Range distribution
    total_distance = sum(r.get("distance_strikes_landed", 0) or 0 for r in rows)
    total_clinch = sum(r.get("clinch_strikes_landed", 0) or 0 for r in rows)
    total_ground = sum(r.get("ground_strikes_landed", 0) or 0 for r in rows)
    total_range = total_distance + total_clinch + total_ground
    distance_pct = total_distance / total_range if total_range > 0 else 0.5
    clinch_pct = total_clinch / total_range if total_range > 0 else 0.25
    ground_pct = total_ground / total_range if total_range > 0 else 0.25

    # Takedowns
    total_td_landed = sum(r["takedowns_landed"] or 0 for r in rows)
    total_td_attempted = sum(r["takedowns_attempted"] or 0 for r in rows)
    td_rate = total_td_attempted / total_time_15min if total_time_15min > 0 else 0
    td_accuracy = total_td_landed / total_td_attempted if total_td_attempted > 0 else 0

    # Submissions
    total_sub_att = sum(r["submission_attempts"] or 0 for r in rows)
    sub_rate = total_sub_att / total_time_15min if total_time_15min > 0 else 0

    # Control time
    total_ctrl = sum(r["control_time_seconds"] or 0 for r in rows)
    ctrl_per_fight = total_ctrl / n_fights

    # Knockdowns
    total_kd = sum(r["knockdowns"] or 0 for r in rows)
    kd_rate = total_kd / total_time_15min if total_time_15min > 0 else 0

    return {
        "striking_rate": striking_rate,
        "striking_accuracy": striking_accuracy,
        "head_pct": head_pct,
        "body_pct": body_pct,
        "leg_pct": leg_pct,
        "distance_pct": distance_pct,
        "clinch_pct": clinch_pct,
        "ground_pct": ground_pct,
        "td_rate": td_rate,
        "td_accuracy": td_accuracy,
        "sub_rate": sub_rate,
        "ctrl_per_fight": ctrl_per_fight,
        "kd_rate": kd_rate,
    }


def cluster_fighters(
    conn: Any,
    before_date: str,
    n_clusters: int = 6,
) -> dict[str, Any]:
    """Cluster all fighters into style archetypes using data before a given date.

    Returns:
        Dict with:
            - assignments: dict of fighter_id -> cluster_id
            - cluster_probs: dict of fighter_id -> list of probabilities
            - scaler: fitted StandardScaler
            - kmeans: fitted KMeans model
            - fighter_vectors: DataFrame of style vectors
    """
    # Get all fighters with enough data
    fighters = conn.execute(
        """SELECT DISTINCT fighter_id FROM fight_stats fs
           JOIN fights f ON fs.fight_id = f.fight_id
           WHERE f.event_date < ?""",
        (before_date,),
    ).fetchall()

    vectors = []
    fighter_ids = []
    for row in fighters:
        fid = row["fighter_id"]
        vec = compute_style_vector(conn, fid, before_date)
        if vec:
            vectors.append(vec)
            fighter_ids.append(fid)

    if len(vectors) < n_clusters:
        console.print(f"[yellow]Insufficient fighters ({len(vectors)}) for {n_clusters} clusters[/]")
        return {}

    df = pd.DataFrame(vectors)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df.values)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=20)
    labels = kmeans.fit_predict(X_scaled)

    # Compute soft assignments (distance-based probabilities)
    distances = kmeans.transform(X_scaled)
    # Convert distances to probabilities (inverse distance weighting)
    inv_dist = 1.0 / (distances + 1e-8)
    probs = inv_dist / inv_dist.sum(axis=1, keepdims=True)

    assignments = dict(zip(fighter_ids, labels.tolist()))
    cluster_probs = dict(zip(fighter_ids, probs.tolist()))

    # Store in database
    for fid, label, prob_vec, vec in zip(fighter_ids, labels, probs, vectors):
        conn.execute(
            """INSERT OR REPLACE INTO fighter_styles
               (fighter_id, as_of_date, cluster_id, cluster_label, style_vector, cluster_probs)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                fid,
                before_date,
                int(label),
                DEFAULT_ARCHETYPE_LABELS.get(int(label), f"Cluster {label}"),
                json.dumps(vec),
                json.dumps(prob_vec.tolist()),
            ),
        )
    conn.commit()

    console.print(f"Clustered {len(fighter_ids)} fighters into {n_clusters} archetypes")
    for i in range(n_clusters):
        count = sum(1 for l in labels if l == i)
        label_name = DEFAULT_ARCHETYPE_LABELS.get(i, f"Cluster {i}")
        console.print(f"  {label_name}: {count} fighters")

    return {
        "assignments": assignments,
        "cluster_probs": cluster_probs,
        "scaler": scaler,
        "kmeans": kmeans,
        "fighter_vectors": df,
        "fighter_ids": fighter_ids,
    }
