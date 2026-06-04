"""GMM soft-cluster style assignments for the moneyline model.

Walks every UFC fight in chronological order, maintaining a per-fighter
running aggregation of striking and grappling stats. At each fight, the
pre-fight ratios (strikes/min at distance, clinch, ground; TD rate;
TD success; sub rate; control time; KD rate; KD absorbed rate) are
snapshotted as that fighter's *pre-fight* style vector.

A GMM with K=6 components is fit *once* on a snapshot of every fighter's
state as of ``cluster_fit_cutoff`` (default 2022-01-01) — i.e. one row
per fighter who had ≥3 UFC fights before the cutoff. Soft cluster
assignments at inference time come from the GMM's ``predict_proba``
projection of each (fighter, fight) pre-fight vector.

Stance one-hot is included in the clustering input per spec.

Output schema (per (fighter, fight) row):
    fighter_id, fight_id, event_date,
    cluster_p_0 ... cluster_p_{K-1}
    plus the raw style features themselves (kept for downstream "specific
    feature" engineering — pace, southpaw, etc).
"""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from database.db import get_connection
from features.feature_config import EXCLUDED_METHODS


N_CLUSTERS = 6
MIN_FIGHTS_FOR_VEC = 3


# Style-vector columns (the GMM input).
_VEC_COLS = [
    "distance_strike_rate",     # distance strikes / min
    "clinch_strike_rate",       # clinch strikes / min
    "ground_strike_rate",       # ground strikes / min
    "td_attempt_rate_15",       # TD attempts / 15 min
    "td_success_rate",          # TDs landed / TDs attempted
    "td_def_rate",              # 1 - opp TD success against this fighter
    "sub_attempt_rate_15",
    "ctrl_per_15",              # control seconds / 15 min
    "kd_rate_15",               # knockdowns landed / 15 min
    "kd_absorbed_rate_15",      # KDs absorbed / 15 min
    "stance_orthodox",
    "stance_southpaw",
    "stance_switch",
]


@dataclass
class _RunningStats:
    """Per-fighter running totals advancing chronologically."""
    n_fights: int = 0
    total_min: float = 0.0
    total_min_15: float = 0.0
    distance_landed: int = 0
    clinch_landed: int = 0
    ground_landed: int = 0
    td_attempted: int = 0
    td_landed: int = 0
    opp_td_attempted: int = 0
    opp_td_landed: int = 0
    sub_attempted: int = 0
    ctrl_sec: int = 0
    kd_landed: int = 0
    kd_absorbed: int = 0


def _stance_onehot(stance: str | None) -> tuple[int, int, int]:
    s = (stance or "").lower()
    return (
        1 if s == "orthodox" else 0,
        1 if s == "southpaw" else 0,
        1 if s == "switch" else 0,
    )


def _vec_from_running(rs: _RunningStats, stance: str | None) -> dict[str, float] | None:
    """Compute a style vector from a running aggregation. None if too few fights."""
    if rs.n_fights < MIN_FIGHTS_FOR_VEC or rs.total_min <= 0:
        return None
    rate_per_min = lambda x: x / rs.total_min
    rate_per_15 = lambda x: x / rs.total_min_15 if rs.total_min_15 > 0 else 0.0
    td_succ = rs.td_landed / rs.td_attempted if rs.td_attempted > 0 else 0.0
    td_def = 1.0 - (rs.opp_td_landed / rs.opp_td_attempted) if rs.opp_td_attempted > 0 else 0.5
    sto, sts, stsw = _stance_onehot(stance)
    return {
        "distance_strike_rate": rate_per_min(rs.distance_landed),
        "clinch_strike_rate": rate_per_min(rs.clinch_landed),
        "ground_strike_rate": rate_per_min(rs.ground_landed),
        "td_attempt_rate_15": rate_per_15(rs.td_attempted),
        "td_success_rate": td_succ,
        "td_def_rate": td_def,
        "sub_attempt_rate_15": rate_per_15(rs.sub_attempted),
        "ctrl_per_15": rate_per_15(rs.ctrl_sec),
        "kd_rate_15": rate_per_15(rs.kd_landed),
        "kd_absorbed_rate_15": rate_per_15(rs.kd_absorbed),
        "stance_orthodox": sto,
        "stance_southpaw": sts,
        "stance_switch": stsw,
    }


def _load_fight_stats_index(conn) -> dict[tuple[str, str], dict]:
    """Index fight_stats rows by (fight_id, fighter_id) for the chronological walk."""
    rows = conn.execute(
        """SELECT fight_id, fighter_id,
                  knockdowns,
                  takedowns_landed, takedowns_attempted,
                  submission_attempts, control_time_seconds,
                  distance_strikes_landed, clinch_strikes_landed,
                  ground_strikes_landed
             FROM fight_stats"""
    ).fetchall()
    return {(r["fight_id"], r["fighter_id"]): dict(r) for r in rows}


def build_style_vectors(
    conn=None,
    cluster_fit_cutoff: str = "2022-01-01",
    n_clusters: int = N_CLUSTERS,
    random_state: int = 42,
) -> tuple[pd.DataFrame, GaussianMixture, StandardScaler, list[str]]:
    """Walk all fights chronologically and emit per-(fighter, fight) style vectors.

    Fits a GMM with ``n_clusters`` components on a snapshot of every
    fighter's running style vector as of ``cluster_fit_cutoff`` (one row
    per fighter with ≥3 UFC fights before the cutoff). The GMM is then
    used to project all per-(fighter, fight) vectors to soft cluster
    probabilities.

    Returns ``(features_df, gmm, scaler, vec_cols)`` where features_df has:
        fighter_id, fight_id, event_date,
        <_VEC_COLS columns> (raw style features, kept for downstream use),
        cluster_p_0 ... cluster_p_{K-1}
    """
    own = False
    if conn is None:
        conn = get_connection()
        own = True

    excluded_sql = ",".join(f"'{m}'" for m in EXCLUDED_METHODS)
    fights = conn.execute(
        f"""SELECT f.fight_id, f.event_date, f.fighter1_id, f.fighter2_id,
                   f.total_time_seconds,
                   fi1.stance AS stance1, fi2.stance AS stance2
              FROM fights f
              JOIN fighters fi1 ON f.fighter1_id = fi1.fighter_id
              JOIN fighters fi2 ON f.fighter2_id = fi2.fighter_id
             WHERE f.event_date IS NOT NULL
               AND COALESCE(f.method, '') NOT IN ({excluded_sql})
             ORDER BY f.event_date ASC, f.fight_id ASC"""
    ).fetchall()
    fights = [dict(f) for f in fights]
    fs_index = _load_fight_stats_index(conn)

    state: dict[str, _RunningStats] = defaultdict(_RunningStats)
    fighter_stance: dict[str, str | None] = {}
    rows: list[dict] = []
    snapshots_at_cutoff: list[dict] = []
    snapshots_taken: set[str] = set()

    for f in fights:
        date = f["event_date"]

        # If we're now past the cutoff and haven't snapshotted yet, do it
        # now using each fighter's *current pre-fight* state.
        if date >= cluster_fit_cutoff and not snapshots_taken:
            for fid, rs in state.items():
                vec = _vec_from_running(rs, fighter_stance.get(fid))
                if vec is None:
                    continue
                snapshots_at_cutoff.append({"fighter_id": fid, **vec})
            snapshots_taken.add("done")

        for self_id, opp_id, stance in (
            (f["fighter1_id"], f["fighter2_id"], f["stance1"]),
            (f["fighter2_id"], f["fighter1_id"], f["stance2"]),
        ):
            fighter_stance[self_id] = stance
            rs = state[self_id]
            vec = _vec_from_running(rs, stance)
            row: dict = {
                "fighter_id": self_id,
                "fight_id": f["fight_id"],
                "event_date": date,
            }
            if vec is None:
                # Pre-fight vec undefined (debutant or <3 fights) — store NaNs.
                for c in _VEC_COLS:
                    row[c] = np.nan
            else:
                for c in _VEC_COLS:
                    row[c] = vec[c]
            rows.append(row)

        # Apply post-fight updates for both fighters.
        ttsec = f.get("total_time_seconds") or 0
        ttmin = ttsec / 60.0
        for self_id, opp_id in ((f["fighter1_id"], f["fighter2_id"]),
                                (f["fighter2_id"], f["fighter1_id"])):
            self_st = fs_index.get((f["fight_id"], self_id))
            opp_st = fs_index.get((f["fight_id"], opp_id))
            if self_st is None:
                continue  # missing stats row — skip update
            rs = state[self_id]
            rs.n_fights += 1
            rs.total_min += ttmin
            rs.total_min_15 += ttmin / 15.0
            rs.distance_landed += self_st.get("distance_strikes_landed") or 0
            rs.clinch_landed += self_st.get("clinch_strikes_landed") or 0
            rs.ground_landed += self_st.get("ground_strikes_landed") or 0
            rs.td_attempted += self_st.get("takedowns_attempted") or 0
            rs.td_landed += self_st.get("takedowns_landed") or 0
            rs.sub_attempted += self_st.get("submission_attempts") or 0
            rs.ctrl_sec += self_st.get("control_time_seconds") or 0
            rs.kd_landed += self_st.get("knockdowns") or 0
            if opp_st is not None:
                rs.opp_td_attempted += opp_st.get("takedowns_attempted") or 0
                rs.opp_td_landed += opp_st.get("takedowns_landed") or 0
                rs.kd_absorbed += opp_st.get("knockdowns") or 0

    if own:
        conn.close()

    # If the dataset doesn't reach the cutoff date, snapshot what we have.
    if not snapshots_taken:
        for fid, rs in state.items():
            vec = _vec_from_running(rs, fighter_stance.get(fid))
            if vec is not None:
                snapshots_at_cutoff.append({"fighter_id": fid, **vec})

    # Fit GMM on the cutoff-time snapshot.
    snap_df = pd.DataFrame(snapshots_at_cutoff)
    if len(snap_df) < n_clusters * 2:
        raise RuntimeError(
            f"Not enough fighters with style vectors before cutoff "
            f"({len(snap_df)} fighters < {n_clusters * 2})"
        )
    X_fit = snap_df[_VEC_COLS].to_numpy(dtype=float)
    scaler = StandardScaler().fit(X_fit)
    Xs = scaler.transform(X_fit)
    gmm = GaussianMixture(
        n_components=n_clusters,
        covariance_type="full",
        random_state=random_state,
        n_init=5,
        reg_covar=1e-3,
    ).fit(Xs)

    # Project all (fighter, fight) vectors through the GMM.
    df = pd.DataFrame(rows)
    valid = df[_VEC_COLS].notna().all(axis=1)
    probs = np.full((len(df), n_clusters), np.nan)
    if valid.any():
        Xv = scaler.transform(df.loc[valid, _VEC_COLS].to_numpy(dtype=float))
        probs[valid.to_numpy()] = gmm.predict_proba(Xv)
    for k in range(n_clusters):
        df[f"cluster_p_{k}"] = probs[:, k]

    return df, gmm, scaler, _VEC_COLS
