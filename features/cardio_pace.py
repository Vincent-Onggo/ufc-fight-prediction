"""Per-fighter cardio / pace features derived from ``round_stats``.

The market underweights granular pace signals — closing lines are anchored
to average-duration-style priors and don't fully price in a fighter whose
output collapses in round 3. These features compute, for each fighter at
each fight, aggregates of round-level output across their *prior* fights
only (strict temporal filtering).

All features are namespaced ``cardio_*``. NaN is preserved whenever the
underlying observation doesn't exist (fighter never reached R3, etc.)
rather than being mean-filled — XGBoost/LightGBM handle missing values
natively, and "no data" is genuinely informative here.
"""

import sqlite3
from typing import Any

import numpy as np

from features.feature_config import EXCLUDED_METHODS_SQL


CARDIO_FEATURE_COLUMNS = [
    "cardio_ssl_pm_r1r2",
    "cardio_ssl_pm_r3plus",
    "cardio_pace_decay_ratio",
    "cardio_td_attempts_per_round",
    "cardio_pct_reached_r3",
    "cardio_pct_reached_champ_rounds",
    "cardio_score",
    "cardio_has_late_round_data",
]


def compute_cardio_pace_features(
    conn: sqlite3.Connection, fighter_id: str, before_date: str
) -> dict[str, Any]:
    """Return cardio/pace features for ``fighter_id`` as of ``before_date``.

    Pulls round-level stats from every prior (non-NC/DQ) fight and
    computes output metrics split by rounds 1-2 vs 3+.
    """
    rows = conn.execute(
        f"""SELECT rs.fight_id, rs.round_num,
                   rs.sig_strikes_landed, rs.sig_strikes_attempted,
                   rs.takedowns_attempted,
                   f.finish_round, f.total_time_seconds, f.method
             FROM round_stats rs
             JOIN fights f ON f.fight_id = rs.fight_id
            WHERE rs.fighter_id = ?
              AND f.event_date < ?
              AND (f.fighter1_id = ? OR f.fighter2_id = ?)
              AND {EXCLUDED_METHODS_SQL}""",
        (fighter_id, before_date, fighter_id, fighter_id),
    ).fetchall()

    if not rows:
        return _empty_cardio_features()

    rows = [dict(r) for r in rows]
    fight_ids = {r["fight_id"] for r in rows}

    # Round-level aggregates
    ssl_early, ssl_late = 0, 0
    sec_early, sec_late = 0, 0
    td_att_total, rounds_total = 0, 0

    # Per-fight max-round to determine "reached R3", "reached champ rounds"
    per_fight_max_round: dict[str, int] = {}
    for r in rows:
        fid = r["fight_id"]
        per_fight_max_round[fid] = max(per_fight_max_round.get(fid, 0), r["round_num"])

        # Round duration: full 5min except the final (finish) round which may be partial
        rn = r["round_num"]
        ssl = r["sig_strikes_landed"] or 0
        td_att = r["takedowns_attempted"] or 0
        td_att_total += td_att
        rounds_total += 1

        # Determine this round's duration. If the fight ended in this round,
        # use finish_round + remaining time math; else full 300 seconds.
        if r.get("finish_round") and rn == r["finish_round"]:
            total_time = r.get("total_time_seconds") or 0
            dur_sec = max(0, total_time - 300 * (rn - 1))
            dur_sec = dur_sec if dur_sec > 0 else 300
        else:
            dur_sec = 300

        if rn <= 2:
            ssl_early += ssl
            sec_early += dur_sec
        else:
            ssl_late += ssl
            sec_late += dur_sec

    num_prior_fights = len(fight_ids)
    reached_r3 = sum(1 for m in per_fight_max_round.values() if m >= 3)
    reached_champ = sum(1 for m in per_fight_max_round.values() if m >= 4)

    feats: dict[str, Any] = {}
    feats["cardio_pct_reached_r3"] = reached_r3 / num_prior_fights
    feats["cardio_pct_reached_champ_rounds"] = reached_champ / num_prior_fights
    feats["cardio_has_late_round_data"] = 1 if reached_r3 > 0 else 0

    feats["cardio_td_attempts_per_round"] = (
        td_att_total / rounds_total if rounds_total else np.nan
    )
    feats["cardio_ssl_pm_r1r2"] = (
        (ssl_early / sec_early) * 60 if sec_early > 0 else np.nan
    )

    # Late-round signals are NaN when the fighter never reached R3 — this
    # is informative, not a gap to mean-fill.
    if sec_late > 0:
        ssl_pm_late = (ssl_late / sec_late) * 60
        feats["cardio_ssl_pm_r3plus"] = ssl_pm_late
        if feats["cardio_ssl_pm_r1r2"] and feats["cardio_ssl_pm_r1r2"] > 0:
            feats["cardio_pace_decay_ratio"] = ssl_pm_late / feats["cardio_ssl_pm_r1r2"]
        else:
            feats["cardio_pace_decay_ratio"] = np.nan
    else:
        feats["cardio_ssl_pm_r3plus"] = np.nan
        feats["cardio_pace_decay_ratio"] = np.nan

    # Composite cardio score: higher = better late-round durability, in
    # [0, 1] roughly. NaN propagates if no late-round data exists.
    if not np.isnan(feats["cardio_pace_decay_ratio"]):
        # Anchor so decay_ratio=1.0 maps to 0.5 (even pace), 1.3 maps to ~0.8
        # (pace increased in later rounds), 0.5 maps to ~0.2 (collapsed).
        score = 1 / (1 + np.exp(-3 * (feats["cardio_pace_decay_ratio"] - 1)))
        feats["cardio_score"] = float(score)
    else:
        feats["cardio_score"] = np.nan

    return feats


def _empty_cardio_features() -> dict[str, Any]:
    """Fighter has no prior round_stats — emit NaNs so trees route via
    the missing-value branch rather than training on fabricated zeros."""
    return {c: np.nan for c in CARDIO_FEATURE_COLUMNS}


def get_cardio_feature_columns() -> list[str]:
    """Return the list of cardio/pace feature names for NaN-preserve handling."""
    return list(CARDIO_FEATURE_COLUMNS)


def get_cardio_diff_and_f1_f2_columns() -> list[str]:
    """All columns that land in the feature matrix for cardio features.

    Used by the imputer's NaN-preserve exemption list.
    """
    cols = []
    for c in CARDIO_FEATURE_COLUMNS:
        cols.extend([f"f1_{c}", f"f2_{c}", f"diff_{c}"])
    return cols
