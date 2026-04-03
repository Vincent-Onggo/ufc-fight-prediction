"""Duration-specific feature computation for individual fighters.

All functions take pre-fight data only (strict temporal filtering).
"""

import sqlite3
from datetime import datetime, date
from typing import Any, Optional

import numpy as np

import config
from features.feature_config import WEIGHT_CLASS_ENCODING, STANCE_ENCODING, STANCE_MATCHUP_ENCODING


def _recency_weighted_average(
    values: list[float], weights: Optional[list[float]] = None
) -> Optional[float]:
    """Compute recency-weighted average of the last N values (most recent first).

    If fewer values than weights, uses available values with renormalized weights.
    Returns None if no values.
    """
    if not values:
        return None
    weights = weights or config.RECENCY_WEIGHTS
    n = min(len(values), len(weights))
    vals = values[:n]
    ws = weights[:n]
    w_sum = sum(ws)
    if w_sum == 0:
        return None
    return sum(v * w / w_sum for v, w in zip(vals, ws))


def compute_fighter_features(
    conn: sqlite3.Connection,
    fighter_id: str,
    before_date: str,
) -> dict[str, Any]:
    """Compute all duration-related features for a fighter using only pre-fight data.

    Args:
        conn: Database connection.
        fighter_id: Fighter ID.
        before_date: ISO date string. Only fights before this date are used.

    Returns:
        Dict of feature_name -> value.
    """
    # Get fighter's prior fights
    fights = conn.execute(
        """SELECT f.*, fi.dob, fi.height_inches, fi.reach_inches, fi.stance
           FROM fights f
           JOIN fighters fi ON fi.fighter_id = ?
           WHERE (f.fighter1_id = ? OR f.fighter2_id = ?)
             AND f.event_date < ?
           ORDER BY f.event_date DESC""",
        (fighter_id, fighter_id, fighter_id, before_date),
    ).fetchall()

    features: dict[str, Any] = {}
    num_fights = len(fights)
    features["num_fights"] = num_fights

    if num_fights == 0:
        return _empty_fighter_features()

    fights = [dict(f) for f in fights]

    # --- Duration features ---
    durations = [f["total_time_seconds"] for f in fights if f["total_time_seconds"]]
    if durations:
        features["avg_fight_duration"] = np.mean(durations)
        features["median_fight_duration"] = np.median(durations)
        features["time_variance"] = np.std(durations)
    else:
        features["avg_fight_duration"] = None
        features["median_fight_duration"] = None
        features["time_variance"] = None

    # Recent form (recency-weighted duration of last N fights)
    recent_durations = durations[: len(config.RECENCY_WEIGHTS)]
    if recent_durations:
        weights = config.RECENCY_WEIGHTS[: len(recent_durations)]
        # Normalize weights
        w_sum = sum(weights)
        features["recent_form_duration"] = sum(
            d * w / w_sum for d, w in zip(recent_durations, weights)
        )
    else:
        features["recent_form_duration"] = None

    # --- Finish / Decision rates ---
    wins = [f for f in fights if f["winner_id"] == fighter_id]
    losses = [f for f in fights if f["winner_id"] and f["winner_id"] != fighter_id]

    def _method_match(method: str, pattern: str) -> bool:
        return pattern.lower() in (method or "").lower()

    # As winner
    num_wins = len(wins)
    ko_finishes = sum(1 for f in wins if _method_match(f["method"], "ko"))
    sub_finishes = sum(1 for f in wins if _method_match(f["method"], "sub"))
    decision_wins = sum(1 for f in wins if _method_match(f["method"], "dec"))

    features["finish_rate"] = (ko_finishes + sub_finishes) / num_fights if num_fights else 0
    features["ko_finish_rate"] = ko_finishes / num_fights if num_fights else 0
    features["sub_finish_rate"] = sub_finishes / num_fights if num_fights else 0

    # Decision rate (across all fights, not just wins)
    total_decisions = sum(1 for f in fights if _method_match(f["method"], "dec"))
    features["decision_rate"] = total_decisions / num_fights if num_fights else 0

    # Average round of finish (for fights that didn't go to decision)
    finish_rounds = [
        f["finish_round"] for f in fights
        if f["finish_round"] and not _method_match(f["method"], "dec")
    ]
    features["avg_finish_round"] = np.mean(finish_rounds) if finish_rounds else None

    # Early finish rate (R1 finishes)
    r1_finishes = sum(
        1 for f in fights
        if f["finish_round"] == 1 and not _method_match(f["method"], "dec")
    )
    features["early_finish_rate"] = r1_finishes / num_fights if num_fights else 0

    # --- Been finished rates (as loser) ---
    ko_losses = sum(1 for f in losses if _method_match(f["method"], "ko"))
    sub_losses = sum(1 for f in losses if _method_match(f["method"], "sub"))
    num_losses = len(losses)

    features["been_finished_rate"] = (ko_losses + sub_losses) / num_fights if num_fights else 0
    features["ko_loss_rate"] = ko_losses / num_fights if num_fights else 0
    features["sub_loss_rate"] = sub_losses / num_fights if num_fights else 0

    # --- Recency-weighted rate features ---
    # Per-fight binary sequences (most recent first, already sorted DESC)
    per_fight_finish = []
    per_fight_decision = []
    per_fight_ko_finish = []
    per_fight_sub_finish = []
    per_fight_been_finished = []
    per_fight_early_finish = []

    for f in fights:
        is_win = f["winner_id"] == fighter_id
        is_ko = _method_match(f["method"], "ko")
        is_sub = _method_match(f["method"], "sub")
        is_dec = _method_match(f["method"], "dec")
        is_loss = f["winner_id"] and f["winner_id"] != fighter_id

        per_fight_finish.append(1.0 if (is_win and (is_ko or is_sub)) else 0.0)
        per_fight_decision.append(1.0 if is_dec else 0.0)
        per_fight_ko_finish.append(1.0 if (is_win and is_ko) else 0.0)
        per_fight_sub_finish.append(1.0 if (is_win and is_sub) else 0.0)
        per_fight_been_finished.append(
            1.0 if (is_loss and (is_ko or is_sub)) else 0.0
        )
        per_fight_early_finish.append(
            1.0 if (f["finish_round"] == 1 and not is_dec) else 0.0
        )

    features["recent_finish_rate"] = _recency_weighted_average(per_fight_finish)
    features["recent_decision_rate"] = _recency_weighted_average(per_fight_decision)
    features["recent_ko_finish_rate"] = _recency_weighted_average(per_fight_ko_finish)
    features["recent_sub_finish_rate"] = _recency_weighted_average(per_fight_sub_finish)
    features["recent_been_finished_rate"] = _recency_weighted_average(per_fight_been_finished)
    features["recent_early_finish_rate"] = _recency_weighted_average(per_fight_early_finish)

    # --- Experience features ---
    five_round_fights = sum(1 for f in fights if f["scheduled_rounds"] == 5)
    features["five_round_experience"] = five_round_fights

    champ_rounds = sum(
        1 for f in fights
        if f["scheduled_rounds"] == 5 and f["finish_round"] and f["finish_round"] >= 4
    )
    features["championship_rounds_reached"] = champ_rounds

    # --- Time since last fight ---
    if fights:
        last_fight_date = fights[0]["event_date"]
        if last_fight_date:
            days_diff = (
                datetime.strptime(before_date, "%Y-%m-%d")
                - datetime.strptime(last_fight_date, "%Y-%m-%d")
            ).days
            features["days_since_last_fight"] = days_diff
        else:
            features["days_since_last_fight"] = None
    else:
        features["days_since_last_fight"] = None

    # --- Age ---
    dob = fights[0]["dob"] if fights else None
    if dob:
        try:
            fight_date = datetime.strptime(before_date, "%Y-%m-%d")
            birth_date = datetime.strptime(dob, "%Y-%m-%d")
            features["age"] = (fight_date - birth_date).days / 365.25
        except (ValueError, TypeError):
            features["age"] = None
    else:
        features["age"] = None

    # --- Striking / Grappling averages (from fight_stats) ---
    fight_ids = [f["fight_id"] for f in fights]
    if fight_ids:
        placeholders = ",".join("?" for _ in fight_ids)
        stats_rows = conn.execute(
            f"""SELECT fs.*, f.total_time_seconds FROM fight_stats fs
                JOIN fights f ON fs.fight_id = f.fight_id
                WHERE fs.fighter_id = ? AND fs.fight_id IN ({placeholders})""",
            [fighter_id] + fight_ids,
        ).fetchall()

        if stats_rows:
            stats_rows = [dict(r) for r in stats_rows]
            total_time_min = sum(
                (r["total_time_seconds"] or 0) / 60.0 for r in stats_rows
            )
            total_time_15min = total_time_min / 15.0 if total_time_min > 0 else 1

            total_sig_landed = sum(r["sig_strikes_landed"] or 0 for r in stats_rows)
            total_sig_attempted = sum(r["sig_strikes_attempted"] or 0 for r in stats_rows)
            total_td_landed = sum(r["takedowns_landed"] or 0 for r in stats_rows)
            total_td_attempted = sum(r["takedowns_attempted"] or 0 for r in stats_rows)
            total_sub_att = sum(r["submission_attempts"] or 0 for r in stats_rows)
            total_ctrl = sum(r["control_time_seconds"] or 0 for r in stats_rows)

            features["sig_strikes_per_min"] = (
                total_sig_landed / total_time_min if total_time_min > 0 else 0
            )
            features["sig_strike_accuracy"] = (
                total_sig_landed / total_sig_attempted
                if total_sig_attempted > 0 else 0
            )
            features["takedowns_per_15min"] = (
                total_td_landed / total_time_15min if total_time_15min > 0 else 0
            )
            features["takedown_accuracy"] = (
                total_td_landed / total_td_attempted
                if total_td_attempted > 0 else 0
            )
            features["sub_attempts_per_15min"] = (
                total_sub_att / total_time_15min if total_time_15min > 0 else 0
            )
            features["control_time_per_fight"] = total_ctrl / len(stats_rows)

            # Absorbed strikes (opponent's sig strikes landed on this fighter)
            # Need to query opponent stats
            absorbed = _compute_absorbed_per_min(conn, fighter_id, fight_ids, total_time_min)
            features["absorbed_per_min"] = absorbed

            # Takedown defense
            opp_td = _compute_opponent_takedowns(conn, fighter_id, fight_ids)
            if opp_td["attempted"] > 0:
                features["takedown_defense"] = 1.0 - (opp_td["landed"] / opp_td["attempted"])
            else:
                features["takedown_defense"] = 1.0

            # --- Recency-weighted striking/grappling (per-fight rates) ---
            # Build per-fight stat lookup: fight_id -> stats row
            stats_by_fight = {r["fight_id"]: r for r in stats_rows}
            # Also need per-fight opponent stats for absorbed/td defense
            opp_stats_by_fight = _compute_per_fight_opponent_stats(
                conn, fighter_id, fight_ids
            )

            per_fight_sspm = []
            per_fight_accuracy = []
            per_fight_tdp15 = []
            per_fight_td_acc = []
            per_fight_td_def = []
            per_fight_absorbed = []

            for f in fights:
                fid = f["fight_id"]
                s = stats_by_fight.get(fid)
                time_sec = f["total_time_seconds"] or 0
                time_min = time_sec / 60.0

                if s and time_min > 0:
                    per_fight_sspm.append(
                        (s["sig_strikes_landed"] or 0) / time_min
                    )
                    if (s["sig_strikes_attempted"] or 0) > 0:
                        per_fight_accuracy.append(
                            (s["sig_strikes_landed"] or 0) / s["sig_strikes_attempted"]
                        )
                    per_fight_tdp15.append(
                        (s["takedowns_landed"] or 0) / (time_min / 15.0) if time_min > 0 else 0
                    )
                    if (s["takedowns_attempted"] or 0) > 0:
                        per_fight_td_acc.append(
                            (s["takedowns_landed"] or 0) / s["takedowns_attempted"]
                        )

                opp = opp_stats_by_fight.get(fid)
                if opp and time_min > 0:
                    per_fight_absorbed.append(
                        (opp["sig_strikes_landed"] or 0) / time_min
                    )
                    if (opp["takedowns_attempted"] or 0) > 0:
                        per_fight_td_def.append(
                            1.0 - (opp["takedowns_landed"] or 0) / opp["takedowns_attempted"]
                        )

            features["recent_sig_strikes_per_min"] = _recency_weighted_average(per_fight_sspm)
            features["recent_sig_strike_accuracy"] = _recency_weighted_average(per_fight_accuracy)
            features["recent_takedowns_per_15min"] = _recency_weighted_average(per_fight_tdp15)
            features["recent_takedown_accuracy"] = _recency_weighted_average(per_fight_td_acc)
            features["recent_takedown_defense"] = _recency_weighted_average(per_fight_td_def)
            features["recent_absorbed_per_min"] = _recency_weighted_average(per_fight_absorbed)
        else:
            _fill_striking_defaults(features)
            _fill_recent_striking_defaults(features)
    else:
        _fill_striking_defaults(features)
        _fill_recent_striking_defaults(features)

    return features


def _compute_absorbed_per_min(
    conn: sqlite3.Connection,
    fighter_id: str,
    fight_ids: list[str],
    total_time_min: float,
) -> float:
    """Compute sig strikes absorbed per minute (opponent's strikes landed on this fighter)."""
    if not fight_ids or total_time_min <= 0:
        return 0.0

    placeholders = ",".join("?" for _ in fight_ids)
    rows = conn.execute(
        f"""SELECT SUM(sig_strikes_landed) as total
            FROM fight_stats
            WHERE fight_id IN ({placeholders}) AND fighter_id != ?""",
        fight_ids + [fighter_id],
    ).fetchone()
    total = rows["total"] if rows and rows["total"] else 0
    return total / total_time_min


def _compute_opponent_takedowns(
    conn: sqlite3.Connection,
    fighter_id: str,
    fight_ids: list[str],
) -> dict[str, int]:
    """Compute total takedowns attempted/landed by opponents against this fighter."""
    if not fight_ids:
        return {"landed": 0, "attempted": 0}

    placeholders = ",".join("?" for _ in fight_ids)
    rows = conn.execute(
        f"""SELECT SUM(takedowns_landed) as landed, SUM(takedowns_attempted) as attempted
            FROM fight_stats
            WHERE fight_id IN ({placeholders}) AND fighter_id != ?""",
        fight_ids + [fighter_id],
    ).fetchone()
    return {
        "landed": rows["landed"] or 0 if rows else 0,
        "attempted": rows["attempted"] or 0 if rows else 0,
    }


def _compute_per_fight_opponent_stats(
    conn: sqlite3.Connection,
    fighter_id: str,
    fight_ids: list[str],
) -> dict[str, dict]:
    """Get per-fight opponent stats for recency-weighted absorbed/td defense."""
    if not fight_ids:
        return {}
    placeholders = ",".join("?" for _ in fight_ids)
    rows = conn.execute(
        f"""SELECT fight_id, sig_strikes_landed, takedowns_landed, takedowns_attempted
            FROM fight_stats
            WHERE fight_id IN ({placeholders}) AND fighter_id != ?""",
        fight_ids + [fighter_id],
    ).fetchall()
    return {r["fight_id"]: dict(r) for r in rows}


def _fill_striking_defaults(features: dict) -> None:
    """Fill striking/grappling features with None."""
    for key in (
        "sig_strikes_per_min", "sig_strike_accuracy",
        "takedowns_per_15min", "takedown_accuracy", "takedown_defense",
        "sub_attempts_per_15min", "control_time_per_fight", "absorbed_per_min",
    ):
        features[key] = None


def _fill_recent_striking_defaults(features: dict) -> None:
    """Fill recency-weighted striking/grappling features with None."""
    for key in (
        "recent_sig_strikes_per_min", "recent_sig_strike_accuracy",
        "recent_takedowns_per_15min", "recent_takedown_accuracy",
        "recent_takedown_defense", "recent_absorbed_per_min",
    ):
        features[key] = None


def _empty_fighter_features() -> dict[str, Any]:
    """Return all-None features for a fighter with no prior fights."""
    return {
        "num_fights": 0,
        "avg_fight_duration": None,
        "median_fight_duration": None,
        "time_variance": None,
        "recent_form_duration": None,
        "finish_rate": None,
        "ko_finish_rate": None,
        "sub_finish_rate": None,
        "decision_rate": None,
        "avg_finish_round": None,
        "early_finish_rate": None,
        "been_finished_rate": None,
        "ko_loss_rate": None,
        "sub_loss_rate": None,
        # Recency-weighted rates
        "recent_finish_rate": None,
        "recent_decision_rate": None,
        "recent_ko_finish_rate": None,
        "recent_sub_finish_rate": None,
        "recent_been_finished_rate": None,
        "recent_early_finish_rate": None,
        "five_round_experience": 0,
        "championship_rounds_reached": 0,
        "days_since_last_fight": None,
        "age": None,
        "sig_strikes_per_min": None,
        "sig_strike_accuracy": None,
        "takedowns_per_15min": None,
        "takedown_accuracy": None,
        "takedown_defense": None,
        "sub_attempts_per_15min": None,
        "control_time_per_fight": None,
        "absorbed_per_min": None,
        # Recency-weighted striking/grappling
        "recent_sig_strikes_per_min": None,
        "recent_sig_strike_accuracy": None,
        "recent_takedowns_per_15min": None,
        "recent_takedown_accuracy": None,
        "recent_takedown_defense": None,
        "recent_absorbed_per_min": None,
    }


# ---------------------------------------------------------------------------
# Fight-level features
# ---------------------------------------------------------------------------

def compute_fight_level_features(
    conn: sqlite3.Connection,
    fight: dict[str, Any],
    f1_features: dict[str, Any],
    f2_features: dict[str, Any],
) -> dict[str, Any]:
    """Compute fight-level features from two fighters' individual features.

    Args:
        conn: Database connection.
        fight: Fight dict from the database.
        f1_features: Fighter 1's computed features.
        f2_features: Fighter 2's computed features.

    Returns:
        Dict of fight-level feature_name -> value.
    """
    features: dict[str, Any] = {}

    # --- Combined rates ---
    f1_fr = f1_features.get("finish_rate")
    f2_fr = f2_features.get("finish_rate")
    if f1_fr is not None and f2_fr is not None:
        features["combined_finish_rate"] = (f1_fr + f2_fr) / 2
    else:
        features["combined_finish_rate"] = f1_fr or f2_fr

    f1_dr = f1_features.get("decision_rate")
    f2_dr = f2_features.get("decision_rate")
    if f1_dr is not None and f2_dr is not None:
        features["combined_decision_rate"] = (f1_dr + f2_dr) / 2
    else:
        features["combined_decision_rate"] = f1_dr or f2_dr

    if f1_fr is not None and f2_fr is not None:
        features["finish_rate_differential"] = abs(f1_fr - f2_fr)
    else:
        features["finish_rate_differential"] = None

    f1_bf = f1_features.get("been_finished_rate")
    f2_bf = f2_features.get("been_finished_rate")
    if f1_bf is not None and f2_bf is not None:
        features["combined_been_finished_rate"] = (f1_bf + f2_bf) / 2
    else:
        features["combined_been_finished_rate"] = f1_bf or f2_bf

    # --- Combined recency rates ---
    f1_rfr = f1_features.get("recent_finish_rate")
    f2_rfr = f2_features.get("recent_finish_rate")
    if f1_rfr is not None and f2_rfr is not None:
        features["combined_recent_finish_rate"] = (f1_rfr + f2_rfr) / 2
    else:
        features["combined_recent_finish_rate"] = f1_rfr or f2_rfr

    f1_rdr = f1_features.get("recent_decision_rate")
    f2_rdr = f2_features.get("recent_decision_rate")
    if f1_rdr is not None and f2_rdr is not None:
        features["combined_recent_decision_rate"] = (f1_rdr + f2_rdr) / 2
    else:
        features["combined_recent_decision_rate"] = f1_rdr or f2_rdr

    # --- Structural features ---
    features["scheduled_rounds"] = fight.get("scheduled_rounds", 3)
    features["is_title_fight"] = fight.get("is_title_fight", 0)
    features["is_main_event"] = fight.get("is_main_event", 0)

    # Weight class
    wc = fight.get("weight_class", "")
    features["weight_class_encoded"] = WEIGHT_CLASS_ENCODING.get(wc)
    if features["weight_class_encoded"] is None:
        # Try fuzzy match
        wc_lower = wc.lower()
        for wc_name, wc_val in WEIGHT_CLASS_ENCODING.items():
            if wc_name.lower() in wc_lower or wc_lower in wc_name.lower():
                features["weight_class_encoded"] = wc_val
                break

    # Reach differential
    f1_info = conn.execute(
        "SELECT reach_inches, stance FROM fighters WHERE fighter_id = ?",
        (fight["fighter1_id"],),
    ).fetchone()
    f2_info = conn.execute(
        "SELECT reach_inches, stance FROM fighters WHERE fighter_id = ?",
        (fight["fighter2_id"],),
    ).fetchone()

    f1_reach = f1_info["reach_inches"] if f1_info else None
    f2_reach = f2_info["reach_inches"] if f2_info else None
    if f1_reach and f2_reach:
        features["reach_differential"] = abs(f1_reach - f2_reach)
    else:
        features["reach_differential"] = None

    # Stance matchup
    f1_stance = f1_info["stance"] if f1_info else None
    f2_stance = f2_info["stance"] if f2_info else None
    if f1_stance and f2_stance:
        features["stance_matchup"] = STANCE_MATCHUP_ENCODING.get(
            (f1_stance, f2_stance), 0
        )
    else:
        features["stance_matchup"] = None

    # Age
    f1_age = f1_features.get("age")
    f2_age = f2_features.get("age")
    if f1_age is not None and f2_age is not None:
        features["age_differential"] = abs(f1_age - f2_age)
        features["avg_age"] = (f1_age + f2_age) / 2
    else:
        features["age_differential"] = None
        features["avg_age"] = f1_age or f2_age

    # --- Cage size feature ---
    # UFC APEX (25ft cage) vs standard arenas (30ft cage)
    # APEX = UFC Fight Night events in Las Vegas from June 2020 onward
    event_id = fight.get("event_id")
    is_small_cage = 0
    if event_id:
        event_row = conn.execute(
            "SELECT name, location, date FROM events WHERE event_id = ?",
            (event_id,),
        ).fetchone()
        if event_row:
            ev_name = event_row["name"] or ""
            ev_location = event_row["location"] or ""
            ev_date = event_row["date"] or ""
            if (
                "Las Vegas" in ev_location
                and ev_date >= "2020-06-01"
                and "UFC Fight Night" in ev_name
            ):
                is_small_cage = 1
    features["is_small_cage"] = is_small_cage

    # --- Referee features ---
    referee_id = fight.get("referee_id")
    event_date = fight.get("event_date", "")
    if referee_id and event_date:
        from database.db import get_referee_stats_before
        ref_stats = get_referee_stats_before(conn, referee_id, event_date)
        features["referee_avg_duration"] = ref_stats.get("avg_duration")
        features["referee_early_stoppage_rate"] = ref_stats.get("early_stoppage_rate")
        features["referee_decision_rate"] = ref_stats.get("decision_rate")
        features["referee_total_fights"] = ref_stats.get("total_fights", 0)
    else:
        features["referee_avg_duration"] = None
        features["referee_early_stoppage_rate"] = None
        features["referee_decision_rate"] = None
        features["referee_total_fights"] = 0

    return features
