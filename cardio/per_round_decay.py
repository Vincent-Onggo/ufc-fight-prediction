"""Per-round performance decay curve computation."""

from typing import Any, Optional

import numpy as np

from database.db import get_connection


def compute_round_decay_curves(
    conn: Any,
    fighter_id: str,
    before_date: str,
) -> Optional[dict[str, Any]]:
    """Compute per-round performance decay curves for a fighter.

    Analyzes how a fighter's output changes across rounds using their
    historical per-round data.

    Returns:
        Dict with:
            - striking_per_round: list of avg sig strikes per min per round
            - accuracy_per_round: list of sig strike accuracy per round
            - td_per_round: list of avg takedowns per round
            - absorbed_per_round: list of avg absorbed strikes per min per round
            - striking_decay_rate: ratio of R3 output to R1 output
            - accuracy_decay_rate: ratio of R3 accuracy to R1 accuracy
            - absorption_spike: ratio of R3 absorbed to R1 absorbed
        Or None if insufficient data.
    """
    # Get round stats from fights before the date
    rows = conn.execute(
        """SELECT rs.*, f.total_time_seconds, f.finish_round
           FROM round_stats rs
           JOIN fights f ON rs.fight_id = f.fight_id
           WHERE rs.fighter_id = ?
             AND f.event_date < ?
           ORDER BY f.event_date DESC, rs.round_num ASC""",
        (fighter_id, before_date),
    ).fetchall()

    if len(rows) < 6:  # Need at least a couple multi-round fights
        return None

    rows = [dict(r) for r in rows]

    # Group by round number
    round_data: dict[int, list[dict]] = {}
    for r in rows:
        rn = r["round_num"]
        if rn not in round_data:
            round_data[rn] = []
        round_data[rn].append(r)

    # Need at least R1 and R2 data
    if 1 not in round_data or 2 not in round_data:
        return None

    # Compute per-round averages (normalize to per-minute using 5 min rounds)
    result: dict[str, Any] = {}
    striking_by_round = []
    accuracy_by_round = []
    absorbed_by_round = []
    td_by_round = []

    for rn in sorted(round_data.keys()):
        if rn > 5:
            break
        rd = round_data[rn]
        n = len(rd)

        avg_sig = sum(r["sig_strikes_landed"] or 0 for r in rd) / n / 5.0  # per min
        avg_attempted = sum(r["sig_strikes_attempted"] or 0 for r in rd) / n
        avg_landed = sum(r["sig_strikes_landed"] or 0 for r in rd) / n
        accuracy = avg_landed / avg_attempted if avg_attempted > 0 else 0

        avg_td = sum(r["takedowns_landed"] or 0 for r in rd) / n

        striking_by_round.append(avg_sig)
        accuracy_by_round.append(accuracy)
        td_by_round.append(avg_td)

    # Compute absorption (opponent strikes) per round — requires cross-referencing
    # For simplicity, use the fighter's own absorbed strikes from round_stats of opponents
    for rn in sorted(round_data.keys()):
        if rn > 5:
            break
        # Get opponent stats for the same fights/rounds
        fight_ids = list(set(r["fight_id"] for r in round_data[rn]))
        if fight_ids:
            placeholders = ",".join("?" for _ in fight_ids)
            opp_rows = conn.execute(
                f"""SELECT sig_strikes_landed FROM round_stats
                    WHERE fight_id IN ({placeholders})
                      AND fighter_id != ? AND round_num = ?""",
                fight_ids + [fighter_id, rn],
            ).fetchall()
            if opp_rows:
                avg_absorbed = sum(r["sig_strikes_landed"] or 0 for r in opp_rows) / len(opp_rows) / 5.0
            else:
                avg_absorbed = 0
        else:
            avg_absorbed = 0
        absorbed_by_round.append(avg_absorbed)

    result["striking_per_round"] = striking_by_round
    result["accuracy_per_round"] = accuracy_by_round
    result["td_per_round"] = td_by_round
    result["absorbed_per_round"] = absorbed_by_round

    # Decay rates (R3 vs R1 where available)
    if len(striking_by_round) >= 3 and striking_by_round[0] > 0:
        result["striking_decay_rate"] = striking_by_round[2] / striking_by_round[0]
    elif len(striking_by_round) >= 2 and striking_by_round[0] > 0:
        result["striking_decay_rate"] = striking_by_round[1] / striking_by_round[0]
    else:
        result["striking_decay_rate"] = 1.0

    if len(accuracy_by_round) >= 3 and accuracy_by_round[0] > 0:
        result["accuracy_decay_rate"] = accuracy_by_round[2] / accuracy_by_round[0]
    elif len(accuracy_by_round) >= 2 and accuracy_by_round[0] > 0:
        result["accuracy_decay_rate"] = accuracy_by_round[1] / accuracy_by_round[0]
    else:
        result["accuracy_decay_rate"] = 1.0

    if len(absorbed_by_round) >= 3 and absorbed_by_round[0] > 0:
        result["absorption_spike"] = absorbed_by_round[2] / absorbed_by_round[0]
    else:
        result["absorption_spike"] = 1.0

    return result
