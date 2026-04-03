"""Archetype definitions and fighter assignment utilities."""

import json
from typing import Any, Optional

from database.db import get_connection


def get_fighter_archetype(
    conn: Any,
    fighter_id: str,
    as_of_date: str,
) -> Optional[dict[str, Any]]:
    """Get a fighter's archetype assignment as of a given date.

    Returns dict with cluster_id, cluster_label, style_vector, cluster_probs.
    """
    row = conn.execute(
        """SELECT * FROM fighter_styles
           WHERE fighter_id = ? AND as_of_date <= ?
           ORDER BY as_of_date DESC LIMIT 1""",
        (fighter_id, as_of_date),
    ).fetchone()

    if not row:
        return None

    return {
        "cluster_id": row["cluster_id"],
        "cluster_label": row["cluster_label"],
        "style_vector": json.loads(row["style_vector"]) if row["style_vector"] else {},
        "cluster_probs": json.loads(row["cluster_probs"]) if row["cluster_probs"] else [],
    }


def get_matchup_archetype_label(
    conn: Any,
    fighter1_id: str,
    fighter2_id: str,
    as_of_date: str,
) -> str:
    """Get a human-readable matchup label like 'Pressure Boxer vs Counter Striker'."""
    a1 = get_fighter_archetype(conn, fighter1_id, as_of_date)
    a2 = get_fighter_archetype(conn, fighter2_id, as_of_date)

    label1 = a1["cluster_label"] if a1 else "Unknown"
    label2 = a2["cluster_label"] if a2 else "Unknown"

    return f"{label1} vs {label2}"
