"""Elo ratings for UFC fighters with strict temporal ordering.

Walks every fight in chronological order maintaining a running Elo per
fighter. Exposes the *pre-fight* Elo of both fighters at the moment a
given fight took place, plus a lookup for a fighter's most recent Elo
as of any date. Used by `features/duration_features.py` to compute
opponent-quality features (e.g. "did this fighter finish *good* opponents
or just lower-tier ones").

K-factor varies by method: finishes carry more rating change than
decisions, since a finish is a stronger signal of dominance.
NC/DQ/Overturned are skipped entirely (consistent with the rest of the
feature pipeline — see `features.feature_config.EXCLUDED_METHODS`).
"""

import bisect
import os
import sqlite3
from dataclasses import dataclass, field

import config
from features.feature_config import EXCLUDED_METHODS

INITIAL_ELO = 1500.0
K_FINISH = 40.0
K_DECISION = 24.0
K_OTHER = 28.0  # rare methods (e.g. doctor stoppage that isn't NC)


@dataclass
class EloTable:
    """Container for pre-fight Elo lookups.

    `opp_pre_elo[(fighter_id, fight_id)]` → opponent's Elo immediately
    before that fight (i.e. the value the model would have known at
    fight time). Symmetric: both directions are stored.

    `history[fighter_id]` → (sorted dates list, post-fight elo list).
    Used by `current_elo` to find a fighter's Elo as of an arbitrary
    date via binary search.
    """

    opp_pre_elo: dict = field(default_factory=dict)
    history: dict = field(default_factory=dict)

    def current_elo(self, fighter_id: str, before_date: str) -> float | None:
        """Fighter's most recent post-fight Elo strictly before `before_date`.

        Returns None for a fighter with no qualifying prior fights — the
        caller can decide whether to substitute INITIAL_ELO or leave it
        missing for the tree to route.
        """
        h = self.history.get(fighter_id)
        if not h:
            return None
        dates, elos = h
        idx = bisect.bisect_left(dates, before_date)
        if idx == 0:
            return None
        return elos[idx - 1]


def _k_for_method(method: str | None) -> float:
    m = (method or "").lower()
    if "ko" in m or "sub" in m:
        return K_FINISH
    if "dec" in m:
        return K_DECISION
    return K_OTHER


def build_elo_table(conn: sqlite3.Connection) -> EloTable:
    """Walk all fights in chronological order, return pre-fight Elo lookups.

    Excludes NC/DQ/Overturned fights from the rating update *and* from
    the opponent-pre-elo table — those outcomes don't update Elo and
    shouldn't appear in opponent-quality aggregates.
    """
    excluded_sql = ",".join(f"'{m}'" for m in EXCLUDED_METHODS)
    rows = conn.execute(
        f"""SELECT fight_id, fighter1_id, fighter2_id, winner_id,
                   method, event_date
            FROM fights
            WHERE event_date IS NOT NULL
              AND COALESCE(method, '') NOT IN ({excluded_sql})
            ORDER BY event_date ASC, fight_id ASC"""
    ).fetchall()

    elos: dict[str, float] = {}
    history_dates: dict[str, list[str]] = {}
    history_elos: dict[str, list[float]] = {}
    opp_pre_elo: dict[tuple[str, str], float] = {}

    for r in rows:
        fid = r["fight_id"]
        f1 = r["fighter1_id"]
        f2 = r["fighter2_id"]
        winner = r["winner_id"]
        method = r["method"]
        date = r["event_date"]

        e1 = elos.get(f1, INITIAL_ELO)
        e2 = elos.get(f2, INITIAL_ELO)

        # Snapshot opponent pre-fight Elo (the lookup the model needs).
        opp_pre_elo[(f1, fid)] = e2
        opp_pre_elo[(f2, fid)] = e1

        k = _k_for_method(method)
        expected1 = 1.0 / (1.0 + 10 ** ((e2 - e1) / 400.0))
        expected2 = 1.0 - expected1

        if winner == f1:
            s1, s2 = 1.0, 0.0
        elif winner == f2:
            s1, s2 = 0.0, 1.0
        else:
            # Draw or missing winner: half score each.
            s1, s2 = 0.5, 0.5

        new1 = e1 + k * (s1 - expected1)
        new2 = e2 + k * (s2 - expected2)
        elos[f1] = new1
        elos[f2] = new2

        # Append (date, post_elo) to each fighter's history. Fights are
        # already iterated in date order, so dates list is sorted.
        history_dates.setdefault(f1, []).append(date)
        history_elos.setdefault(f1, []).append(new1)
        history_dates.setdefault(f2, []).append(date)
        history_elos.setdefault(f2, []).append(new2)

    history = {
        fid: (history_dates[fid], history_elos[fid]) for fid in history_dates
    }
    return EloTable(opp_pre_elo=opp_pre_elo, history=history)


# --- Module-level cache for predict-time / dashboard use ---
# Keyed by DB path mtime so an updated DB rebuilds automatically.

_CACHE: dict = {"table": None, "mtime": None, "path": None}


def get_elo_table(conn: sqlite3.Connection | None = None) -> EloTable:
    """Cached accessor. Rebuilds when the on-disk DB file mtime changes.

    For in-memory test DBs (no path), always rebuilds — caching there
    would leak between fixtures.
    """
    db_path = config.DB_PATH
    on_disk = os.path.exists(db_path)
    mtime = os.path.getmtime(db_path) if on_disk else None

    if (
        on_disk
        and _CACHE["table"] is not None
        and _CACHE["path"] == db_path
        and _CACHE["mtime"] == mtime
    ):
        return _CACHE["table"]

    own_conn = False
    if conn is None:
        from database.db import get_connection
        conn = get_connection()
        own_conn = True
    table = build_elo_table(conn)
    if own_conn:
        conn.close()

    if on_disk:
        _CACHE["table"] = table
        _CACHE["mtime"] = mtime
        _CACHE["path"] = db_path
    return table
