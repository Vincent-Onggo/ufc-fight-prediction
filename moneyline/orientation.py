"""Canonical favorite-vs-underdog orientation for moneyline modeling.

Every model row in this package follows one convention:

    Fighter A = closing-line favorite (lower no-vig price)
    Fighter B = closing-line underdog
    target    = 1 if favorite won, 0 if underdog won

This makes the base rate readable (~0.65) and makes the model-vs-market
question literal: did our predicted P(favorite wins) sit closer to truth
than the no-vig closing implied probability for the favorite?

Fights are dropped from the oriented set when:
    * no closing moneyline is available (need both sides for de-vig);
    * the result is a draw, NC, or DQ (no fav/dog winner);
    * fighter1_odds == fighter2_odds (pick'em — no closing favorite).
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Iterable

import pandas as pd

from database.db import get_connection, get_moneyline_odds_map
from features.feature_config import EXCLUDED_METHODS


@dataclass
class OrientedFight:
    fight_id: str
    event_date: str
    favorite_id: str
    underdog_id: str
    favorite_odds: int
    underdog_odds: int
    p_fav_no_vig: float
    p_dog_no_vig: float
    favorite_won: int  # 1 if favorite won, 0 if underdog won
    weight_class: str | None
    scheduled_rounds: int


def _orient_one(
    fight_id: str,
    event_date: str,
    db_f1_id: str,
    db_f2_id: str,
    winner_id: str | None,
    method: str | None,
    weight_class: str | None,
    scheduled_rounds: int,
    ml: dict,
) -> OrientedFight | None:
    """Pick the favorite side from a moneyline row and emit an oriented row.

    Returns None for fights that can't be oriented (pick'em, no winner,
    excluded method).
    """
    if winner_id is None:
        return None
    if method and method in EXCLUDED_METHODS:
        return None

    f1_odds = ml["fighter1_odds"]
    f2_odds = ml["fighter2_odds"]
    p1_nv = ml["p1_no_vig"]
    p2_nv = ml["p2_no_vig"]

    # Lower no-vig price → underdog. Higher no-vig prob → favorite.
    if p1_nv > p2_nv:
        fav_id, dog_id = db_f1_id, db_f2_id
        fav_odds, dog_odds = f1_odds, f2_odds
        p_fav, p_dog = p1_nv, p2_nv
    elif p2_nv > p1_nv:
        fav_id, dog_id = db_f2_id, db_f1_id
        fav_odds, dog_odds = f2_odds, f1_odds
        p_fav, p_dog = p2_nv, p1_nv
    else:
        return None  # pick'em — no closing favorite

    favorite_won = 1 if winner_id == fav_id else 0

    return OrientedFight(
        fight_id=fight_id,
        event_date=event_date,
        favorite_id=fav_id,
        underdog_id=dog_id,
        favorite_odds=fav_odds,
        underdog_odds=dog_odds,
        p_fav_no_vig=p_fav,
        p_dog_no_vig=p_dog,
        favorite_won=favorite_won,
        weight_class=weight_class,
        scheduled_rounds=scheduled_rounds,
    )


def build_oriented_frame(
    conn: sqlite3.Connection | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Build a DataFrame of fights canonicalized to favorite/underdog.

    Each row has columns:
        fight_id, event_date, favorite_id, underdog_id,
        favorite_odds, underdog_odds, p_fav_no_vig, p_dog_no_vig,
        favorite_won, weight_class, scheduled_rounds

    Rows are filtered to the moneyline-available, decisive-result subset
    (see module docstring). Sorted ascending by event_date.
    """
    own_conn = False
    if conn is None:
        conn = get_connection()
        own_conn = True

    ml_map = get_moneyline_odds_map(conn)

    where_parts = ["f.winner_id IS NOT NULL"]
    args: list = []
    if start_date is not None:
        where_parts.append("f.event_date >= ?")
        args.append(start_date)
    if end_date is not None:
        where_parts.append("f.event_date < ?")
        args.append(end_date)
    where_sql = " AND ".join(where_parts)

    rows = conn.execute(
        f"""SELECT fight_id, event_date, fighter1_id, fighter2_id,
                   winner_id, method, weight_class, scheduled_rounds
              FROM fights f
             WHERE {where_sql}
             ORDER BY event_date ASC, fight_id ASC""",
        args,
    ).fetchall()

    out: list[dict] = []
    for r in rows:
        r = dict(r)
        ml = ml_map.get(r["fight_id"])
        if ml is None:
            continue
        oriented = _orient_one(
            fight_id=r["fight_id"],
            event_date=r["event_date"],
            db_f1_id=r["fighter1_id"],
            db_f2_id=r["fighter2_id"],
            winner_id=r["winner_id"],
            method=r.get("method"),
            weight_class=r.get("weight_class"),
            scheduled_rounds=r.get("scheduled_rounds") or 3,
            ml=ml,
        )
        if oriented is None:
            continue
        out.append(oriented.__dict__)

    if own_conn:
        conn.close()

    df = pd.DataFrame(out)
    if not df.empty:
        df = df.sort_values("event_date", kind="stable").reset_index(drop=True)
    return df


def summarize(df: pd.DataFrame) -> dict:
    """Quick sanity stats — useful for asserting the orientation is sane."""
    if df.empty:
        return {"n": 0}
    return {
        "n": int(len(df)),
        "favorite_win_rate": float(df["favorite_won"].mean()),
        "p_fav_mean": float(df["p_fav_no_vig"].mean()),
        "p_fav_min": float(df["p_fav_no_vig"].min()),
        "p_fav_max": float(df["p_fav_no_vig"].max()),
        "date_min": str(df["event_date"].min()),
        "date_max": str(df["event_date"].max()),
    }


if __name__ == "__main__":
    import json
    df = build_oriented_frame()
    print(f"Oriented {len(df)} fights")
    print(json.dumps(summarize(df), indent=2))
    print(df.head(10).to_string(index=False))
