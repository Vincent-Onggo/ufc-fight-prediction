"""Last-N-fights rolling form features for moneyline modeling.

Cumulative-career rates wash out transitional state — a fighter on a
3-loss skid scores roughly the same as one on a 3-win streak by
``career_winrate`` if the rest of their record is similar. The
hypothesis here is that *recent* form is what the closing line under-
prices: the market trusts the headline rates and lags on rapid
trajectory changes.

The walk maintains a per-fighter deque of the last N (default 3)
fights' results, methods, and opponent Elos. At each fight, we
snapshot the *pre-fight* state (excluding the current fight) and
emit:

    last3_n            — number of prior fights actually present
    last3_winrate
    last3_finish_rate  — wins by KO/SUB / wins  (None if no wins)
    last3_was_finished — losses by KO/SUB / losses  (None if no losses)
    last3_avg_opp_elo

Empirical-Bayes shrinkage on `last3_winrate` toward 0.5 (κ=4) keeps
the feature stable when n=0 or n=1.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

from database.db import get_connection
from features.elo import build_elo_table, INITIAL_ELO
from features.feature_config import EXCLUDED_METHODS
from moneyline.features.method import classify_method


N_RECENT = 3
EB_LAST3_PRIOR_MEAN = 0.5
EB_LAST3_PRIOR_STRENGTH = 4


def _eb_winrate(wins: int, n: int) -> float:
    """Shrunk last-N winrate toward 0.5."""
    return (wins + EB_LAST3_PRIOR_STRENGTH * EB_LAST3_PRIOR_MEAN) / (
        n + EB_LAST3_PRIOR_STRENGTH
    )


@dataclass
class _RecentBuf:
    """Per-fighter ring buffer of last N (won, method_cls, opp_elo) tuples."""
    results: deque  # 1 = won, 0 = lost; method_cls in {'KO','SUB','DEC',None}
    opp_elos: deque

    @classmethod
    def empty(cls, maxlen: int = N_RECENT) -> "_RecentBuf":
        return cls(deque(maxlen=maxlen), deque(maxlen=maxlen))


def _snapshot(buf: _RecentBuf) -> dict:
    """Compute per-fighter feature dict from the current buffer state."""
    n = len(buf.results)
    wins = sum(1 for w, _ in buf.results if w == 1)
    losses = n - wins
    finishes = sum(1 for w, m in buf.results if w == 1 and m in ("KO", "SUB"))
    finished = sum(1 for w, m in buf.results if w == 0 and m in ("KO", "SUB"))
    return {
        "last3_n": int(n),
        "last3_winrate": float(_eb_winrate(wins, n)),
        "last3_finish_rate": float(finishes / wins) if wins > 0 else np.nan,
        "last3_was_finished": float(finished / losses) if losses > 0 else np.nan,
        "last3_avg_opp_elo": (
            float(np.mean(buf.opp_elos)) if buf.opp_elos else np.nan
        ),
    }


def build_recent_form_features(conn=None) -> pd.DataFrame:
    """Walk all UFC fights chronologically; emit pre-fight last-N snapshots.

    Excludes NC/DQ/Overturned methods from both the buffer updates and
    the emitted rows (consistent with method.py and track_record.py).
    """
    own = False
    if conn is None:
        conn = get_connection()
        own = True

    elo = build_elo_table(conn)

    excluded_sql = ",".join(f"'{m}'" for m in EXCLUDED_METHODS)
    rows = conn.execute(
        f"""SELECT fight_id, event_date, fighter1_id, fighter2_id,
                   winner_id, method
              FROM fights
             WHERE event_date IS NOT NULL
               AND COALESCE(method, '') NOT IN ({excluded_sql})
             ORDER BY event_date ASC, fight_id ASC"""
    ).fetchall()
    rows = [dict(r) for r in rows]

    buf: dict[str, _RecentBuf] = defaultdict(_RecentBuf.empty)
    out: list[dict] = []

    for r in rows:
        fid1 = r["fighter1_id"]
        fid2 = r["fighter2_id"]
        date = r["event_date"]
        winner = r["winner_id"]
        cls = classify_method(r.get("method"))

        for self_id in (fid1, fid2):
            snap = _snapshot(buf[self_id])
            out.append({
                "fighter_id": self_id,
                "fight_id": r["fight_id"],
                "event_date": date,
                **snap,
            })

        # Post-fight buffer updates use the opponents' pre-fight Elos
        # — what each fighter would have known at that historical fight.
        opp_pre_for_fid1 = elo.current_elo(fid2, date) or INITIAL_ELO
        opp_pre_for_fid2 = elo.current_elo(fid1, date) or INITIAL_ELO

        for self_id, opp_pre, opp_id in (
            (fid1, opp_pre_for_fid1, fid2),
            (fid2, opp_pre_for_fid2, fid1),
        ):
            won = 1 if winner == self_id else (0 if winner is not None else None)
            if won is None:
                continue  # draw — leave buffer unchanged
            buf[self_id].results.append((won, cls))
            buf[self_id].opp_elos.append(opp_pre)

    if own:
        conn.close()
    return pd.DataFrame(out)


def attach_to_oriented(
    oriented: pd.DataFrame,
    rf_df: pd.DataFrame,
) -> pd.DataFrame:
    """Join recent-form features for both sides + add useful diffs."""
    feat_cols = [
        "last3_n", "last3_winrate", "last3_finish_rate",
        "last3_was_finished", "last3_avg_opp_elo",
    ]
    rf_min = rf_df[["fighter_id", "fight_id", *feat_cols]]
    fav = rf_min.add_suffix("_fav").rename(columns={
        "fighter_id_fav": "favorite_id", "fight_id_fav": "fight_id",
    })
    dog = rf_min.add_suffix("_dog").rename(columns={
        "fighter_id_dog": "underdog_id", "fight_id_dog": "fight_id",
    })
    out = oriented.merge(fav, on=["fight_id", "favorite_id"], how="left")
    out = out.merge(dog, on=["fight_id", "underdog_id"], how="left")
    for c in ("last3_winrate", "last3_finish_rate",
              "last3_was_finished", "last3_avg_opp_elo"):
        out[f"{c}_diff"] = out[f"{c}_fav"] - out[f"{c}_dog"]
    return out


def feature_columns() -> list[str]:
    """All recent-form columns produced by attach_to_oriented."""
    base = [
        "last3_winrate", "last3_finish_rate",
        "last3_was_finished", "last3_avg_opp_elo", "last3_n",
    ]
    cols: list[str] = []
    for b in base:
        cols.append(f"{b}_fav")
        cols.append(f"{b}_dog")
    for d in ("last3_winrate", "last3_finish_rate",
              "last3_was_finished", "last3_avg_opp_elo"):
        cols.append(f"{d}_diff")
    return cols


def feature_columns_lean() -> list[str]:
    """Lean subset — the trajectory diffs without the side-specific NaN-prone
    finish/was_finished columns. Likely starting point for the A/B."""
    return [
        "last3_winrate_diff",
        "last3_avg_opp_elo_diff",
        "last3_n_fav",
        "last3_n_dog",
    ]
