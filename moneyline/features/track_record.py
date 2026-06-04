"""Per-fighter, pre-fight track-record features for moneyline modeling.

Walks every UFC fight in chronological order maintaining per-fighter
accumulators (Elo history, last-N opponent Elos, win streak, layoff
clock, etc.). Snapshots the *pre-fight* state right before each fight
and emits a row per (fighter, fight). The orientation layer joins
twice — once for the favorite, once for the underdog — to produce
``_fav`` / ``_dog`` / ``_diff`` columns on the oriented frame.

Null result on Brier alone (2026-05-05): adding the full track-record
feature set on top of ``p_fav_no_vig`` increased size-weighted Brier
0.2024 → 0.2043 over the WF window 2022-Q1 → 2026-Q1, with train
Brier collapsing 0.201 → 0.178 — i.e. the model overfits per-fighter
patterns the market has already priced in. A pruned subset (elo_diff,
layoff, consecutive_losses, fights_count, opp_avg_elo_diff) showed the
same direction (Brier 0.2024 → 0.2041) though log-loss did improve
(0.607 → 0.594). The features are retained as a callable builder
because P7's backtest re-runs the eval with edge-gated betting and
CLV — fundamentals may pay off there even when they don't on Brier.
Final ship/skip decision deferred to the P7 A/B with seed robustness.

The Elo table itself comes from ``features.elo.build_elo_table`` (already
production-tested by the totals model). Method-weighted K-factor:
    KO/sub finishes → K=40
    decisions       → K=24
    other (rare)    → K=28

Quality-of-opposition uses per-(year, weight_class) Elo 75th-percentile
cutoffs as the "top-quartile opponent" threshold. The cutoff is built
from *all* fighters' pre-fight Elos in that (year, weight_class) bucket;
sparse buckets fall back to the global cutoff for that year.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

import numpy as np
import pandas as pd

from database.db import get_connection
from features.elo import build_elo_table, INITIAL_ELO
from features.feature_config import EXCLUDED_METHODS


N_RECENT_OPPS = 5
LAYOFF_SHORT = 60
LAYOFF_LONG = 270


def _year_of(date_str: str) -> int:
    return int(date_str[:4])


def _build_top_quartile_cutoffs(
    fights: list[dict],
    elo_table,
) -> dict[tuple[int, str], float]:
    """Per-(year, weight_class) 75th-percentile pre-fight Elo cutoff.

    Each fight contributes both fighters' pre-fight Elos to the bucket
    keyed by (year, weight_class). We then take the 75th percentile of
    each bucket. Buckets with < 30 samples fall back to the year-only
    distribution; buckets with no samples fall back to a fixed 1600.
    """
    by_yc: dict[tuple[int, str], list[float]] = defaultdict(list)
    by_y: dict[int, list[float]] = defaultdict(list)
    for f in fights:
        wc = f.get("weight_class") or "Unknown"
        y = _year_of(f["event_date"])
        for fid in (f["fighter1_id"], f["fighter2_id"]):
            elo = elo_table.opp_pre_elo.get((  # opponent's-Elo lookup gives
                # us this fighter's *opponent*'s pre-fight Elo. We instead
                # want this fighter's own pre-fight Elo: pull it from
                # `current_elo` as of fight date.
                fid, f["fight_id"]
            ))
            # current_elo gives this fighter's most recent post-fight Elo
            # strictly before fight_date — which is the pre-fight Elo
            # going into this fight. None for debutants → use INITIAL_ELO.
            pre = elo_table.current_elo(fid, f["event_date"]) or INITIAL_ELO
            by_yc[(y, wc)].append(pre)
            by_y[y].append(pre)
    cutoffs: dict[tuple[int, str], float] = {}
    for k, vals in by_yc.items():
        if len(vals) >= 30:
            cutoffs[k] = float(np.quantile(vals, 0.75))
    # Year fallback
    year_cut = {y: float(np.quantile(v, 0.75)) for y, v in by_y.items() if len(v) >= 30}

    # Compose final lookup with fallbacks. We attach a dict-of-dicts so
    # the caller can resolve (year, wc) → year-only → 1600.
    cutoffs.setdefault  # noqa: B018
    return {"by_yc": cutoffs, "by_y": year_cut, "default": 1600.0}  # type: ignore[return-value]


def _resolve_cutoff(cutoffs, year: int, weight_class: str) -> float:
    yc = cutoffs["by_yc"].get((year, weight_class))
    if yc is not None:
        return yc
    return cutoffs["by_y"].get(year, cutoffs["default"])


@dataclass
class _FighterState:
    """Accumulator per fighter, advancing chronologically."""
    last_fight_date: str | None = None
    consecutive_wins: int = 0
    consecutive_losses: int = 0
    last_result: str | None = None  # 'win' / 'loss' / None
    bounce_back_post_loss: int = 0   # # fights where prior was a loss
    bounce_back_wins: int = 0        # # of those where this fighter then won
    recent_opp_elos: deque = None    # last N opponents' pre-fight Elos
    wins_vs_top_quartile: int = 0
    fights_count: int = 0
    sos_weighted_wins: float = 0.0   # cumulative win count weighted by opp Elo / 1500
    sos_weighted_total: float = 0.0  # cumulative total fights weighted by opp Elo / 1500

    def __post_init__(self):
        if self.recent_opp_elos is None:
            self.recent_opp_elos = deque(maxlen=N_RECENT_OPPS)


def _layoff_piecewise(days: float | None) -> tuple[float, int, int, int]:
    """Map raw days-since-last-fight to (raw, short, normal, long) flags.

    Bins per spec: <60 = short turnaround; 60–270 = normal; >270 = ring rust.
    Returns (days_or_nan, is_short, is_normal, is_long).
    """
    if days is None or np.isnan(days):
        return (np.nan, 0, 0, 0)
    is_short = int(days < LAYOFF_SHORT)
    is_normal = int(LAYOFF_SHORT <= days <= LAYOFF_LONG)
    is_long = int(days > LAYOFF_LONG)
    return (float(days), is_short, is_normal, is_long)


def build_track_record_features(
    conn=None,
) -> pd.DataFrame:
    """Build the per-(fighter_id, fight_id) pre-fight track-record table.

    Columns:
        fighter_id, fight_id, event_date,
        elo_pre, opp_avg_elo_last_5, n_recent_opps,
        wins_vs_top_quartile, sos_adj_winrate, fights_count,
        days_since_last_fight, layoff_short, layoff_normal, layoff_long,
        consecutive_wins, consecutive_losses,
        bounce_back_rate

    All values are computed using only data strictly preceding the fight.
    """
    own_conn = False
    if conn is None:
        conn = get_connection()
        own_conn = True

    elo = build_elo_table(conn)

    excluded_sql = ",".join(f"'{m}'" for m in EXCLUDED_METHODS)
    rows = conn.execute(
        f"""SELECT fight_id, event_date, fighter1_id, fighter2_id,
                   winner_id, method, weight_class
              FROM fights
             WHERE event_date IS NOT NULL
               AND COALESCE(method, '') NOT IN ({excluded_sql})
             ORDER BY event_date ASC, fight_id ASC"""
    ).fetchall()
    rows = [dict(r) for r in rows]

    cutoffs = _build_top_quartile_cutoffs(rows, elo)

    state: dict[str, _FighterState] = defaultdict(_FighterState)
    out: list[dict] = []

    for r in rows:
        fid1 = r["fighter1_id"]
        fid2 = r["fighter2_id"]
        date = r["event_date"]
        wc = r.get("weight_class") or "Unknown"
        winner = r["winner_id"]

        for self_id, opp_id in ((fid1, fid2), (fid2, fid1)):
            s = state[self_id]
            elo_pre = elo.current_elo(self_id, date) or INITIAL_ELO

            # Opponent rolling features (last N opponents' pre-fight Elos).
            recent = list(s.recent_opp_elos)
            if recent:
                opp_avg = float(np.mean(recent))
            else:
                opp_avg = np.nan

            # Layoff
            if s.last_fight_date is None:
                days = np.nan
            else:
                days = (
                    datetime.fromisoformat(date)
                    - datetime.fromisoformat(s.last_fight_date)
                ).days
            d, ls, ln, ll = _layoff_piecewise(days)

            # SOS-adjusted winrate (cumulative).
            if s.sos_weighted_total > 0:
                sos_adj = s.sos_weighted_wins / s.sos_weighted_total
            else:
                sos_adj = np.nan

            # Bounce-back rate so far (cumulative).
            if s.bounce_back_post_loss > 0:
                bounce = s.bounce_back_wins / s.bounce_back_post_loss
            else:
                bounce = np.nan

            out.append({
                "fighter_id": self_id,
                "fight_id": r["fight_id"],
                "event_date": date,
                "elo_pre": float(elo_pre),
                "opp_avg_elo_last_5": opp_avg,
                "n_recent_opps": len(recent),
                "wins_vs_top_quartile": int(s.wins_vs_top_quartile),
                "sos_adj_winrate": float(sos_adj) if not np.isnan(sos_adj) else np.nan,
                "fights_count": int(s.fights_count),
                "days_since_last_fight": d,
                "layoff_short": ls,
                "layoff_normal": ln,
                "layoff_long": ll,
                "consecutive_wins": int(s.consecutive_wins),
                "consecutive_losses": int(s.consecutive_losses),
                "bounce_back_rate": (
                    float(bounce) if not np.isnan(bounce) else np.nan
                ),
            })

        # ---- Now apply post-fight updates for both fighters ----
        opp_pre_for_fid1 = elo.current_elo(fid2, date) or INITIAL_ELO
        opp_pre_for_fid2 = elo.current_elo(fid1, date) or INITIAL_ELO
        cutoff = _resolve_cutoff(cutoffs, _year_of(date), wc)

        for self_id, opp_id, opp_pre in (
            (fid1, fid2, opp_pre_for_fid1),
            (fid2, fid1, opp_pre_for_fid2),
        ):
            s = state[self_id]
            s.recent_opp_elos.append(opp_pre)

            this_won = winner == self_id
            this_lost = winner is not None and winner != self_id
            # SOS weight = opp_pre / 1500 (≥1 against above-average opponents).
            w = max(opp_pre / 1500.0, 0.5)
            s.sos_weighted_total += w
            if this_won:
                s.sos_weighted_wins += w

            # Top-quartile aggregate (only counts wins vs top-quartile opps).
            if this_won and opp_pre >= cutoff:
                s.wins_vs_top_quartile += 1

            # Streaks
            if this_won:
                s.consecutive_wins += 1
                s.consecutive_losses = 0
            elif this_lost:
                s.consecutive_losses += 1
                s.consecutive_wins = 0
            # Draws / NCs already excluded by the SQL filter.

            # Bounce-back tracking: was the *prior* fight a loss?
            if s.last_result == "loss":
                s.bounce_back_post_loss += 1
                if this_won:
                    s.bounce_back_wins += 1

            s.last_result = "win" if this_won else ("loss" if this_lost else None)
            s.last_fight_date = date
            s.fights_count += 1

    if own_conn:
        conn.close()

    df = pd.DataFrame(out)
    return df


def attach_to_oriented(
    oriented: pd.DataFrame,
    track: pd.DataFrame,
) -> pd.DataFrame:
    """Join per-fighter track-record features onto an oriented frame.

    Produces ``_fav`` and ``_dog`` versions of every numeric track-record
    column plus ``_diff`` (favorite minus underdog) for the most useful
    differential features. Returns a copy with new columns appended.
    """
    feat_cols = [
        "elo_pre", "opp_avg_elo_last_5", "wins_vs_top_quartile",
        "sos_adj_winrate", "fights_count",
        "days_since_last_fight", "layoff_short", "layoff_normal", "layoff_long",
        "consecutive_wins", "consecutive_losses", "bounce_back_rate",
    ]
    track_min = track[["fighter_id", "fight_id", *feat_cols]]

    fav = track_min.add_suffix("_fav").rename(columns={
        "fighter_id_fav": "favorite_id",
        "fight_id_fav": "fight_id",
    })
    dog = track_min.add_suffix("_dog").rename(columns={
        "fighter_id_dog": "underdog_id",
        "fight_id_dog": "fight_id",
    })

    out = oriented.merge(fav, on=["fight_id", "favorite_id"], how="left")
    out = out.merge(dog, on=["fight_id", "underdog_id"], how="left")

    # Diffs that are most informationally efficient as a single feature.
    for c in (
        "elo_pre", "opp_avg_elo_last_5", "wins_vs_top_quartile",
        "sos_adj_winrate", "fights_count",
        "days_since_last_fight", "consecutive_wins", "consecutive_losses",
        "bounce_back_rate",
    ):
        out[f"{c}_diff"] = out[f"{c}_fav"] - out[f"{c}_dog"]
    return out


def feature_columns() -> list[str]:
    """List the model-facing column names produced by attach_to_oriented."""
    base = [
        "elo_pre", "opp_avg_elo_last_5", "wins_vs_top_quartile",
        "sos_adj_winrate", "fights_count",
        "days_since_last_fight", "layoff_short", "layoff_normal", "layoff_long",
        "consecutive_wins", "consecutive_losses", "bounce_back_rate",
    ]
    cols: list[str] = []
    for b in base:
        cols.append(f"{b}_fav")
        cols.append(f"{b}_dog")
    for d in (
        "elo_pre", "opp_avg_elo_last_5", "wins_vs_top_quartile",
        "sos_adj_winrate", "fights_count",
        "days_since_last_fight", "consecutive_wins", "consecutive_losses",
        "bounce_back_rate",
    ):
        cols.append(f"{d}_diff")
    return cols
