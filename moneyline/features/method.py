"""Method-of-victory propensity features for moneyline modeling.

Walks every UFC fight in chronological order maintaining per-fighter
career counters of wins-by-KO/SUB/DEC and losses-by-KO/SUB/DEC. Snapshots
each fighter's *pre-fight* propensity vector at each fight and emits a
per-(fighter, fight) row.

The orientation layer attaches `_fav` / `_dog` versions plus a small
set of matchup interactions that encode the spec hypothesis for method-
of-victory routing:

    "Puncher vs. glass chin" — fav_ko_rate × dog_been_ko_rate
    "Submitter vs. weak ground"  — fav_sub_rate × dog_been_sub_rate
    "Two decision-bound fighters" — fav_dec_rate × dog_dec_rate
    "Finisher vs. durable" — fav_finish_rate × (1 − dog_been_finished_rate)

Output columns (per (fighter, fight) row):
    fighter_id, fight_id, event_date,
    n_career_fights,
    career_ko_rate, career_sub_rate, career_dec_rate,
    career_finish_rate,
    been_ko_rate, been_sub_rate, dec_loss_rate,
    been_finished_rate
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from database.db import get_connection
from features.feature_config import EXCLUDED_METHODS


# Empirical-Bayes priors for per-fighter rate columns. Computed from
# pre-2022 UFC fights (6,288 classifiable methods). κ=8 means a fighter
# needs ~8 fights for the observed rate to dominate the prior. With
# κ=8 a fighter with 3 UFC fights and 2 KOs gets:
#   shrunk_ko_rate = (2 + 8*0.169) / (3 + 8) = 0.305
# instead of the unshrunk 0.667 — much more plausible.
EB_PRIOR_STRENGTH = 8
EB_PRIORS = {
    "career_ko_rate": 0.169,
    "career_sub_rate": 0.102,
    "career_dec_rate": 0.229,
    "career_finish_rate": 0.271,
    "been_ko_rate": 0.169,
    "been_sub_rate": 0.102,
    "been_finished_rate": 0.271,
    "dec_loss_rate": 0.229,
}


def _eb_shrink(count: float, n: int, prior_mean: float,
               prior_strength: int = EB_PRIOR_STRENGTH) -> float:
    """Empirical-Bayes shrinkage: (count + κ·μ) / (n + κ).

    Equivalent to a Beta(κμ, κ(1-μ)) prior. At n=0 returns μ; at
    n>>κ converges to the raw rate.
    """
    return (count + prior_strength * prior_mean) / (n + prior_strength)


def classify_method(method: str | None) -> str | None:
    """Map a raw method string to one of 'KO', 'SUB', 'DEC' or None.

    None is returned for excluded methods (NC / DQ / Overturned / Other)
    or unrecognized strings — callers must filter these out before
    aggregation.
    """
    if not method:
        return None
    m = method.upper().strip()
    if m in EXCLUDED_METHODS:
        return None
    if m.startswith("OVERTURNED") or m.startswith("DQ") or m.startswith("CNC"):
        return None
    if m.startswith("KO/TKO") or m == "KO" or m == "TKO":
        return "KO"
    if m.startswith("SUB"):
        return "SUB"
    # Decisions: U-DEC, S-DEC, M-DEC
    if m in ("U-DEC", "S-DEC", "M-DEC") or m.endswith("-DEC"):
        return "DEC"
    return None  # 'Other', undocumented, etc.


@dataclass
class _MethodCounters:
    n_fights: int = 0
    ko_wins: int = 0
    sub_wins: int = 0
    dec_wins: int = 0
    ko_losses: int = 0
    sub_losses: int = 0
    dec_losses: int = 0


def build_method_features(conn=None, use_shrinkage: bool = True) -> pd.DataFrame:
    """Build per-(fighter, fight) pre-fight method propensity rows.

    Excludes NC/DQ/Overturned/Other from both the counter updates *and*
    from the emitted row — the row's pre-fight state is the cumulative
    summary of valid prior fights only.

    When ``use_shrinkage=True`` (default), the per-fighter rate columns
    are empirical-Bayes-shrunk toward the population mean (see
    ``_eb_shrink`` and ``EB_PRIORS``). This stabilises tiny-n estimates
    that previously blew up the kitchen-sink ablation.
    """
    own = False
    if conn is None:
        conn = get_connection()
        own = True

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

    state: dict[str, _MethodCounters] = defaultdict(_MethodCounters)
    out: list[dict] = []

    for r in rows:
        fid1 = r["fighter1_id"]
        fid2 = r["fighter2_id"]
        date = r["event_date"]
        winner = r["winner_id"]
        cls = classify_method(r.get("method"))

        for self_id, opp_id in ((fid1, fid2), (fid2, fid1)):
            s = state[self_id]
            n = s.n_fights
            if use_shrinkage:
                ko_rate = _eb_shrink(s.ko_wins, n, EB_PRIORS["career_ko_rate"])
                sub_rate = _eb_shrink(s.sub_wins, n, EB_PRIORS["career_sub_rate"])
                dec_rate = _eb_shrink(s.dec_wins, n, EB_PRIORS["career_dec_rate"])
                finish_rate = _eb_shrink(
                    s.ko_wins + s.sub_wins, n, EB_PRIORS["career_finish_rate"]
                )
                been_ko_rate = _eb_shrink(s.ko_losses, n, EB_PRIORS["been_ko_rate"])
                been_sub_rate = _eb_shrink(s.sub_losses, n, EB_PRIORS["been_sub_rate"])
                dec_loss_rate = _eb_shrink(s.dec_losses, n, EB_PRIORS["dec_loss_rate"])
                been_finished_rate = _eb_shrink(
                    s.ko_losses + s.sub_losses, n, EB_PRIORS["been_finished_rate"]
                )
                # With shrinkage applied, the rate is well-defined even at
                # n=0 (returns the prior). No NaN gating needed.
                rates_nan = False
            else:
                # Legacy raw-rate path — keeps the kitchen-sink ablation
                # comparison clean. With shrinkage off, the rate is undefined
                # at n=0 and emitted as NaN.
                denom = max(n, 1)
                ko_rate = s.ko_wins / denom
                sub_rate = s.sub_wins / denom
                dec_rate = s.dec_wins / denom
                been_ko_rate = s.ko_losses / denom
                been_sub_rate = s.sub_losses / denom
                dec_loss_rate = s.dec_losses / denom
                finish_rate = (s.ko_wins + s.sub_wins) / denom
                been_finished_rate = (s.ko_losses + s.sub_losses) / denom
                rates_nan = (n == 0)
            out.append({
                "fighter_id": self_id,
                "fight_id": r["fight_id"],
                "event_date": date,
                "n_career_fights": int(n),
                "career_ko_rate": np.nan if rates_nan else float(ko_rate),
                "career_sub_rate": np.nan if rates_nan else float(sub_rate),
                "career_dec_rate": np.nan if rates_nan else float(dec_rate),
                "career_finish_rate": np.nan if rates_nan else float(finish_rate),
                "been_ko_rate": np.nan if rates_nan else float(been_ko_rate),
                "been_sub_rate": np.nan if rates_nan else float(been_sub_rate),
                "dec_loss_rate": np.nan if rates_nan else float(dec_loss_rate),
                "been_finished_rate": np.nan if rates_nan else float(been_finished_rate),
            })

        # Post-fight updates: only valid (KO/SUB/DEC) fights touch counters.
        if cls is None:
            continue
        for self_id in (fid1, fid2):
            state[self_id].n_fights += 1

        if winner == fid1:
            winner_state = state[fid1]
            loser_state = state[fid2]
        elif winner == fid2:
            winner_state = state[fid2]
            loser_state = state[fid1]
        else:
            continue  # Draw — counts as a fight (n_fights++) but no W/L attribution.

        if cls == "KO":
            winner_state.ko_wins += 1
            loser_state.ko_losses += 1
        elif cls == "SUB":
            winner_state.sub_wins += 1
            loser_state.sub_losses += 1
        elif cls == "DEC":
            winner_state.dec_wins += 1
            loser_state.dec_losses += 1

    if own:
        conn.close()
    return pd.DataFrame(out)


def attach_to_oriented(
    oriented: pd.DataFrame,
    method_df: pd.DataFrame,
) -> pd.DataFrame:
    """Join method propensity features onto an oriented frame and add
    matchup interactions.

    Adds for each side: career_ko_rate_fav/dog, career_sub_rate_*,
    career_dec_rate_*, career_finish_rate_*, been_ko_rate_*,
    been_sub_rate_*, been_finished_rate_*, n_career_fights_*. Plus four
    interaction columns encoding the spec's matchup hypotheses.
    """
    base_cols = [
        "career_ko_rate", "career_sub_rate", "career_dec_rate",
        "career_finish_rate",
        "been_ko_rate", "been_sub_rate", "been_finished_rate",
        "n_career_fights",
    ]
    sub = method_df[["fighter_id", "fight_id", *base_cols]]
    fav = sub.add_suffix("_fav").rename(columns={
        "fighter_id_fav": "favorite_id", "fight_id_fav": "fight_id",
    })
    dog = sub.add_suffix("_dog").rename(columns={
        "fighter_id_dog": "underdog_id", "fight_id_dog": "fight_id",
    })
    out = oriented.merge(fav, on=["fight_id", "favorite_id"], how="left")
    out = out.merge(dog, on=["fight_id", "underdog_id"], how="left")

    # Matchup interactions — these are the spec's "method-aware" features.
    # All four implicitly fill NaN to 0 via pandas multiplication; that's
    # the right behavior because debutants effectively have unknown
    # propensities → no signal contribution from the interaction.
    out["mu_ko_x_chin"] = (
        out["career_ko_rate_fav"].fillna(0) * out["been_ko_rate_dog"].fillna(0)
    )
    out["mu_sub_x_subdef"] = (
        out["career_sub_rate_fav"].fillna(0) * out["been_sub_rate_dog"].fillna(0)
    )
    out["mu_dec_x_dec"] = (
        out["career_dec_rate_fav"].fillna(0) * out["career_dec_rate_dog"].fillna(0)
    )
    out["mu_finisher_vs_durable"] = (
        out["career_finish_rate_fav"].fillna(0)
        * (1.0 - out["been_finished_rate_dog"].fillna(0))
    )
    return out


def feature_columns() -> list[str]:
    """All method-routing feature columns produced by attach_to_oriented."""
    base = [
        "career_ko_rate", "career_sub_rate", "career_dec_rate",
        "career_finish_rate",
        "been_ko_rate", "been_sub_rate", "been_finished_rate",
        "n_career_fights",
    ]
    cols: list[str] = []
    for b in base:
        cols.append(f"{b}_fav")
        cols.append(f"{b}_dog")
    cols += [
        "mu_ko_x_chin", "mu_sub_x_subdef",
        "mu_dec_x_dec", "mu_finisher_vs_durable",
    ]
    return cols


def feature_columns_lean() -> list[str]:
    """Pruned subset — the four matchup interactions plus career_finish/
    been_finished side columns, which are the strongest signals in the
    full set without the noise of the per-method side rates."""
    return [
        "career_finish_rate_fav", "career_finish_rate_dog",
        "been_finished_rate_fav", "been_finished_rate_dog",
        "mu_ko_x_chin", "mu_sub_x_subdef",
        "mu_dec_x_dec", "mu_finisher_vs_durable",
    ]
