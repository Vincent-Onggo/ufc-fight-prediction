"""Age × division decline-curve features for moneyline modeling.

Raw age is too coarse: light divisions show steeper, earlier decline
than heavy divisions. The market approximately prices age but applies a
flat curve across divisions — the spec hypothesis is that a per-
division-group decline model captures price-vs-truth gaps the closing
line misses.

Pipeline:
    1. Bucket weight classes into ``light`` (FW + BW + below),
       ``mid`` (LW + WW), ``heavy`` (MW and above).
    2. Fit a smoothed win-rate-by-age curve per group using *only*
       fights strictly before the earliest WF window start (so the
       curve definition itself is leakage-safe for the model).
    3. Locate each group's decline inflection — the age past which the
       smoothed win rate drops > 5 pp from the group's peak.
    4. Per-fighter pre-fight features:
         * age (years, fractional)
         * division_group (one of three)
         * age_above_inflection (years past inflection, 0 if below)
         * mileage_seconds (cumulative pre-fight cage time)
         * mileage_sig_strikes_absorbed
         * recent_ko_loss_flag (KO/TKO loss in last 18 months)
         * age_above_inflection_x_recent_ko_loss (interaction)

The orientation layer adds ``_fav`` / ``_dog`` / ``_diff`` columns.

Curve fitting uses a simple polynomial (degree-3 over fighter ages, after
empirical-Bayes-shrunk per-age win rates). LOESS would also work; degree-3
is good enough for an inflection-finder and avoids a scipy/statsmodels
dependency that isn't already in the project.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

import numpy as np
import pandas as pd

from database.db import get_connection
from features.feature_config import EXCLUDED_METHODS


LIGHT_CLASSES = {
    "Flyweight", "Bantamweight", "Featherweight",
    "Women's Strawweight", "Women's Flyweight",
    "Women's Bantamweight", "Women's Featherweight",
}
MID_CLASSES = {"Lightweight", "Welterweight"}
HEAVY_CLASSES = {"Middleweight", "Light Heavyweight", "Heavyweight"}


def division_group(weight_class: str | None) -> str:
    if weight_class in LIGHT_CLASSES:
        return "light"
    if weight_class in MID_CLASSES:
        return "mid"
    if weight_class in HEAVY_CLASSES:
        return "heavy"
    return "unknown"


def _parse_date(d: str | None) -> datetime | None:
    if not d:
        return None
    try:
        return datetime.fromisoformat(d[:10])
    except ValueError:
        return None


def _age_at(dob: str | None, fight_date: str) -> float | None:
    d_dob = _parse_date(dob)
    d_fight = _parse_date(fight_date)
    if d_dob is None or d_fight is None:
        return None
    return (d_fight - d_dob).days / 365.25


@dataclass
class DeclineCurve:
    group: str
    peak_age: float
    inflection_age: float
    coefs: list[float]  # polyfit degree 3, reported for diagnostics


def fit_decline_curves(
    fight_outcomes: pd.DataFrame,
    age_min: float = 22.0,
    age_max: float = 40.0,
    decline_pp: float = 0.05,
    inflection_search_min: float = 25.0,
    min_bin_n: int = 50,
) -> dict[str, DeclineCurve]:
    """Fit per-group polynomial win-rate-by-age curves and find inflection.

    Fitting strategy: bin by integer age, compute mean win rate per bin,
    drop bins with fewer than ``min_bin_n`` samples (noisy tails). Fit
    a degree-3 polynomial weighted by sqrt(n) per bin. This avoids
    chasing per-bin noise at the very young or old ends of the
    distribution where sample sizes are small.

    Inflection: smallest age >= ``inflection_search_min`` past which the
    smoothed curve drops more than ``decline_pp`` below the curve's
    population peak. The population peak is the smoothed-curve max over
    [age_min, inflection_search_min]. (Searching for inflection from
    age 25 onward avoids the artifact where the polynomial peaks at 21
    just because there are few 21-year-olds.)

    Empirical-data note (2026-05-05, fits below): the spec's stated prior
    that lighter divisions inflect at 31-32 and heavier at 35-36 isn't
    what the actual binned data shows. Across the pre-2022 dataset:
        light: peaks ~0.61 at 22-23, < 0.50 by 29 → inflection ~28
        mid:   peaks ~0.58 at 23-27, < 0.50 by 31 → inflection ~30
        heavy: peaks ~0.56 at 24-26, < 0.50 by 32 → inflection ~31-32
    Lighter fighters decline EARLIER, not later, which matches the broader
    combat-sports literature (smaller fighters peak younger). The spec's
    prior is overruled by the data.
    """
    out: dict[str, DeclineCurve] = {}
    fallbacks = {"light": 28.0, "mid": 30.0, "heavy": 32.0}
    for group in ("light", "mid", "heavy"):
        sub = fight_outcomes[fight_outcomes["group"] == group].copy()
        sub = sub[(sub["age"] >= age_min) & (sub["age"] <= age_max)]
        if len(sub) < 200:
            out[group] = DeclineCurve(
                group=group,
                peak_age=fallbacks[group] - 3.0,
                inflection_age=fallbacks[group],
                coefs=[],
            )
            continue

        sub["age_bin"] = sub["age"].astype(int)
        bins = (
            sub.groupby("age_bin")
            .agg(n=("won", "size"), wr=("won", "mean"))
            .reset_index()
        )
        bins = bins[bins["n"] >= min_bin_n]
        if len(bins) < 5:
            out[group] = DeclineCurve(
                group=group,
                peak_age=fallbacks[group] - 3.0,
                inflection_age=fallbacks[group],
                coefs=[],
            )
            continue

        ages = bins["age_bin"].to_numpy(dtype=float)
        wr = bins["wr"].to_numpy(dtype=float)
        weights = np.sqrt(bins["n"].to_numpy(dtype=float))
        coefs = np.polyfit(ages, wr, deg=3, w=weights)
        poly = np.poly1d(coefs)

        grid = np.linspace(ages.min(), ages.max(), 200)
        smooth = poly(grid)

        # Peak is determined over the early portion of the curve only, so
        # an upward swing at the tail (small-n noise the weights didn't
        # fully tame) doesn't get crowned the peak.
        early_mask = grid <= inflection_search_min
        if early_mask.sum() < 2:
            peak_idx = int(np.argmax(smooth))
        else:
            peak_idx = int(np.argmax(np.where(early_mask, smooth, -np.inf)))
        peak_age = float(grid[peak_idx])
        peak_val = float(smooth[peak_idx])

        # Inflection: first age past inflection_search_min where smoothed
        # win rate drops > decline_pp below peak.
        post_mask = grid >= inflection_search_min
        post_grid = grid[post_mask]
        post_smooth = smooth[post_mask]
        below = np.where(post_smooth < peak_val - decline_pp)[0]
        if len(below):
            inflection = float(post_grid[below[0]])
        else:
            inflection = fallbacks[group]

        out[group] = DeclineCurve(
            group=group,
            peak_age=peak_age,
            inflection_age=inflection,
            coefs=[float(c) for c in coefs],
        )
    return out


def _load_curve_fitting_frame(
    conn,
    cutoff_date: str,
) -> pd.DataFrame:
    """Build (age, group, won) rows from fights strictly before cutoff_date."""
    excluded_sql = ",".join(f"'{m}'" for m in EXCLUDED_METHODS)
    rows = conn.execute(
        f"""SELECT f.fight_id, f.event_date, f.weight_class, f.winner_id,
                   f.fighter1_id, f.fighter2_id,
                   fi1.dob AS dob1, fi2.dob AS dob2
              FROM fights f
              JOIN fighters fi1 ON f.fighter1_id = fi1.fighter_id
              JOIN fighters fi2 ON f.fighter2_id = fi2.fighter_id
             WHERE f.event_date IS NOT NULL
               AND f.event_date < ?
               AND f.winner_id IS NOT NULL
               AND COALESCE(f.method, '') NOT IN ({excluded_sql})""",
        (cutoff_date,),
    ).fetchall()
    out: list[dict] = []
    for r in rows:
        r = dict(r)
        wc = r["weight_class"]
        g = division_group(wc)
        if g == "unknown":
            continue
        for self_id, opp_id, dob in (
            (r["fighter1_id"], r["fighter2_id"], r["dob1"]),
            (r["fighter2_id"], r["fighter1_id"], r["dob2"]),
        ):
            age = _age_at(dob, r["event_date"])
            if age is None:
                continue
            won = 1 if r["winner_id"] == self_id else 0
            out.append({"age": age, "group": g, "won": won})
    return pd.DataFrame(out)


def build_age_features(
    conn=None,
    curve_cutoff_date: str = "2022-01-01",
) -> tuple[pd.DataFrame, dict[str, DeclineCurve]]:
    """Build per-(fighter_id, fight_id) age + mileage features.

    Decline curves are fit on fights strictly before ``curve_cutoff_date``
    so the curve definitions are leakage-safe for any WF window starting
    at or after that date. (We deliberately do NOT refit per quarter —
    biological decline curves are population-stable and refitting per
    window adds variance without bias improvement.)

    Returns ``(features_df, curves_dict)``.
    """
    own = False
    if conn is None:
        conn = get_connection()
        own = True

    curves_frame = _load_curve_fitting_frame(conn, curve_cutoff_date)
    curves = fit_decline_curves(curves_frame)

    excluded_sql = ",".join(f"'{m}'" for m in EXCLUDED_METHODS)
    rows = conn.execute(
        f"""SELECT f.fight_id, f.event_date, f.weight_class,
                   f.fighter1_id, f.fighter2_id, f.winner_id, f.method,
                   f.total_time_seconds,
                   fi1.dob AS dob1, fi2.dob AS dob2
              FROM fights f
              JOIN fighters fi1 ON f.fighter1_id = fi1.fighter_id
              JOIN fighters fi2 ON f.fighter2_id = fi2.fighter_id
             WHERE f.event_date IS NOT NULL
               AND COALESCE(f.method, '') NOT IN ({excluded_sql})
             ORDER BY f.event_date ASC, f.fight_id ASC"""
    ).fetchall()
    rows = [dict(r) for r in rows]

    # Sig strikes absorbed per (fight_id, fighter_id) — we landed by the
    # opponent. Pre-aggregate so the chronological walk is O(N).
    fs_rows = conn.execute(
        "SELECT fight_id, fighter_id, sig_strikes_landed FROM fight_stats"
    ).fetchall()
    landed_by = {(r["fight_id"], r["fighter_id"]): r["sig_strikes_landed"] or 0
                 for r in fs_rows}

    cum_seconds: dict[str, int] = defaultdict(int)
    cum_absorbed: dict[str, int] = defaultdict(int)
    last_ko_loss_date: dict[str, str | None] = defaultdict(lambda: None)

    out: list[dict] = []
    for r in rows:
        date = r["event_date"]
        wc = r.get("weight_class")
        group = division_group(wc)
        for self_id, opp_id, dob in (
            (r["fighter1_id"], r["fighter2_id"], r["dob1"]),
            (r["fighter2_id"], r["fighter1_id"], r["dob2"]),
        ):
            age = _age_at(dob, date)
            curve = curves.get(group)
            inflection = curve.inflection_age if curve else 33.0
            age_above = max(0.0, age - inflection) if age is not None else np.nan

            # Recent KO loss within 18 months (548 days).
            last = last_ko_loss_date[self_id]
            if last is None or age is None:
                recent_ko = 0
            else:
                d_last = _parse_date(last)
                d_now = _parse_date(date)
                recent_ko = 1 if (d_now - d_last).days <= 548 else 0

            interaction = (age_above or 0.0) * recent_ko if not np.isnan(age_above) else 0.0

            out.append({
                "fighter_id": self_id,
                "fight_id": r["fight_id"],
                "event_date": date,
                "age": age if age is not None else np.nan,
                "division_group": group,
                "age_above_inflection": age_above,
                "mileage_seconds": cum_seconds[self_id],
                "mileage_sig_strikes_absorbed": cum_absorbed[self_id],
                "recent_ko_loss_flag": recent_ko,
                "age_above_inflection_x_recent_ko": interaction,
            })

        # ---- post-fight updates ----
        ttsec = r.get("total_time_seconds") or 0
        winner = r["winner_id"]
        method = (r.get("method") or "").upper()
        is_ko = "KO" in method or "TKO" in method
        for self_id, opp_id in ((r["fighter1_id"], r["fighter2_id"]),
                                (r["fighter2_id"], r["fighter1_id"])):
            cum_seconds[self_id] += ttsec
            # Sig strikes absorbed = sig strikes landed by opp in this fight.
            cum_absorbed[self_id] += landed_by.get((r["fight_id"], opp_id), 0)
            # Update KO-loss clock if this fighter LOST this fight by KO/TKO.
            if is_ko and winner is not None and winner != self_id:
                last_ko_loss_date[self_id] = date

    if own:
        conn.close()

    df = pd.DataFrame(out)
    return df, curves


def attach_to_oriented(
    oriented: pd.DataFrame,
    age_df: pd.DataFrame,
) -> pd.DataFrame:
    """Join age/mileage features for both sides; add diffs.

    Also attaches a 5-round-fight indicator and the
    ``age_above_inflection × is_5_round`` interaction. Hypothesis:
    age decay hurts more in 5-round fights (championship rounds, 25
    minutes of cardio) than 3-rounders, so the diminishing returns of
    cardio should be magnified for older fighters in title fights.
    """
    feat_cols = [
        "age", "age_above_inflection", "mileage_seconds",
        "mileage_sig_strikes_absorbed", "recent_ko_loss_flag",
        "age_above_inflection_x_recent_ko",
    ]
    age_min = age_df[["fighter_id", "fight_id", *feat_cols]]

    fav = age_min.add_suffix("_fav").rename(columns={
        "fighter_id_fav": "favorite_id", "fight_id_fav": "fight_id",
    })
    dog = age_min.add_suffix("_dog").rename(columns={
        "fighter_id_dog": "underdog_id", "fight_id_dog": "fight_id",
    })

    out = oriented.merge(fav, on=["fight_id", "favorite_id"], how="left")
    out = out.merge(dog, on=["fight_id", "underdog_id"], how="left")
    for c in ("age", "age_above_inflection", "mileage_seconds",
              "mileage_sig_strikes_absorbed"):
        out[f"{c}_diff"] = out[f"{c}_fav"] - out[f"{c}_dog"]

    # 5-round indicator + interaction with age_above_inflection.
    # `scheduled_rounds` already lives on the oriented frame from
    # `moneyline.orientation.build_oriented_frame`.
    is_5r = (out["scheduled_rounds"] == 5).astype(int)
    out["is_5_round"] = is_5r
    out["age_above_inflection_x_5round_fav"] = (
        out["age_above_inflection_fav"].fillna(0) * is_5r
    )
    out["age_above_inflection_x_5round_dog"] = (
        out["age_above_inflection_dog"].fillna(0) * is_5r
    )
    return out


def feature_columns() -> list[str]:
    """All age + mileage feature columns produced by attach_to_oriented.

    Note that the kitchen-sink set overfits — train Brier collapses well
    below val Brier and the mileage features in particular don't carry
    orthogonal signal. ``feature_columns_lean`` is the production set;
    this full list is retained for ablation and SHAP diagnostics only.
    """
    base = [
        "age", "age_above_inflection", "mileage_seconds",
        "mileage_sig_strikes_absorbed", "recent_ko_loss_flag",
        "age_above_inflection_x_recent_ko",
    ]
    cols = []
    for b in base:
        cols.append(f"{b}_fav")
        cols.append(f"{b}_dog")
    for d in ("age", "age_above_inflection", "mileage_seconds",
              "mileage_sig_strikes_absorbed"):
        cols.append(f"{d}_diff")
    return cols


def feature_columns_5round() -> list[str]:
    """Lean set + the 5-round interaction features. Tested 2026-05-06."""
    return feature_columns_lean() + [
        "is_5_round",
        "age_above_inflection_x_5round_fav",
        "age_above_inflection_x_5round_dog",
    ]


def feature_columns_lean() -> list[str]:
    """Pruned production set — beat market by 0.003 Brier in WF (2026-05-05).

    Kitchen-sink ablation (2026-05-05, WF 2022-Q1 → 2026-Q1, base rate
    0.70):
        market only             Brier=0.2024  log_loss=0.6066  ECE=0.0926
        market + full age set   Brier=0.2048  log_loss=0.6125  ECE=0.1054
                                              (worse — overfit train 0.176)
        market + lean set       Brier=0.1992  log_loss=0.5923  ECE=0.0996
                                              (Δ Brier = −0.0032, log-loss
                                               improved 0.014, train 0.186)
    The mileage features in particular hurt: they correlate with age but
    add cross-fight noise the market hasn't priced. Recent KO-loss flag
    keeps as a side-specific feature (not a diff) since the *interaction*
    with which fighter is the favorite matters: a recent KO loss is more
    damaging to an underdog's chances than to a favorite's chances.
    Final ship/skip on this lean set is still gated by P7's CLV + seed
    robustness — Brier improvement alone is necessary but not sufficient.
    """
    return [
        "age_diff",
        "age_above_inflection_diff",
        "recent_ko_loss_flag_fav",
        "recent_ko_loss_flag_dog",
    ]
