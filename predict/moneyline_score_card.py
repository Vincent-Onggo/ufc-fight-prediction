"""Score upcoming fight cards with the moneyline model.

Mirrors the totals score-card flow but for moneyline predictions. The
production feature set is small (closing market + age_diff +
age_above_inflection_diff + recent_ko_loss_flag_fav + _dog) so inference
needs only a tiny per-fighter DB query, not a rebuild of the full
feature matrix.

Card JSON schema:
    {
      "event_date": "2026-05-25",
      "fights": [
        {
          "fighter1": "Islam Makhachev",
          "fighter2": "Justin Gaethje",
          "fighter1_odds": -240,
          "fighter2_odds": 195
        },
        ...
      ]
    }

Output per fight (Rich table): predicted P(fav wins), no-vig market
P(fav), edge, recommended Kelly stake, edge-cap status, top
contributing feature directions.

Usage:
    python -m predict.moneyline_score_card --card examples/upcoming.json
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

import config
from database.db import get_connection
from features.feature_config import EXCLUDED_METHODS
from moneyline.features.age import (
    division_group, _age_at, _parse_date,
    DeclineCurve,
)
from predict.kelly import (
    american_to_decimal, fractional_kelly, no_vig_probabilities,
    simultaneous_kelly_fractions,
)


console = Console()
SAVED_PATH = os.path.join(config.MODELS_DIR, "moneyline.pkl")


def load_bundle(path: str = SAVED_PATH) -> dict[str, Any]:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No moneyline bundle at {path}. Run `python -m train_moneyline` first."
        )
    with open(path, "rb") as f:
        return pickle.load(f)


def _normalize_name(s: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace. Lets us match
    'Saint-Denis' against the DB's 'Saint Denis', 'O'Malley' against
    'OMalley', etc."""
    import re, unicodedata
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.lower()
    # Drop apostrophes entirely (not -> space) so "Lone'er" -> "loneer"
    # and "O'Malley" -> "omalley" match their unpunctuated DB spellings.
    s = re.sub(r"['’ʼ`]+", "", s)
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _resolve_fighter_id(conn, name: str) -> str | None:
    n = name.strip().lower()
    row = conn.execute(
        "SELECT fighter_id, name FROM fighters WHERE LOWER(name) = ?", (n,)
    ).fetchone()
    if row:
        return row["fighter_id"]
    # Loose match
    rows = conn.execute(
        "SELECT fighter_id, name FROM fighters WHERE LOWER(name) LIKE ?",
        (f"%{n}%",),
    ).fetchall()
    if len(rows) == 1:
        return rows[0]["fighter_id"]
    # Normalized + token-set match: handles punctuation ('Saint-Denis' vs
    # 'Saint Denis') and surname-first variants ('Weili Zhang' vs 'Zhang
    # Weili').
    target_tokens = set(_normalize_name(name).split())
    if not target_tokens:
        return None
    all_rows = conn.execute("SELECT fighter_id, name FROM fighters").fetchall()
    matches = [
        r["fighter_id"] for r in all_rows
        if set(_normalize_name(r["name"]).split()) == target_tokens
    ]
    if len(matches) == 1:
        return matches[0]
    return None


def _fighter_weight_class(conn, fighter_id: str) -> str | None:
    """Most recent weight class the fighter competed at (best heuristic
    for inferring an upcoming fight's class without an explicit field)."""
    row = conn.execute(
        """SELECT f.weight_class
             FROM fights f
            WHERE (f.fighter1_id = ? OR f.fighter2_id = ?)
              AND f.weight_class IS NOT NULL
            ORDER BY f.event_date DESC
            LIMIT 1""",
        (fighter_id, fighter_id),
    ).fetchone()
    return row["weight_class"] if row else None


def _fighter_dob_and_division(conn, fighter_id: str) -> tuple[str | None, str]:
    row = conn.execute(
        """SELECT fi.dob, f.weight_class
             FROM fighters fi
             LEFT JOIN fights f ON fi.fighter_id IN (f.fighter1_id, f.fighter2_id)
            WHERE fi.fighter_id = ?
            ORDER BY f.event_date DESC
            LIMIT 1""",
        (fighter_id,),
    ).fetchone()
    if not row:
        return None, "unknown"
    return row["dob"], division_group(row["weight_class"])


def _count_priors(conn, fighter_id: str, before_date: str) -> int:
    """Number of UFC fights for `fighter_id` strictly before `before_date`."""
    return conn.execute(
        "SELECT COUNT(*) FROM fights "
        " WHERE (fighter1_id = ? OR fighter2_id = ?) "
        "   AND event_date < ?",
        (fighter_id, fighter_id, before_date),
    ).fetchone()[0]


def _has_recent_ko_loss(conn, fighter_id: str, before_date: str, days: int = 548) -> int:
    excluded_sql = ",".join(f"'{m}'" for m in EXCLUDED_METHODS)
    rows = conn.execute(
        f"""SELECT event_date, method, winner_id
              FROM fights
             WHERE event_date < ?
               AND (fighter1_id = ? OR fighter2_id = ?)
               AND COALESCE(method,'') NOT IN ({excluded_sql})
             ORDER BY event_date DESC""",
        (before_date, fighter_id, fighter_id),
    ).fetchall()
    cutoff = (
        datetime.fromisoformat(before_date) - pd.Timedelta(days=days)
    ).strftime("%Y-%m-%d")
    for r in rows:
        r = dict(r)
        if r["event_date"] < cutoff:
            break
        method = (r["method"] or "").upper()
        if "KO" not in method and "TKO" not in method:
            continue
        if r["winner_id"] is not None and r["winner_id"] != fighter_id:
            return 1
    return 0


def compute_inference_features(
    conn,
    fighter_id_fav: str,
    fighter_id_dog: str,
    event_date: str,
    p_fav_no_vig: float,
    decline_curves: dict[str, DeclineCurve],
) -> dict[str, float]:
    """Build the production feature vector for a single fight."""
    dob_fav, group_fav = _fighter_dob_and_division(conn, fighter_id_fav)
    dob_dog, group_dog = _fighter_dob_and_division(conn, fighter_id_dog)
    age_fav = _age_at(dob_fav, event_date) if dob_fav else None
    age_dog = _age_at(dob_dog, event_date) if dob_dog else None

    def _above_inflection(age: float | None, group: str) -> float:
        if age is None:
            return 0.0
        c = decline_curves.get(group)
        if not c:
            return 0.0
        infl = c.inflection_age if hasattr(c, "inflection_age") else c["inflection_age"]
        return max(0.0, age - infl)

    age_diff = (age_fav - age_dog) if (age_fav and age_dog) else 0.0
    above_diff = _above_inflection(age_fav, group_fav) - _above_inflection(age_dog, group_dog)
    recent_fav = _has_recent_ko_loss(conn, fighter_id_fav, event_date)
    recent_dog = _has_recent_ko_loss(conn, fighter_id_dog, event_date)

    return {
        "p_fav_no_vig": float(p_fav_no_vig),
        "age_diff": float(age_diff),
        "age_above_inflection_diff": float(above_diff),
        "recent_ko_loss_flag_fav": int(recent_fav),
        "recent_ko_loss_flag_dog": int(recent_dog),
    }


def _orient_pair(
    f1_name: str, f2_name: str, f1_odds: int, f2_odds: int
) -> tuple[str, str, int, int, float, float]:
    p1, p2 = no_vig_probabilities(f1_odds, f2_odds)
    if p1 >= p2:
        return f1_name, f2_name, f1_odds, f2_odds, p1, p2
    return f2_name, f1_name, f2_odds, f1_odds, p2, p1


def score_card(
    card: dict[str, Any], bundle: dict[str, Any],
    bankroll: float = 1000.0,
) -> list[dict[str, Any]]:
    """Score a card. Returns one dict per fight."""
    # Moneyline uses a tighter edge gate than totals — 5% bets are mostly
    # noise on this market; real signal lives at 10%+ (see
    # config.MONEYLINE_EDGE_THRESHOLD docstring + data/moneyline_edge_sweep_high.json).
    edge_thr = getattr(config, "MONEYLINE_EDGE_THRESHOLD", 0.10)
    cap = getattr(config, "EDGE_CAP_MAX_MODEL_P", 0.80)
    kelly_frac = getattr(config, "MONEYLINE_KELLY_FRACTION", 1 / 6)
    min_priors = getattr(config, "MONEYLINE_MIN_PRIORS", 3)
    excluded_weight_groups = tuple(
        getattr(config, "MONEYLINE_EXCLUDED_WEIGHT_GROUPS", ())
    )
    # Pickem guard: when the market has no clear favorite, the fav/dog
    # orientation collapses to input-order and the model's prediction
    # becomes unstable. Abstain inside this band.
    pickem_band = getattr(config, "MONEYLINE_PICKEM_BAND", 0.03)
    feature_cols = bundle["feature_cols"]
    model = bundle["model"]
    calibrator = bundle.get("calibrator")
    curves_dict = bundle.get("decline_curves", {})

    conn = get_connection()
    try:
        out = []
        for fight in card["fights"]:
            fav_name, dog_name, fav_odds, dog_odds, p_fav, p_dog = _orient_pair(
                fight["fighter1"], fight["fighter2"],
                int(fight["fighter1_odds"]), int(fight["fighter2_odds"]),
            )
            fav_id = _resolve_fighter_id(conn, fav_name)
            dog_id = _resolve_fighter_id(conn, dog_name)
            row: dict[str, Any] = {
                "fav": fav_name, "dog": dog_name,
                "fav_odds": fav_odds, "dog_odds": dog_odds,
                "market_p_fav": p_fav,
            }
            if fav_id is None or dog_id is None:
                row["error"] = "fighter not in DB"
                out.append(row)
                continue

            # Low-prior guard. Track the count for both sides so we can
            # show it in the rendered output regardless of whether the
            # bet is abstained for this reason or another.
            n_fav_priors = _count_priors(conn, fav_id, card["event_date"])
            n_dog_priors = _count_priors(conn, dog_id, card["event_date"])
            row["n_fav_priors"] = n_fav_priors
            row["n_dog_priors"] = n_dog_priors

            # Weight-class guard. Use the most recent class either fighter
            # competed at as the heuristic for the upcoming fight's class.
            from moneyline.segments import weight_class_group
            wc_for_fight = (
                _fighter_weight_class(conn, fav_id)
                or _fighter_weight_class(conn, dog_id)
            )
            wc_grp = weight_class_group(wc_for_fight)
            row["weight_class"] = wc_for_fight
            row["wc_group"] = wc_grp
            wc_excluded = wc_grp in excluded_weight_groups

            pickem_hit = abs(p_fav - 0.5) < pickem_band

            feats = compute_inference_features(
                conn, fav_id, dog_id, card["event_date"], p_fav, curves_dict,
            )
            X = np.array([[feats[c] for c in feature_cols]], dtype=float)
            raw = model.predict_proba(X)[:, 1]
            p_model_fav = float(calibrator.predict(raw)[0]) if calibrator is not None else float(raw[0])

            edge_fav = p_model_fav - p_fav
            edge_dog = (1 - p_model_fav) - p_dog
            disable_dog = bool(getattr(config, "MONEYLINE_DISABLE_DOG_BETS", False))
            side = None
            if edge_fav > edge_thr and edge_fav >= edge_dog:
                side = "FAV"; p_side = p_model_fav; close = p_fav; odds = fav_odds
            elif (not disable_dog) and edge_dog > edge_thr and edge_dog > edge_fav:
                side = "DOG"; p_side = 1 - p_model_fav; close = p_dog; odds = dog_odds

            # Guards fire AFTER pick selection so diagnostic output still
            # shows the would-be bet, just with stake=0 and a reason.
            low_priors_hit = (
                min_priors > 0
                and (n_fav_priors < min_priors or n_dog_priors < min_priors)
            )
            edge_cap_hit = side is not None and p_side > cap
            qualifies = not (
                side is None or edge_cap_hit or low_priors_hit
                or wc_excluded or pickem_hit
            )

            row.update({
                "model_p_fav": p_model_fav,
                "edge_fav": edge_fav,
                "edge_dog": edge_dog,
                "rec_side": side,
                "edge_cap_hit": edge_cap_hit,
                "low_priors_hit": low_priors_hit,
                "wc_excluded": wc_excluded,
                "pickem_hit": pickem_hit,
                "stake": 0.0,  # filled in by the staking pass below
                "features": feats,
                # Internal staking inputs (kept off the rendered table).
                "_qualifies": qualifies,
                "_p_side": p_side if qualifies else None,
                "_odds": odds if qualifies else None,
            })
            out.append(row)

        _size_card(out, bankroll, kelly_frac)
        return out
    finally:
        conn.close()


def _size_card(rows: list[dict[str, Any]], bankroll: float, kelly_frac: float) -> None:
    """Assign stakes to qualifying bets, in place.

    With ``config.USE_SIMULTANEOUS_KELLY`` (default), all of a card's
    qualifying bets are sized *jointly* so total exposure matches the
    growth-optimal book rather than stacking N independent single-bet
    Kelly stakes (which over-bets a simultaneously-settling card). Falls
    back to per-bet fractional Kelly when the flag is off.
    """
    bets = [r for r in rows if r.get("_qualifies")]
    if not bets:
        return

    use_joint = getattr(config, "USE_SIMULTANEOUS_KELLY", True)
    if use_joint and len(bets) >= 2:
        max_total = getattr(config, "MAX_CARD_KELLY_EXPOSURE", None)
        fracs = simultaneous_kelly_fractions(
            [b["_p_side"] for b in bets],
            [american_to_decimal(b["_odds"]) for b in bets],
            fraction=kelly_frac,
            max_per_bet=0.05,
            max_total=max_total,
        )
        for r, f in zip(bets, fracs):
            r["stake"] = bankroll * f
    else:
        for r in bets:
            k = fractional_kelly(
                r["_p_side"], american_to_decimal(r["_odds"]), kelly_frac
            )
            r["stake"] = bankroll * k


def render(rows: list[dict[str, Any]]) -> None:
    table = Table(title="Moneyline picks", show_lines=True)
    for col in ("matchup", "priors\n(fav/dog)", "market p_fav", "model p_fav",
                "edge", "bet on", "stake", "status"):
        table.add_column(col)
    for r in rows:
        if "error" in r:
            table.add_row(
                f"{r['fav']} vs {r['dog']}",
                "—", f"{r['market_p_fav']:.3f}",
                "—", "—", "—", "—", r["error"],
            )
            continue
        # Resolve "FAV"/"DOG" to actual fighter names for the bet-on
        # column (saves confusion vs the internal fav/dog labeling).
        if r["rec_side"] == "FAV":
            bet_on = r["fav"]
            edge_disp = f"{r['edge_fav']:+.3f}"
        elif r["rec_side"] == "DOG":
            bet_on = r["dog"]
            edge_disp = f"{r['edge_dog']:+.3f}"
        else:
            bet_on = "no bet"
            edge_disp = "—"
        # Status precedence: wc_excluded > pickem > low_priors > capped > ok > no bet.
        if r.get("wc_excluded"):
            status = f"WC SKIP ({r.get('wc_group', '?')})"
        elif r.get("pickem_hit"):
            status = "PICKEM SKIP"
        elif r.get("low_priors_hit"):
            status = "LOW PRIORS"
        elif r.get("edge_cap_hit"):
            status = "CAPPED"
        elif r["rec_side"]:
            status = "ok"
        else:
            status = "—"
        table.add_row(
            f"{r['fav']} vs {r['dog']}",
            f"{r.get('n_fav_priors', '?')}/{r.get('n_dog_priors', '?')}",
            f"{r['market_p_fav']:.3f}",
            f"{r['model_p_fav']:.3f}",
            edge_disp,
            bet_on,
            f"${r['stake']:.2f}" if r["stake"] > 0 else "—",
            status,
        )
    console.print(table)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--card", required=True, help="Card JSON (see module docstring).")
    ap.add_argument("--bankroll", type=float, default=1000.0)
    args = ap.parse_args()

    bundle = load_bundle()
    with open(args.card) as f:
        card = json.load(f)
    rows = score_card(card, bundle, bankroll=args.bankroll)
    render(rows)


if __name__ == "__main__":
    main()
