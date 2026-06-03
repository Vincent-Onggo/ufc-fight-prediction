"""Resolve the persistent bet log against actual fight outcomes.

Joins ``data/bet_log.json`` to the UFC database: for each placed bet with a
known fight outcome it computes the realized P/L and the closing-line value
(CLV). Updates the bet log in place (adds ``result``/``realized`` fields)
and prints an aggregate ROI / CLV summary.

CLV definition (this script):
    placement_nv = placement no-vig P(bet side) captured when the bet was
                   recorded (requires both over/under odds at placement —
                   logs written before 2026-04-18 may not have this).
    closing_nv   = no-vig P(bet side) derived from the ``odds_rounds``
                   snapshot for the same (fight, line). This snapshot is
                   BFO's closing line.
    clv_pp       = (closing_nv - placement_nv) * 100

Positive CLV = the market moved toward our side after we bet, i.e. we got
a better price than close. CLV is the true skill signal; realized ROI at
n<300 is dominated by variance.

Warning gate (used by ``predict.score_card``): over the last 50 resolved
bets with computable CLV, run a one-sided t-test H0: mean CLV <= 0. If
p > 0.1 (cannot reject unprofitable), flag the model as not beating the
closing line.

Usage:
    python -m scripts.resolve_bet_log
    python -m scripts.resolve_bet_log --dry-run
"""

import argparse
import json
import os
import sys
from typing import Any

import numpy as np

import config
from database.db import get_connection
from predict.kelly import american_to_decimal, no_vig_probabilities


LINE_TO_LINETYPE = {
    "1.5": "over_under_1.5",
    "2.5": "over_under_2.5",
    "3.5": "over_under_3.5",
    "4.5": "over_under_4.5",
}


def _parse_fight_name(fight: str) -> tuple[str, str] | None:
    if " vs " not in fight:
        return None
    a, b = fight.split(" vs ", 1)
    return a.strip(), b.strip()


def _lookup_fight(conn, fighter_a: str, fighter_b: str) -> dict[str, Any] | None:
    row = conn.execute(
        """
        SELECT f.fight_id, f.total_time_seconds, f.finish_round, f.method,
               f.result, f.winner_id,
               f1.name AS f1_name, f2.name AS f2_name,
               f.event_date
          FROM fights f
          JOIN fighters f1 ON f.fighter1_id = f1.fighter_id
          JOIN fighters f2 ON f.fighter2_id = f2.fighter_id
         WHERE (LOWER(f1.name) = LOWER(?) AND LOWER(f2.name) = LOWER(?))
            OR (LOWER(f1.name) = LOWER(?) AND LOWER(f2.name) = LOWER(?))
         ORDER BY f.event_date DESC
         LIMIT 1
        """,
        (fighter_a, fighter_b, fighter_b, fighter_a),
    ).fetchone()
    return dict(row) if row else None


def _bet_outcome(side: str, line: float, total_time_seconds: int | None,
                 method: str | None) -> str | None:
    if total_time_seconds is None:
        return None
    if method and any(k in method.upper() for k in ("NC", "DQ", "OVERTURNED")):
        return "push"
    threshold = line * 300.0
    went_over = total_time_seconds > threshold
    if side.upper() == "OVER":
        return "win" if went_over else "loss"
    if side.upper() == "UNDER":
        return "loss" if went_over else "win"
    return None


def _realized_profit(result: str, stake: float, american_odds: int) -> float:
    if result == "push":
        return 0.0
    if result == "loss":
        return -stake
    if result == "win":
        dec = american_to_decimal(american_odds)
        return stake * (dec - 1.0)
    return 0.0


def _closing_no_vig_on_side(conn, fight_id: str, line: str, side: str) -> float | None:
    """Look up the closing ``odds_rounds`` snapshot and return the no-vig
    probability on the side of the bet.

    Returns None if the snapshot is missing or one leg is null.
    """
    line_type = LINE_TO_LINETYPE.get(str(line))
    if line_type is None:
        return None
    row = conn.execute(
        "SELECT over_odds, under_odds FROM odds_rounds "
        "WHERE fight_id = ? AND line_type = ? LIMIT 1",
        (fight_id, line_type),
    ).fetchone()
    if not row:
        return None
    r = dict(row)
    over_odds = r.get("over_odds")
    under_odds = r.get("under_odds")
    if over_odds is None or under_odds is None:
        return None
    p_over_nv, p_under_nv = no_vig_probabilities(over_odds, under_odds)
    return p_over_nv if side.upper() == "OVER" else p_under_nv


def _moneyline_outcome(bet: dict, fight_row: dict) -> str | None:
    """Resolve a moneyline bet's win/loss against the fight's winner_id.

    The bet's `side` field is expected to be either:
      * an explicit fighter name (matched by lowered exact-or-contains), or
      * the literal string "favorite" / "underdog" — in which case we
        consult the closing moneyline to identify the favorite at close
        and resolve from there. (Pre-fight `placement_favorite_id` is
        preferred when present, since the favorite at placement may
        differ from the close.)

    Returns "win" / "loss" / "push" / None (None when undecidable).
    """
    method = (fight_row.get("method") or "").upper()
    if any(k in method for k in ("NC", "DQ", "OVERTURNED")):
        return "push"
    winner_id = fight_row.get("winner_id")
    if not winner_id:
        return None  # draw with no winner

    side = (bet.get("side") or "").strip()
    side_lower = side.lower()
    f1_id = fight_row["fighter1_id"]
    f2_id = fight_row["fighter2_id"]
    f1_name = (fight_row.get("f1_name") or "").lower()
    f2_name = (fight_row.get("f2_name") or "").lower()

    bet_fighter_id: str | None = None
    if side_lower in ("favorite", "fav", "underdog", "dog"):
        # Prefer the placement-time favorite id stored on the bet; fall
        # back to the closing-line favorite for legacy logs.
        fav_id = bet.get("placement_favorite_id") or bet.get("favorite_id")
        if not fav_id:
            return None
        if side_lower in ("favorite", "fav"):
            bet_fighter_id = fav_id
        else:
            bet_fighter_id = f2_id if fav_id == f1_id else f1_id
    else:
        # Match the side string to a fighter name.
        if side_lower == f1_name or side_lower in f1_name or f1_name in side_lower:
            bet_fighter_id = f1_id
        elif side_lower == f2_name or side_lower in f2_name or f2_name in side_lower:
            bet_fighter_id = f2_id
        else:
            return None

    return "win" if winner_id == bet_fighter_id else "loss"


def _moneyline_no_vig_on_side(
    conn,
    fight_id: str,
    bet_fighter_id: str,
) -> float | None:
    """Closing no-vig P(bet side) from `odds_moneyline`."""
    row = conn.execute(
        "SELECT fighter1_id, fighter2_id, fighter1_odds, fighter2_odds "
        "FROM odds_moneyline WHERE fight_id = ? LIMIT 1",
        (fight_id,),
    ).fetchone()
    if not row:
        return None
    r = dict(row)
    if r["fighter1_odds"] is None or r["fighter2_odds"] is None:
        return None
    p1, p2 = no_vig_probabilities(r["fighter1_odds"], r["fighter2_odds"])
    return p1 if r["fighter1_id"] == bet_fighter_id else p2


def _placement_no_vig(bet: dict) -> float | None:
    """Extract placement no-vig P(bet side) from a bet record.

    Prefers the explicit ``placement_no_vig_prob`` field (new logs). Falls
    back to recomputing from ``book_over_odds`` / ``book_under_odds`` if
    both sides were captured. Returns None for pre-update logs that only
    have the bet-side odds.
    """
    explicit = bet.get("current_no_vig_prob")
    if explicit is not None:
        return float(explicit)
    # Look at most recent history entry with both sides captured.
    hist = bet.get("history", [])
    for h in reversed(hist):
        if h.get("placement_no_vig_prob") is not None:
            return float(h["placement_no_vig_prob"])
        oo = h.get("book_over_odds")
        uo = h.get("book_under_odds")
        if oo is not None and uo is not None:
            p_over_nv, p_under_nv = no_vig_probabilities(oo, uo)
            return p_over_nv if bet.get("side", "").upper() == "OVER" else p_under_nv
    return None


def _tstat_one_sided(values: np.ndarray) -> tuple[float, float]:
    """One-sided t-test H0: mean <= 0. Returns (t, p)."""
    n = len(values)
    if n < 2:
        return float("nan"), float("nan")
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    if sd == 0:
        return float("inf") if mean > 0 else 0.0, 0.0 if mean > 0 else 1.0
    t = mean / (sd / np.sqrt(n))
    # Upper-tail p from t distribution via survival function.
    from scipy.stats import t as t_dist
    p = float(t_dist.sf(t, df=n - 1))
    return float(t), p


def _bootstrap_mean_ci(
    values: np.ndarray, n_resamples: int = 5000, alpha: float = 0.05
) -> tuple[float, float]:
    if len(values) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(values), size=(n_resamples, len(values)))
    means = values[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2))
    hi = float(np.quantile(means, 1 - alpha / 2))
    return lo, hi


def resolve(log_path: str, dry_run: bool = False) -> dict[str, Any]:
    with open(log_path) as f:
        log = json.load(f)

    bets = log.get("bets", {})
    conn = get_connection()

    summary: dict[str, Any] = {
        "total": 0,
        "resolved": 0,
        "wins": 0,
        "losses": 0,
        "pushes": 0,
        "unresolved": 0,
        "stake_total": 0.0,
        "profit_total": 0.0,
        "clv_values_pp": [],
        "clv_unavailable_count": 0,
        # Per-model-type stratification — moneyline and totals each get
        # their own CLV / PnL streams so the rolling-window gate can
        # evaluate them independently. Older logs without `model_type`
        # default to "totals", preserving prior behavior.
        # Forward calibration stream: model probability on the bet side vs
        # realized win/loss (pushes excluded). Historical bet-set
        # calibration can't be measured at n=80 (see
        # data/calibration_plan.md Phase 0/2); this accumulates the real-n
        # answer as bets resolve. model_p / won are parallel lists.
        "calibration": {"model_p": [], "won": []},
        "by_type": {
            "totals": {
                "n": 0, "wins": 0, "losses": 0, "pushes": 0,
                "stake_total": 0.0, "profit_total": 0.0,
                "clv_values_pp": [],
                "cal_model_p": [], "cal_won": [],
            },
            "moneyline": {
                "n": 0, "wins": 0, "losses": 0, "pushes": 0,
                "stake_total": 0.0, "profit_total": 0.0,
                "clv_values_pp": [],
                "cal_model_p": [], "cal_won": [],
            },
        },
    }

    for key, bet in bets.items():
        summary["total"] += 1

        placed = bet.get("placed")
        names = _parse_fight_name(bet.get("fight", ""))
        if not names:
            summary["unresolved"] += 1
            continue

        existing_result = bet.get("result")
        if existing_result and existing_result not in ("win", "loss", "push"):
            summary["unresolved"] += 1
            continue

        fight_row = _lookup_fight(conn, *names)
        if not fight_row:
            summary["unresolved"] += 1
            continue

        model_type = (bet.get("model_type") or "totals").lower()

        if model_type == "moneyline":
            # Moneyline path: outcome from winner_id, CLV from odds_moneyline.
            outcome = _moneyline_outcome(bet, fight_row)
            if outcome is None:
                summary["unresolved"] += 1
                continue
            # Closing no-vig prob on the bet side requires resolving which
            # fighter the side refers to.
            side = (bet.get("side") or "").strip().lower()
            f1_id = fight_row["fighter1_id"]
            f2_id = fight_row["fighter2_id"]
            f1_name = (fight_row.get("f1_name") or "").lower()
            f2_name = (fight_row.get("f2_name") or "").lower()
            if side in ("favorite", "fav", "underdog", "dog"):
                fav_id = bet.get("placement_favorite_id") or bet.get("favorite_id")
                if side in ("favorite", "fav"):
                    bet_fighter_id = fav_id
                else:
                    bet_fighter_id = f2_id if fav_id == f1_id else f1_id
            elif side == f1_name or side in f1_name or f1_name in side:
                bet_fighter_id = f1_id
            elif side == f2_name or side in f2_name or f2_name in side:
                bet_fighter_id = f2_id
            else:
                bet_fighter_id = None
            closing_nv = (
                _moneyline_no_vig_on_side(
                    conn, fight_row["fight_id"], bet_fighter_id
                ) if bet_fighter_id else None
            )
            placement_nv = bet.get("placement_no_vig_prob")
            if placement_nv is None:
                placement_nv = _placement_no_vig(bet)
            elif isinstance(placement_nv, (int, float)):
                placement_nv = float(placement_nv)
            extra = {
                "winner_id": fight_row.get("winner_id"),
                "method": fight_row.get("method"),
                "bet_fighter_id": bet_fighter_id,
            }
        else:
            # Totals path (existing behavior preserved verbatim).
            if fight_row.get("total_time_seconds") is None:
                summary["unresolved"] += 1
                continue
            outcome = _bet_outcome(
                bet["side"], float(bet["line"]),
                fight_row["total_time_seconds"], fight_row.get("method"),
            )
            if outcome is None:
                summary["unresolved"] += 1
                continue
            placement_nv = _placement_no_vig(bet)
            closing_nv = _closing_no_vig_on_side(
                conn, fight_row["fight_id"], bet["line"], bet["side"],
            )
            extra = {
                "total_time_seconds": fight_row["total_time_seconds"],
                "method": fight_row.get("method"),
            }

        # Realized P/L (only if user actually placed the bet with a stake).
        stake = float(placed.get("stake", 0.0)) if placed else 0.0
        placed_odds = placed.get("odds") if placed else bet.get("current_odds")
        pnl = _realized_profit(outcome, stake, placed_odds) if stake > 0 else 0.0

        if placement_nv is not None and closing_nv is not None:
            clv_pp = (closing_nv - placement_nv) * 100.0
        else:
            clv_pp = None
            summary["clv_unavailable_count"] += 1

        realized = {
            "fight_id": fight_row["fight_id"],
            "model_type": model_type,
            **extra,
            "outcome": outcome,
            "stake": stake,
            "placed_odds": placed_odds,
            "placement_no_vig_prob": (
                round(placement_nv, 6) if placement_nv is not None else None
            ),
            "closing_no_vig_prob": (
                round(closing_nv, 6) if closing_nv is not None else None
            ),
            "clv_pp": round(clv_pp, 4) if clv_pp is not None else None,
            "clv_reason": None if clv_pp is not None else (
                "no_closing_odds" if placement_nv is not None
                else ("no_placement_both_sides" if closing_nv is not None
                      else "both_missing")
            ),
            "pnl": round(pnl, 2),
        }

        bet["result"] = outcome
        bet["realized"] = realized

        summary["resolved"] += 1
        summary[{"win": "wins", "loss": "losses", "push": "pushes"}[outcome]] += 1

        bucket = summary["by_type"].setdefault(model_type, {
            "n": 0, "wins": 0, "losses": 0, "pushes": 0,
            "stake_total": 0.0, "profit_total": 0.0,
            "clv_values_pp": [],
            "cal_model_p": [], "cal_won": [],
        })
        bucket["n"] += 1
        bucket[{"win": "wins", "loss": "losses", "push": "pushes"}[outcome]] += 1

        if outcome != "push" and stake > 0:
            summary["stake_total"] += stake
            summary["profit_total"] += pnl
            bucket["stake_total"] += stake
            bucket["profit_total"] += pnl
        if clv_pp is not None:
            summary["clv_values_pp"].append(clv_pp)
            bucket["clv_values_pp"].append(clv_pp)

        # Forward calibration: model prob on the bet side vs realized win.
        # Pushes carry no calibration signal. `current_model_prob` is the
        # model's probability for the side actually bet (set by the score
        # cards when the bet was logged).
        model_p = bet.get("current_model_prob")
        if model_p is not None and outcome in ("win", "loss"):
            won_int = 1 if outcome == "win" else 0
            summary["calibration"]["model_p"].append(float(model_p))
            summary["calibration"]["won"].append(won_int)
            bucket.setdefault("cal_model_p", []).append(float(model_p))
            bucket.setdefault("cal_won", []).append(won_int)

    conn.close()

    if not dry_run:
        with open(log_path, "w") as f:
            json.dump(log, f, indent=2)

    return summary


def _print_clv_block(label: str, clv_vals: np.ndarray) -> None:
    """Print CLV summary for a labeled stream (overall, totals, or moneyline)."""
    if len(clv_vals) == 0:
        return
    mean_clv = float(clv_vals.mean())
    med_clv = float(np.median(clv_vals))
    pos_pct = float((clv_vals > 0).mean() * 100)
    print(f"{label} CLV (n={len(clv_vals)}): mean={mean_clv:+.2f}pp  "
          f"median={med_clv:+.2f}pp  positive={pos_pct:.0f}%")
    for window in (30, 50):
        if len(clv_vals) < window:
            continue
        recent = clv_vals[-window:]
        t, p = _tstat_one_sided(recent)
        lo, hi = _bootstrap_mean_ci(recent)
        verdict = "beating close" if p < 0.1 and lo > 0 else "inconclusive/negative"
        print(f"  {label} rolling-{window}: mean={recent.mean():+.2f}pp  "
              f"t={t:+.2f}  p={p:.3f}  95% CI=[{lo:+.2f}, {hi:+.2f}]pp  [{verdict}]")


def _print_calibration_block(
    label: str, model_p: np.ndarray, won: np.ndarray
) -> None:
    """Print forward calibration for a stream: aggregate over/under-confidence
    (mean predicted vs realized hit rate) and, at adequate n, binned ECE.

    The aggregate gap is the robust number at low n; the bins are noisy until
    the stream is large (the same n-bound that made historical bet-set ECE
    unmeasurable — see data/calibration_plan.md)."""
    n = len(model_p)
    if n == 0:
        return
    mp = np.asarray(model_p, dtype=float)
    w = np.asarray(won, dtype=float)
    mean_pred, hit = float(mp.mean()), float(w.mean())
    gap = mean_pred - hit
    conf = ("over-confident" if gap > 0.02 else
            "under-confident" if gap < -0.02 else "well-calibrated")
    print(f"{label} calibration (n={n}): mean_pred={mean_pred:.3f}  "
          f"hit_rate={hit:.3f}  gap={gap:+.3f}  [{conf}]")
    if n >= 20:
        nb = max(1, min(5, n // 8))
        edges = np.quantile(mp, np.linspace(0, 1, nb + 1))
        edges[0], edges[-1] = 0.0, 1.0 + 1e-9
        ece = 0.0
        for i in range(nb):
            m = (mp >= edges[i]) & (mp < edges[i + 1])
            if m.sum() == 0:
                continue
            bp, ba = float(mp[m].mean()), float(w[m].mean())
            ece += m.sum() / n * abs(bp - ba)
            print(f"    pred~{bp:.3f}: hit={ba:.3f}  n={int(m.sum())}")
        print(f"    live ECE≈{ece:.3f} (noisy until n is large)")


def _print_summary(s: dict[str, Any]) -> None:
    print(f"bets in log:        {s['total']}")
    print(f"resolved:           {s['resolved']}  "
          f"(wins={s['wins']}  losses={s['losses']}  pushes={s['pushes']})")
    print(f"unresolved:         {s['unresolved']}")
    if s["stake_total"] > 0:
        roi = s["profit_total"] / s["stake_total"] * 100
        print(f"stake total:        ${s['stake_total']:.2f}")
        print(f"profit total:       ${s['profit_total']:+.2f}")
        print(f"ROI:                {roi:+.1f}%")

    clv_vals = np.asarray(s["clv_values_pp"], dtype=float)
    if len(clv_vals) == 0:
        print("CLV:                (none computable — need both-side placement odds + closing snapshot)")
        if s["clv_unavailable_count"]:
            print(f"  CLV unavailable for {s['clv_unavailable_count']} resolved bet(s).")
    else:
        _print_clv_block("overall", clv_vals)

    cal = s.get("calibration", {})
    if cal.get("model_p"):
        _print_calibration_block("overall", cal["model_p"], cal["won"])

    # Per-model-type breakdown (CLV is meaningful per-type since the
    # totals and moneyline markets have different price dynamics).
    for mtype, bucket in s.get("by_type", {}).items():
        if bucket["n"] == 0:
            continue
        print(f"\n[{mtype}] resolved={bucket['n']}  "
              f"(W/L/P={bucket['wins']}/{bucket['losses']}/{bucket['pushes']})")
        if bucket["stake_total"] > 0:
            r = bucket["profit_total"] / bucket["stake_total"] * 100
            print(f"  stake=${bucket['stake_total']:.2f}  "
                  f"pnl=${bucket['profit_total']:+.2f}  ROI={r:+.1f}%")
        bv = np.asarray(bucket["clv_values_pp"], dtype=float)
        if len(bv):
            _print_clv_block(f"  [{mtype}]", bv)
        if bucket.get("cal_model_p"):
            _print_calibration_block(
                f"  [{mtype}]", bucket["cal_model_p"], bucket["cal_won"])

    if s["clv_unavailable_count"]:
        print(f"  CLV unavailable for {s['clv_unavailable_count']} resolved bet(s) "
              "(pre-update logs without both-side placement odds).")


def check_clv_gate(
    log_path: str | None = None,
    window: int = 50,
    p_threshold: float = 0.1,
    model_type: str | None = None,
) -> dict[str, Any]:
    """Summary used by ``predict.score_card`` to gate live recommendations.

    When ``model_type`` is given (``"totals"`` or ``"moneyline"``), only
    bets with a matching ``realized.model_type`` are considered. The
    moneyline model uses a 30-bet rolling window (per spec) — the totals
    model has historically used 50.

    Returns a dict with keys:
        ``available`` — bool: were there enough CLV points to evaluate?
        ``n``, ``mean_pp``, ``t``, ``p``, ``ci_lo_pp``, ``ci_hi_pp``
        ``beating_close`` — bool: True only if p < p_threshold AND CI lo > 0.
    """
    if log_path is None:
        log_path = os.path.join(config.DATA_DIR, "bet_log.json")
    if not os.path.exists(log_path):
        return {"available": False, "reason": "no_log"}

    with open(log_path) as f:
        log = json.load(f)

    bets = list(log.get("bets", {}).values())
    clv_vals: list[float] = []
    for b in bets:
        r = b.get("realized") or {}
        v = r.get("clv_pp")
        if v is None:
            continue
        if model_type is not None:
            # Pre-update logs have no model_type — treat as 'totals'.
            bt = (r.get("model_type") or "totals").lower()
            if bt != model_type:
                continue
        clv_vals.append(float(v))
    if len(clv_vals) < window:
        return {
            "available": False,
            "reason": f"need_{window}_resolved_bets_with_clv",
            "n": len(clv_vals),
            "model_type": model_type,
        }

    recent = np.asarray(clv_vals[-window:], dtype=float)
    t, p = _tstat_one_sided(recent)
    lo, hi = _bootstrap_mean_ci(recent)
    return {
        "available": True,
        "model_type": model_type,
        "n": int(len(recent)),
        "mean_pp": float(recent.mean()),
        "t": float(t),
        "p": float(p),
        "ci_lo_pp": float(lo),
        "ci_hi_pp": float(hi),
        "beating_close": bool(p < p_threshold and lo > 0),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--log",
        default=os.path.join(config.DATA_DIR, "bet_log.json"),
        help="Path to bet_log.json (default: data/bet_log.json).",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Compute + print summary but do not write back to the log.",
    )
    args = parser.parse_args()

    if not os.path.exists(args.log):
        print(f"No bet log at {args.log}", file=sys.stderr)
        sys.exit(1)

    summary = resolve(args.log, dry_run=args.dry_run)
    _print_summary(summary)
