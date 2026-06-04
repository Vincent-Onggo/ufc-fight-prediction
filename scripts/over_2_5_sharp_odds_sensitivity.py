"""Phase 3 — sharp-odds sensitivity on the over_2_5 cap-on treatment.

April audit flagged that archival FanDuel prices may differ from sharp
closes by 20-40 bp. We probe sensitivity by shifting the implied
(vigged) probability on every bet by ±1pp and recomputing realized
PnL — not Kelly-resizing — to bound how much of the +0.86 % ROI is
sensitive to price-source assumptions.

Convention:
    sharp-favorable (+1pp): the true closing line was slightly better
        for us than the recorded archival; implied p drops by 1pp,
        decimal odds rise, winning payout grows.
    sharp-neutral  ( 0pp): replays the recorded result.
    sharp-unfavorable (-1pp): the true closing line was slightly worse;
        implied p rises by 1pp, decimal odds fall, winning payout
        shrinks.

A sweep ±0.5pp swings the +0.86 % to +Xpp/-Ypp signals whether the
cap fix is robust to plausible price-source uncertainty (small swing)
or driven by it (large swing).

Reads:  data/wf_edge_cap_ab.json
Writes: data/sharp_odds_sensitivity.json
"""

import json
from pathlib import Path

from predict.kelly import american_to_decimal


def shifted_pnl(bet, shift_pp):
    """Return PnL with implied probability shifted by `shift_pp` (in pp).

    Positive shift_pp = sharp-favorable = lower implied p (better odds).
    """
    dec = american_to_decimal(bet["american_odds"])
    implied = 1.0 / dec
    new_implied = implied - shift_pp / 100.0
    # Guard against degenerate values.
    if new_implied <= 0.001 or new_implied >= 0.999:
        return bet["pnl"]
    new_dec = 1.0 / new_implied
    new_b_profit = new_dec - 1.0

    if bet["won"]:
        return bet["stake"] * new_b_profit
    return -bet["stake"]


def aggregate(bets, shift_pp):
    wagered = sum(b["stake"] for b in bets)
    pnl = sum(shifted_pnl(b, shift_pp) for b in bets)
    roi = (pnl / wagered * 100) if wagered else 0.0
    return {"shift_pp": shift_pp, "wagered": wagered, "pnl": pnl, "roi_pct": roi}


def main():
    d = json.loads(Path("data/wf_edge_cap_ab.json").read_text())
    bets = []
    for w in d["treatment"]["windows"]:
        for b in w.get("bets", []):
            bets.append(b)
    print(f"Treatment bets: {len(bets)}")

    rows = [aggregate(bets, s) for s in (+1.0, 0.0, -1.0)]
    label_map = {+1.0: "sharp-favorable", 0.0: "sharp-neutral", -1.0: "sharp-unfavorable"}
    print(f"\n{'scenario':>20s} {'shift':>7s} {'wagered':>10s} {'pnl':>10s} {'ROI%':>8s}")
    for r in rows:
        print(f"{label_map[r['shift_pp']]:>20s} {r['shift_pp']:>+6.1f}pp "
              f"{r['wagered']:>10.0f} {r['pnl']:>+10.0f} {r['roi_pct']:>+8.2f}")

    fav = next(r for r in rows if r["shift_pp"] == +1.0)
    neu = next(r for r in rows if r["shift_pp"] == 0.0)
    unf = next(r for r in rows if r["shift_pp"] == -1.0)
    swing = fav["roi_pct"] - unf["roi_pct"]
    delta_fav = fav["roi_pct"] - neu["roi_pct"]
    delta_unf = unf["roi_pct"] - neu["roi_pct"]

    print(f"\nROI swing across ±1pp: {swing:.2f} pp")
    print(f"Δ favorable - neutral:   {delta_fav:+.2f} pp")
    print(f"Δ unfavorable - neutral: {delta_unf:+.2f} pp")

    # Heuristic verdict.
    if swing < 1.5:
        verdict = (
            "ROBUST — sensitivity is small (<1.5pp swing across ±1pp). "
            "ROI gain is not primarily driven by price-source uncertainty."
        )
    elif swing < 4.0:
        verdict = (
            "MODERATE — meaningful price-source sensitivity (1.5-4pp). "
            "Better odds data would tighten the estimate."
        )
    else:
        verdict = (
            "DRIVEN BY PRICE SOURCE — large swing (>4pp). Most of the "
            "headline ROI is conditional on archival-vs-sharp gap; "
            "fixing the data source is the next priority."
        )

    print(f"\nverdict: {verdict}")

    out = {
        "n_bets": len(bets),
        "scenarios": rows,
        "swing_pp": swing,
        "delta_favorable_minus_neutral_pp": delta_fav,
        "delta_unfavorable_minus_neutral_pp": delta_unf,
        "verdict": verdict,
    }
    Path("data/sharp_odds_sensitivity.json").write_text(
        json.dumps(out, indent=2, default=float))
    print("Wrote data/sharp_odds_sensitivity.json")


if __name__ == "__main__":
    main()
