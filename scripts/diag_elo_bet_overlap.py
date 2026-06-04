"""Parts 2 & 3 of the calibration-vs-EV decoupling diagnostic.

Reads per-bet records from data/wf_elo_ab_with_bets.json (produced by
scripts.wf_elo_ab_with_bets) and computes:

Part 2: bet-selection overlap (intersection / baseline-only / treatment-only)
        with ROI and EV/bet for each group.

Part 3: edge-decile breakdown of treatment-arm bets, with Spearman rank
        correlation between edge decile and ROI.

Read-only — no model touched.
"""

import json
from pathlib import Path

import numpy as np


def load_bets(arm_obj):
    """Flatten per-window bets into a single list, tagged with window label."""
    out = []
    for w in arm_obj["windows"]:
        for b in w.get("bets", []):
            b = dict(b)
            b["window"] = w["label"]
            out.append(b)
    return out


def agg(bets):
    if not bets:
        return {"n": 0, "wagered": 0.0, "pnl": 0.0, "roi_pct": 0.0,
                "ev_per_bet": 0.0, "win_rate": 0.0}
    n = len(bets)
    wagered = sum(b["stake"] for b in bets)
    pnl = sum(b["pnl"] for b in bets)
    wins = sum(b["won"] for b in bets)
    return {
        "n": n,
        "wagered": wagered,
        "pnl": pnl,
        "roi_pct": (pnl / wagered * 100) if wagered else 0.0,
        "ev_per_bet": pnl / n,
        "win_rate": wins / n,
    }


def main():
    src = Path("data/wf_elo_ab_with_bets.json")
    d = json.loads(src.read_text())
    base_bets = load_bets(d["baseline"])
    elo_bets = load_bets(d["with_elo"])

    print(f"Loaded {len(base_bets)} baseline bets, {len(elo_bets)} treatment bets")

    # ------------------------------------------------------------------
    # Part 2: overlap
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("PART 2 — Bet-selection overlap")
    print("=" * 78)

    # Identity = (fight_id, side). Note: max_lines_per_fight=2, but in
    # practice a fight has one O/U 2.5 line so the fight_id+side tuple is
    # unique per arm (we'll verify).
    base_keys = set((b["fight_id"], b["side"]) for b in base_bets)
    elo_keys = set((b["fight_id"], b["side"]) for b in elo_bets)
    if len(base_keys) != len(base_bets) or len(elo_keys) != len(elo_bets):
        print(f"  WARN: duplicates in keys "
              f"(base unique={len(base_keys)}/{len(base_bets)}, "
              f"elo unique={len(elo_keys)}/{len(elo_bets)})")

    intersection = base_keys & elo_keys
    base_only = base_keys - elo_keys
    elo_only = elo_keys - base_keys

    union = base_keys | elo_keys
    overlap_pct_of_union = 100.0 * len(intersection) / len(union) if union else 0.0
    overlap_pct_of_baseline = 100.0 * len(intersection) / len(base_keys) if base_keys else 0.0
    overlap_pct_of_elo = 100.0 * len(intersection) / len(elo_keys) if elo_keys else 0.0

    print(f"  Total bets baseline:   {len(base_bets)}")
    print(f"  Total bets treatment:  {len(elo_bets)}")
    print(f"  Intersection (same fight + same side):  {len(intersection)}")
    print(f"  Baseline-only:                          {len(base_only)}")
    print(f"  Treatment-only:                         {len(elo_only)}")
    print(f"  Overlap as % of union:                  {overlap_pct_of_union:.1f}%")
    print(f"  Overlap as % of baseline bets:          {overlap_pct_of_baseline:.1f}%")
    print(f"  Overlap as % of treatment bets:         {overlap_pct_of_elo:.1f}%")

    # ROI per group. Note: a bet that's in the intersection has TWO copies
    # (one in baseline arm, one in treatment), with possibly different
    # stake / pnl because Kelly sized off different probabilities. Report
    # both arm-views for the intersection.
    intersection_baseline_view = [
        b for b in base_bets if (b["fight_id"], b["side"]) in intersection
    ]
    intersection_elo_view = [
        b for b in elo_bets if (b["fight_id"], b["side"]) in intersection
    ]
    base_only_bets = [
        b for b in base_bets if (b["fight_id"], b["side"]) in base_only
    ]
    elo_only_bets = [
        b for b in elo_bets if (b["fight_id"], b["side"]) in elo_only
    ]

    print()
    print(f"  {'group':45s} {'n':>5s}  {'wagered':>10s}  "
          f"{'pnl':>10s}  {'ROI%':>7s}  {'EV/bet':>8s}  {'win%':>6s}")
    for label, lst in [
        ("intersection (baseline arm view)", intersection_baseline_view),
        ("intersection (treatment arm view)", intersection_elo_view),
        ("baseline-only", base_only_bets),
        ("treatment-only", elo_only_bets),
    ]:
        a = agg(lst)
        print(f"  {label:45s} {a['n']:>5d}  {a['wagered']:>10.0f}  "
              f"{a['pnl']:>+10.0f}  {a['roi_pct']:>+7.2f}  "
              f"{a['ev_per_bet']:>+8.3f}  {a['win_rate']*100:>5.1f}%")

    # ------------------------------------------------------------------
    # Part 3: edge-decile on treatment arm
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("PART 3 — Edge-decile breakdown (treatment arm)")
    print("=" * 78)

    edges = np.array([b["edge"] for b in elo_bets])
    if len(edges) < 10:
        print("  Insufficient bets for deciles.")
        return
    # Use rank-based deciles so each bucket has ~equal n.
    order = np.argsort(edges)
    decile_ids = np.empty(len(edges), dtype=int)
    bins = np.array_split(order, 10)
    for d_id, idxs in enumerate(bins):
        decile_ids[idxs] = d_id

    print(f"  {'decile':>6s} {'n':>5s} {'edge_mean':>10s} {'kelly_mean':>11s} "
          f"{'win%':>7s} {'ROI%':>7s} {'EV/bet':>8s}")
    decile_rois = []
    for d_id in range(10):
        sub = [elo_bets[i] for i in range(len(elo_bets)) if decile_ids[i] == d_id]
        a = agg(sub)
        edge_mean = float(np.mean([b["edge"] for b in sub])) if sub else 0.0
        kelly_mean = float(np.mean([b["kelly_frac_applied"] for b in sub])) if sub else 0.0
        decile_rois.append(a["roi_pct"])
        print(f"  {d_id:>6d} {a['n']:>5d} {edge_mean:>+10.4f} {kelly_mean:>11.4f} "
              f"{a['win_rate']*100:>6.1f}% {a['roi_pct']:>+7.2f} {a['ev_per_bet']:>+8.3f}")

    # Spearman rank correlation: rank-of-decile-id vs rank-of-ROI.
    # Decile id is already a rank, so just correlate against ROI ranks.
    deciles_arr = np.arange(10, dtype=float)
    roi_arr = np.array(decile_rois, dtype=float)
    # Rank ROI
    roi_ranks = np.argsort(np.argsort(roi_arr))
    # Spearman ρ = Pearson on the ranks
    if np.std(deciles_arr) > 0 and np.std(roi_ranks) > 0:
        rho = float(np.corrcoef(deciles_arr, roi_ranks)[0, 1])
    else:
        rho = float("nan")
    print(f"\n  Spearman rank correlation (edge decile ↔ ROI): ρ = {rho:+.3f}")
    if rho >= 0.3:
        print("    → monotone: high-edge bets do better than low-edge bets "
              "(edge gate working as intended).")
    elif rho <= -0.3:
        print("    → INVERTED: high-edge bets do WORSE than low-edge bets "
              "(strong sign that high 'edges' are illusory).")
    else:
        print("    → flat / weak (|ρ| < 0.3): edge gate is not separating "
              "winners from losers.")

    # Save the computed groups for downstream review.
    out = {
        "part2": {
            "n_baseline": len(base_bets),
            "n_treatment": len(elo_bets),
            "intersection_n": len(intersection),
            "baseline_only_n": len(base_only),
            "treatment_only_n": len(elo_only),
            "overlap_pct_of_union": overlap_pct_of_union,
            "intersection_baseline_view": agg(intersection_baseline_view),
            "intersection_treatment_view": agg(intersection_elo_view),
            "baseline_only": agg(base_only_bets),
            "treatment_only": agg(elo_only_bets),
        },
        "part3": {
            "spearman_rho": rho,
            "deciles": [
                {"decile": d_id, **agg([elo_bets[i] for i in range(len(elo_bets))
                                         if decile_ids[i] == d_id]),
                 "edge_mean": float(np.mean([b["edge"] for b in elo_bets if decile_ids[elo_bets.index(b)] == d_id]))
                 if [b for b in elo_bets if decile_ids[elo_bets.index(b)] == d_id] else 0.0,
                 } for d_id in range(10)
            ],
        },
    }
    Path("data/elo_bet_overlap_diag.json").write_text(json.dumps(out, indent=2))
    print(f"\n  wrote data/elo_bet_overlap_diag.json")


if __name__ == "__main__":
    main()
