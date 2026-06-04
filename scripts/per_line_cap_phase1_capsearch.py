"""Phase 1 step 4 — counterfactual cap search on over_1_5.

over_3_5 and over_4_5 had ρ > 0.3 (deciles ordered as expected), so the
heavy-favorite pathology isn't dominant — skipping cap on those.

over_1_5 had ρ = +0.067 (deciles unordered) AND top-2 decile PnL = −$7.1k
on a system that nets +$448 — the U-curve pathology (mid deciles
profitable, top deciles loss-making) is the same structural failure the
cap was designed to address on over_2_5. The strict leak rule (total
PnL < 0) doesn't fire only because mid deciles compensate. Cap search
is warranted.

Reads: data/wf_over_1_5_baseline_with_bets.json
Writes: data/wf_over_1_5_cap_search.json (overrides earlier no-op write)
"""

import json
from pathlib import Path

from scripts.per_line_cap_phase1 import cap_search, pick_threshold


def main():
    src = Path("data/wf_over_1_5_baseline_with_bets.json")
    d = json.loads(src.read_text())
    bets = []
    for w in d["windows"]:
        for b in w.get("bets", []):
            bets.append(b)
    print(f"Loaded {len(bets)} baseline bets from over_1_5")

    cap = cap_search(bets)
    print(f"\nbaseline ROI = {cap['baseline_roi_pct']:+.2f}%")
    print(f"  {'thr':>5s} {'drop%':>7s} {'n_kept':>7s} {'wagered':>10s} "
          f"{'pnl':>10s} {'ROI%':>8s} {'Δpp':>7s}")
    for r in cap["rows"]:
        print(f"  {r['threshold']:>5.2f} {r['drop_pct']:>6.1f}% "
              f"{r['n_kept']:>7d} {r['wagered']:>10.0f} {r['pnl']:>+10.0f} "
              f"{r['roi_pct']:>+8.2f} {r['delta_vs_baseline_pp']:>+7.2f}")
    chosen = pick_threshold(cap["rows"])
    print(f"\nchosen round threshold (upper-regime peak): {chosen}")
    cap["chosen_threshold"] = chosen

    Path("data/wf_over_1_5_cap_search.json").write_text(
        json.dumps(cap, indent=2, default=float))
    print("Wrote data/wf_over_1_5_cap_search.json")


if __name__ == "__main__":
    main()
