"""Phase 0: re-run the edge-decile analysis on the BASELINE arm.

If baseline shows the same non-monotone pattern → leak generalizes,
proceed to Phase 1. If not → stop.
"""

import json
from pathlib import Path

import numpy as np


def main():
    src = Path("data/wf_elo_ab_with_bets.json")
    d = json.loads(src.read_text())
    base_bets = []
    for w in d["baseline"]["windows"]:
        for b in w.get("bets", []):
            b = dict(b)
            b["window"] = w["label"]
            base_bets.append(b)
    print(f"Baseline bets: {len(base_bets)}")

    edges = np.array([b["edge"] for b in base_bets])
    order = np.argsort(edges)
    decile_ids = np.empty(len(edges), dtype=int)
    bins = np.array_split(order, 10)
    for did, idxs in enumerate(bins):
        decile_ids[idxs] = did

    out_rows = []
    print(f"\n  {'decile':>6s} {'n':>5s} {'edge_mean':>10s} {'kelly_mean':>11s} "
          f"{'win%':>7s} {'ROI%':>7s} {'EV/bet':>9s}")
    for did in range(10):
        sub = [base_bets[i] for i in range(len(base_bets)) if decile_ids[i] == did]
        n = len(sub)
        wagered = sum(b["stake"] for b in sub)
        pnl = sum(b["pnl"] for b in sub)
        wins = sum(b["won"] for b in sub)
        roi = (pnl / wagered * 100) if wagered else 0.0
        ev = pnl / n if n else 0.0
        wr = wins / n if n else 0.0
        edge_m = float(np.mean([b["edge"] for b in sub]))
        kelly_m = float(np.mean([b["kelly_frac_applied"] for b in sub]))
        out_rows.append({"decile": did, "n": n, "edge_mean": edge_m,
                         "kelly_mean": kelly_m, "win_rate": wr,
                         "roi_pct": roi, "ev_per_bet": ev,
                         "wagered": wagered, "pnl": pnl})
        print(f"  {did:>6d} {n:>5d} {edge_m:>+10.4f} {kelly_m:>11.4f} "
              f"{wr*100:>6.1f}% {roi:>+7.2f} {ev:>+9.3f}")

    deciles_arr = np.arange(10, dtype=float)
    roi_arr = np.array([r["roi_pct"] for r in out_rows], dtype=float)
    roi_ranks = np.argsort(np.argsort(roi_arr))
    rho = float(np.corrcoef(deciles_arr, roi_ranks)[0, 1])
    print(f"\n  Spearman ρ (edge decile ↔ ROI): {rho:+.3f}")

    top2_pnl = sum(r["pnl"] for r in out_rows if r["decile"] >= 8)
    bot2_pnl = sum(r["pnl"] for r in out_rows if r["decile"] <= 1)
    print(f"  Deciles 8-9 PnL: ${top2_pnl:+,.0f}")
    print(f"  Deciles 0-1 PnL: ${bot2_pnl:+,.0f}")

    proceed = (rho < 0.3) and (top2_pnl < 0)
    print(f"\n  Decision: {'PROCEED to Phase 1' if proceed else 'STOP — leak does not generalize'}")

    Path("data/phase0_baseline_deciles.json").write_text(json.dumps({
        "n_bets": len(base_bets),
        "spearman_rho": rho,
        "top2_pnl": top2_pnl,
        "bot2_pnl": bot2_pnl,
        "proceed_to_phase1": proceed,
        "deciles": out_rows,
    }, indent=2))


if __name__ == "__main__":
    main()
