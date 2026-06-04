"""Phase 2b — year-by-year breakdown for the over_2_5 cap A/B.

Reconstructs ROI per calendar year for both arms from the prior
overnight A/B file. Flags concentration risk if any single year
contributes > 50 % of the total Δ ROI improvement.

Reads:  data/wf_edge_cap_ab.json
Writes: data/over_2_5_year_breakdown.json
"""

import json
from collections import defaultdict
from pathlib import Path


def main():
    d = json.loads(Path("data/wf_edge_cap_ab.json").read_text())

    def _bucket(arm):
        per_year = defaultdict(lambda: {"n_bets": 0, "wagered": 0.0, "pnl": 0.0,
                                        "wins": 0})
        for w in arm["windows"]:
            year = w["label"][:4]
            for b in w.get("bets", []):
                per_year[year]["n_bets"] += 1
                per_year[year]["wagered"] += b["stake"]
                per_year[year]["pnl"] += b["pnl"]
                per_year[year]["wins"] += b["won"]
        out = {}
        for y, v in sorted(per_year.items()):
            roi = (v["pnl"] / v["wagered"] * 100) if v["wagered"] else 0.0
            out[y] = {**v, "roi_pct": roi}
        return out

    base = _bucket(d["baseline"])
    treat = _bucket(d["treatment"])

    years = sorted(set(base) | set(treat))
    rows = []
    total_base_pnl = sum(base[y]["pnl"] for y in years if y in base)
    total_treat_pnl = sum(treat[y]["pnl"] for y in years if y in treat)
    total_delta_pnl = total_treat_pnl - total_base_pnl

    for y in years:
        b = base.get(y, {"n_bets": 0, "wagered": 0.0, "pnl": 0.0, "roi_pct": 0.0})
        t = treat.get(y, {"n_bets": 0, "wagered": 0.0, "pnl": 0.0, "roi_pct": 0.0})
        delta_roi = t["roi_pct"] - b["roi_pct"]
        delta_pnl = t["pnl"] - b["pnl"]
        share = delta_pnl / total_delta_pnl if total_delta_pnl else 0.0
        rows.append({
            "year": y,
            "n_baseline": b["n_bets"], "n_treatment": t["n_bets"],
            "wagered_baseline": b["wagered"], "wagered_treatment": t["wagered"],
            "pnl_baseline": b["pnl"], "pnl_treatment": t["pnl"],
            "roi_baseline_pct": b["roi_pct"], "roi_treatment_pct": t["roi_pct"],
            "delta_roi_pp": delta_roi,
            "delta_pnl": delta_pnl,
            "share_of_total_delta_pnl": share,
        })

    print(f"{'year':>5s} {'nB':>4s} {'nT':>4s} {'wagB':>9s} {'wagT':>9s} "
          f"{'pnlB':>8s} {'pnlT':>8s} {'roiB%':>7s} {'roiT%':>7s} "
          f"{'Δroi':>7s} {'ΔPnL':>9s} {'share':>7s}")
    for r in rows:
        print(f"{r['year']:>5s} {r['n_baseline']:>4d} {r['n_treatment']:>4d} "
              f"{r['wagered_baseline']:>9.0f} {r['wagered_treatment']:>9.0f} "
              f"{r['pnl_baseline']:>+8.0f} {r['pnl_treatment']:>+8.0f} "
              f"{r['roi_baseline_pct']:>+7.2f} {r['roi_treatment_pct']:>+7.2f} "
              f"{r['delta_roi_pp']:>+7.2f} {r['delta_pnl']:>+9.0f} "
              f"{r['share_of_total_delta_pnl']:>+7.1%}")

    max_share_year = max(rows, key=lambda r: abs(r["share_of_total_delta_pnl"]))
    concentration_flag = abs(max_share_year["share_of_total_delta_pnl"]) > 0.50

    print(f"\nTotal Δ PnL = ${total_delta_pnl:+,.0f}")
    print(f"Max single-year share = {max_share_year['year']} "
          f"({max_share_year['share_of_total_delta_pnl']:+.1%})")
    if concentration_flag:
        print("⚠  CONCENTRATION RISK — one year contributes > 50% of total Δ PnL.")
    else:
        print("✓  Improvement reasonably distributed across years.")

    out = {
        "rows": rows,
        "total_baseline_pnl": total_base_pnl,
        "total_treatment_pnl": total_treat_pnl,
        "total_delta_pnl": total_delta_pnl,
        "max_share_year": max_share_year["year"],
        "max_share": max_share_year["share_of_total_delta_pnl"],
        "concentration_risk": concentration_flag,
    }
    Path("data/over_2_5_year_breakdown.json").write_text(
        json.dumps(out, indent=2, default=float))
    print("Wrote data/over_2_5_year_breakdown.json")


if __name__ == "__main__":
    main()
