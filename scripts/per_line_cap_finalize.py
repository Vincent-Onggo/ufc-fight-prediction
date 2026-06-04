"""Finalize Phase 1 — write the per-line cap rollup with all four lines.

Reads:
    - data/wf_edge_cap_ab.json (over_2_5, prior overnight run, SHIPPED)
    - data/wf_edge_cap_per_line_phase1.json (over_1_5/3_5/4_5 baseline+decile)
    - data/wf_over_1_5_cap_search.json (over_1_5 cap counterfactual)
Writes:
    - data/wf_edge_cap_per_line.json
"""

import json
from pathlib import Path


def main():
    out = {
        "phase": "Phase 1 follow-up — per-line edge-cap extension",
        "date": "2026-04-28",
        "rule_summary": (
            "leak ⇔ Spearman ρ < 0.3 AND deciles 8-9 lose materially. "
            "Cap counterfactual confirms or refutes the leak signal."
        ),
        "lines": {},
    }

    # over_2_5 — prior overnight run, SHIPPED.
    d = json.loads(Path("data/wf_edge_cap_ab.json").read_text())
    base = d["baseline"]["aggregate"]
    treat = d["treatment"]["aggregate"]
    out["lines"]["over_2_5_rounds"] = {
        "leak_present": True,
        "status": "SHIPPED (prior overnight run, 2026-04-27)",
        "chosen_threshold": d.get("edge_cap_threshold", 0.80),
        "baseline_roi_pct": base["roi_pct"],
        "treatment_roi_pct": treat["roi_pct"],
        "delta_pp": treat["roi_pct"] - base["roi_pct"],
        "n_baseline": base["n_bets"],
        "n_treatment": treat["n_bets"],
    }

    # over_1_5/3_5/4_5 — Phase 1 follow-up.
    p1 = json.loads(Path("data/wf_edge_cap_per_line_phase1.json").read_text())

    # over_1_5: extra cap-counterfactual confirms NO leak.
    cap1_5 = json.loads(Path("data/wf_over_1_5_cap_search.json").read_text())
    over_1_5 = p1["over_1_5_rounds"]
    out["lines"]["over_1_5_rounds"] = {
        "leak_present": False,
        "status": "NULL — cap counterfactually hurts ROI; no overrides flipped",
        "spearman_rho": over_1_5["decile"]["spearman_rho"],
        "top_2_decile_pnl": over_1_5["decile"]["top2_pnl"],
        "baseline_roi_pct": over_1_5["baseline"]["roi_pct"],
        "n_baseline": over_1_5["baseline"]["n_bets"],
        "cap_counterfactual_at_0_80_roi_pct": next(
            r["roi_pct"] for r in cap1_5["rows"]
            if abs(r["threshold"] - 0.80) < 1e-6
        ),
        "cap_counterfactual_delta_pp_at_0_80": next(
            r["delta_vs_baseline_pp"] for r in cap1_5["rows"]
            if abs(r["threshold"] - 0.80) < 1e-6
        ),
        "interpretation": (
            "Despite ρ=+0.067 and top-2-decile loss of $7.1k, the cap "
            "counterfactual at every threshold reduces baseline ROI of "
            "+0.10% to a negative number. Heavy-favorite over_1_5 bets "
            "are individually profitable — most fights make it past "
            "round 1 — so dropping them is structurally wrong here."
        ),
    }

    # over_3_5
    over_3_5 = p1["over_3_5_rounds"]
    out["lines"]["over_3_5_rounds"] = {
        "leak_present": False,
        "status": "NULL — ρ > 0.3, top deciles profitable; cap not applicable",
        "spearman_rho": over_3_5["decile"]["spearman_rho"],
        "top_2_decile_pnl": over_3_5["decile"]["top2_pnl"],
        "baseline_roi_pct": over_3_5["baseline"]["roi_pct"],
        "n_baseline": over_3_5["baseline"]["n_bets"],
    }

    # over_4_5
    over_4_5 = p1["over_4_5_rounds"]
    out["lines"]["over_4_5_rounds"] = {
        "leak_present": False,
        "status": "NULL — ρ > 0.3; cap not applicable",
        "spearman_rho": over_4_5["decile"]["spearman_rho"],
        "top_2_decile_pnl": over_4_5["decile"]["top2_pnl"],
        "baseline_roi_pct": over_4_5["baseline"]["roi_pct"],
        "n_baseline": over_4_5["baseline"]["n_bets"],
    }

    out["summary"] = {
        "lines_with_leak": ["over_2_5_rounds"],
        "lines_shipped": ["over_2_5_rounds"],
        "lines_marginal": [],
        "lines_null": ["over_1_5_rounds", "over_3_5_rounds", "over_4_5_rounds"],
        "config_dict_overrides_added": [],
        "fallback_threshold": 0.80,
    }

    Path("data/wf_edge_cap_per_line.json").write_text(
        json.dumps(out, indent=2, default=float))
    print(json.dumps(out["summary"], indent=2))
    print("Wrote data/wf_edge_cap_per_line.json")


if __name__ == "__main__":
    main()
