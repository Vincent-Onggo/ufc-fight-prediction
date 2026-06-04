"""Consolidate Phase 2 verification numbers into a single artefact."""

import json
from pathlib import Path


def main():
    det = json.loads(Path("data/over_2_5_determinism_seed17.json").read_text())
    yr = json.loads(Path("data/over_2_5_year_breakdown.json").read_text())
    bb = json.loads(Path("data/over_2_5_block_bootstrap.json").read_text())

    out = {
        "phase": "Phase 2 — over_2_5 cap verification",
        "date": "2026-04-28",
        "headline_roi_pct_seed42": 0.86,
        "headline_baseline_roi_pct_seed42": -3.90,

        "determinism_2a": {
            "seed": det["seed"],
            "baseline_roi_pct": det["baseline_aggregate"]["roi_pct"],
            "treatment_roi_pct": det["treatment_aggregate"]["roi_pct"],
            "delta_treat_minus_base_pp": det["delta_treat_minus_base_pp"],
            "delta_treatment_from_prior_pp": det["delta_from_prior_pp"],
            "verdict": det["verdict"],
        },

        "year_breakdown_2b": {
            "max_share_year": yr["max_share_year"],
            "max_share": yr["max_share"],
            "concentration_risk": yr["concentration_risk"],
            "rows": yr["rows"],
        },

        "block_bootstrap_2c": {
            "n_resamples": bb["n_resamples"],
            "n_blocks_windows": bb["n_windows"],
            "point_roi_pct": bb["point_roi_pct"],
            "ci95_pct": bb["ci95_pct"],
            "verdict": bb["verdict"],
        },
    }
    Path("data/over_2_5_verification.json").write_text(
        json.dumps(out, indent=2, default=float))
    print(json.dumps(
        {k: out[k] for k in ("determinism_2a", "block_bootstrap_2c")},
        indent=2, default=float))
    print("Wrote data/over_2_5_verification.json")


if __name__ == "__main__":
    main()
