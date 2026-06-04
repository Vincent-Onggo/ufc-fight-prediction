"""Phase 2c — block-bootstrap WF ROI CI on the over_2_5 cap treatment.

Resamples the 21 quarterly windows with replacement (block bootstrap;
each window block keeps its full bet stream + outcomes). Computes ROI
on each resample as sum(pnl)/sum(wagered)*100. 5000 resamples;
2.5/97.5 percentiles for a 95 % CI.

This block-bootstraps over windows rather than over individual bets,
which is the right granularity given that bets within a quarter are
correlated (same trained model, same window) — bet-level bootstrapping
ignores that and gives an artificially tight CI.

Reads:  data/wf_edge_cap_ab.json
Writes: data/over_2_5_block_bootstrap.json
"""

import json
from pathlib import Path

import numpy as np


def main():
    d = json.loads(Path("data/wf_edge_cap_ab.json").read_text())
    treat_windows = d["treatment"]["windows"]

    block_summaries = []
    for w in treat_windows:
        wagered = sum(b["stake"] for b in w.get("bets", []))
        pnl = sum(b["pnl"] for b in w.get("bets", []))
        block_summaries.append({"label": w["label"], "wagered": wagered, "pnl": pnl})

    n_windows = len(block_summaries)
    wagered_arr = np.array([b["wagered"] for b in block_summaries])
    pnl_arr = np.array([b["pnl"] for b in block_summaries])

    point_roi = (pnl_arr.sum() / wagered_arr.sum() * 100) if wagered_arr.sum() else 0.0

    n_resamples = 5000
    rng = np.random.default_rng(42)
    rois = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.integers(0, n_windows, size=n_windows)
        w = wagered_arr[idx].sum()
        p = pnl_arr[idx].sum()
        rois[i] = (p / w * 100) if w > 0 else 0.0
    lo = float(np.quantile(rois, 0.025))
    hi = float(np.quantile(rois, 0.975))
    median = float(np.quantile(rois, 0.5))

    print(f"Block-bootstrap (window-level), 5000 resamples, n_windows={n_windows}")
    print(f"  point ROI:     {point_roi:+.4f}%")
    print(f"  median:        {median:+.4f}%")
    print(f"  95% CI:        [{lo:+.4f}%, {hi:+.4f}%]")

    # Decision rule:
    if lo > -1.0 and hi > 3.0:
        verdict = "MEANINGFULLY POSITIVE — CI lower > -1% and upper > +3%"
    elif lo < -2.0:
        verdict = "NOT YET PROFITABLE — CI lower < -2%; cap helps but not enough"
    else:
        verdict = "BORDERLINE — between strict bounds"
    print(f"  verdict: {verdict}")

    out = {
        "n_windows": n_windows,
        "n_resamples": n_resamples,
        "point_roi_pct": point_roi,
        "ci95_pct": [lo, hi],
        "median_pct": median,
        "verdict": verdict,
        "block_summaries": block_summaries,
    }
    Path("data/over_2_5_block_bootstrap.json").write_text(
        json.dumps(out, indent=2, default=float))
    print("Wrote data/over_2_5_block_bootstrap.json")


if __name__ == "__main__":
    main()
