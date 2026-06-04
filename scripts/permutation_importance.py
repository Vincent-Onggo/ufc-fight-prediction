"""Permutation feature importance on the production WF backtest.

For each feature in the production preset, shuffle the feature column
across rows (within each WF window's val set), retrain, and measure
the Brier degradation. Features whose permutation barely hurts Brier
are dead weight.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from moneyline.features.builder import build_moneyline_feature_matrix
from moneyline.walk_forward import run_walk_forward, aggregate


def baseline_brier(df, cols):
    res = run_walk_forward(df, cols, start="2022-01-01")
    return aggregate(res)["brier"]


def permuted_brier(df, cols, target_col, seed=42):
    rng = np.random.default_rng(seed)
    df_p = df.copy()
    df_p[target_col] = rng.permutation(df_p[target_col].to_numpy())
    res = run_walk_forward(df_p, cols, start="2022-01-01")
    return aggregate(res)["brier"]


def main():
    bundle = build_moneyline_feature_matrix()
    cols = bundle.cols["fundamentals"]
    base = baseline_brier(bundle.df, cols)
    print(f"Baseline WF Brier: {base:.5f}")
    print(f"\n{'feature':35s}  {'permuted Brier':>15s}  {'Δ Brier':>10s}  {'rank':>5s}")
    print("-" * 75)

    deltas = []
    for c in cols:
        b = permuted_brier(bundle.df, cols, c)
        delta = b - base
        deltas.append((c, b, delta))

    deltas.sort(key=lambda x: -x[2])
    for i, (c, b, d) in enumerate(deltas, 1):
        print(f"  {c:35s}  {b:15.5f}  {d:+10.5f}  {i:>5d}")

    out = {"baseline_brier": base, "perturbed": [
        {"feature": c, "permuted_brier": b, "delta_brier": d}
        for c, b, d in deltas
    ]}
    with open("data/moneyline_permutation_importance.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print("\nsaved → data/moneyline_permutation_importance.json")


if __name__ == "__main__":
    main()
