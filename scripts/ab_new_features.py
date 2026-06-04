"""A/B grid: production + each new feature group, then combinations.

Tests:
  baseline:         market + lean age (production, n=5 features)
  + 5round:         baseline + is_5_round + age×5_round (×2 sides)
  + recent_form:    baseline + last3 lean (4 cols)
  + method_eb:      baseline + EB-shrunk method-lean (8 cols)
  + 5round + rf:    baseline + 5round + recent_form
  + 5round + rf + method:  the kitchen-sink-but-shrunk variant

Reports WF Brier + size-weighted ECE + edge=0.10 backtest ROI / gap_rec
/ CI for each combination at seed 42, then re-runs the best on 5 seeds.
"""

from __future__ import annotations

import json

import numpy as np

from moneyline.features.builder import build_moneyline_feature_matrix
from moneyline.features import age as age_mod
from moneyline.features import method as method_mod
from moneyline.features import recent_form as rf_mod
from moneyline.backtest import run_backtest
from moneyline.walk_forward import run_walk_forward, aggregate


def evaluate(df, feature_cols, label: str, seed: int = 42):
    wf = run_walk_forward(df, feature_cols, start="2022-01-01")
    wf_agg = aggregate(wf)
    bundle_lite = type("B", (), {"df": df, "cols": {"_p": feature_cols}})()
    bt = run_backtest(bundle_lite, preset="_p", start="2022-01-01",
                      edge_threshold=0.10, edge_cap=0.80,
                      min_priors=3, seed=seed)
    return {
        "label": label,
        "n_features": len(feature_cols),
        "brier": wf_agg["brier"],
        "log_loss": wf_agg["log_loss"],
        "ece": wf_agg["ece"],
        "train_brier": wf_agg["train_brier"],
        "n_bets": bt["n_bets"],
        "wins": bt["wins"],
        "roi_pct": bt["roi_pct"],
        "pnl": bt["pnl"],
        "gap_rec": bt["gap_rec_mean"],
        "ci_lo": bt["roi_ci95_pct"][0],
        "ci_hi": bt["roi_ci95_pct"][1],
        "max_dd": bt["max_drawdown_pct"],
    }


def main():
    print("[build] feature matrix...")
    bundle = build_moneyline_feature_matrix()
    df = bundle.df

    baseline = bundle.cols["fundamentals"]  # market + lean age
    rounds_cols = ["is_5_round",
                   "age_above_inflection_x_5round_fav",
                   "age_above_inflection_x_5round_dog"]
    rf_cols = rf_mod.feature_columns_lean()
    method_eb_cols = method_mod.feature_columns_lean()  # already EB-shrunk

    cells = [
        ("baseline (prod)", baseline),
        ("+ 5round_x_age", baseline + rounds_cols),
        ("+ recent_form lean", baseline + rf_cols),
        ("+ method_eb lean", baseline + method_eb_cols),
        ("+ 5round + rf", baseline + rounds_cols + rf_cols),
        ("+ all three", baseline + rounds_cols + rf_cols + method_eb_cols),
    ]

    print(f"\n{'label':25s}  {'feats':5s}  {'Brier':>6s}  {'lglos':>6s}  "
          f"{'ECE':>5s}  {'tr_br':>5s}  {'n_bets':>6s}  {'ROI%':>7s}  "
          f"{'gap_rec':>7s}  {'CI lo':>7s}  {'CI hi':>7s}  {'maxDD':>5s}")
    print("-" * 130)
    results = []
    for label, cols in cells:
        res = evaluate(df, cols, label)
        results.append(res)
        print(f"{label:25s}  {res['n_features']:5d}  "
              f"{res['brier']:.4f}  {res['log_loss']:.4f}  "
              f"{res['ece']:.3f}  {res['train_brier']:.3f}  "
              f"{res['n_bets']:6d}  {res['roi_pct']:+6.2f}%  "
              f"{res['gap_rec']:+.4f}  "
              f"{res['ci_lo']:+6.2f}  {res['ci_hi']:+6.2f}  "
              f"{res['max_dd']:5.1f}")

    with open("data/moneyline_ab_new_features.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print("\nsaved → data/moneyline_ab_new_features.json")

    # Identify best by ROI
    best = max(results, key=lambda r: r["roi_pct"])
    print(f"\nbest single-seed ROI: '{best['label']}' at {best['roi_pct']:+.2f}%")


if __name__ == "__main__":
    main()
