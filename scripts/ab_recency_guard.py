"""A/B grid: recency weights × low-prior guard."""
import json

import numpy as np

import config
from moneyline.features.builder import build_moneyline_feature_matrix
from moneyline.backtest import run_backtest
from moneyline.walk_forward import run_walk_forward, aggregate


def run_combo(use_recency: bool, min_priors: int, bundle, seed: int = 42):
    config.MONEYLINE_USE_RECENCY_WEIGHTS = use_recency
    # WF Brier with the chosen training policy
    wf = run_walk_forward(bundle.df, bundle.cols["fundamentals"],
                          start="2022-01-01")
    wf_agg = aggregate(wf)
    # Backtest at edge=0.10 with guard
    bt = run_backtest(bundle, preset="fundamentals", start="2022-01-01",
                      edge_threshold=0.10, edge_cap=0.80,
                      min_priors=min_priors, seed=seed)
    return {
        "use_recency": use_recency,
        "min_priors": min_priors,
        "brier": wf_agg["brier"],
        "log_loss": wf_agg["log_loss"],
        "ece": wf_agg["ece"],
        "n_bets": bt["n_bets"],
        "wins": bt["wins"],
        "roi_pct": bt["roi_pct"],
        "pnl": bt["pnl"],
        "gap_rec": bt["gap_rec_mean"],
        "ci_lo": bt["roi_ci95_pct"][0],
        "ci_hi": bt["roi_ci95_pct"][1],
        "max_dd": bt["max_drawdown_pct"],
    }


# Build features once — they don't depend on training policy.
print("[build] feature matrix...")
bundle = build_moneyline_feature_matrix()

cells = []
for use_recency in (False, True):
    for min_priors in (0, 3):
        cells.append(run_combo(use_recency, min_priors, bundle))

# Pretty
hdr = ("recency", "guard", "Brier", "logloss", "ECE", "n_bets",
       "ROI%", "PnL", "gap_rec", "CI lo", "CI hi", "max DD")
print()
print(f"{'recency':>8s}  {'guard':>5s}  {'Brier':>6s}  {'lglos':>6s}  "
      f"{'ECE':>5s}  {'n_bets':>6s}  {'ROI%':>7s}  {'PnL':>9s}  "
      f"{'gap_rec':>7s}  {'CI lo':>7s}  {'CI hi':>7s}  {'maxDD':>5s}")
print("-" * 102)
for c in cells:
    rec = "ON" if c["use_recency"] else "off"
    grd = f"≥{c['min_priors']}" if c["min_priors"] else "off"
    print(f"{rec:>8s}  {grd:>5s}  {c['brier']:.4f}  {c['log_loss']:.4f}  "
          f"{c['ece']:.3f}  {c['n_bets']:6d}  {c['roi_pct']:+6.2f}%  "
          f"${c['pnl']:+8.0f}  {c['gap_rec']:+.4f}  "
          f"{c['ci_lo']:+6.2f}  {c['ci_hi']:+6.2f}  {c['max_dd']:5.1f}")

with open("data/moneyline_ab_recency_guard.json", "w") as f:
    json.dump({"cells": cells}, f, indent=2, default=str)
print("\nsaved → data/moneyline_ab_recency_guard.json")
