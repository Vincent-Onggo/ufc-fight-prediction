"""Context-feature ablation to isolate which (if any) of the 7 context
features are helping vs hurting.

Configs:
    G1  no context (F1 baseline reproduction)
    G2  + is_womens + is_5_round only (base-rate structural features)
    G3  G2 + card_position + card_position_pct + fights_on_card
        (structural card-shape features, no numbered-PPV / title proxies)
    G4  all 7 context features (= F2)

Uses Config C composite kernel (10-fold OOF + ensemble calibrator + dead-weight drop).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from dataclasses import asdict

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

warnings.filterwarnings("ignore")
sys.path.insert(0, ".")

import config
from features.engineer import (
    build_feature_matrix,
    get_feature_columns,
    impute_with_weight_class_averages,
)
from features.fight_context import get_fight_context_feature_columns
from scripts.sweep_context_and_segment import (
    _xgb_baseline, _EnsembleCalibrator, _venue_referee_cols,
    _fit_single_branch, _run_window, _summarize,
)
from scripts.walk_forward_backtest import (
    LINE_TYPE_MAP, _fetch_odds_map, quarterly_windows,
)


CONFIGS = {
    "G1": ("no context (F1)",
           set()),
    "G2": ("+ is_womens + is_5_round",
           {"is_womens", "is_5_round"}),
    "G3": ("G2 + card_position + pct + size",
           {"is_womens", "is_5_round", "card_position",
            "card_position_pct", "fights_on_card"}),
    "G4": ("all 7 context features (F2)",
           set(get_fight_context_feature_columns())),
}


def _run_config(name, df, feature_cols, odds_map, target, windows):
    print(f"\n=== {name} (feats={len(feature_cols)}) ===", flush=True)
    t0 = time.time()
    results = []
    for label, w_start, w_end in windows:
        train_df = df[df["event_date"] < w_start]
        win_df = df[(df["event_date"] >= w_start) & (df["event_date"] < w_end)]
        res = _run_window(
            train_df, win_df, feature_cols, target, odds_map, mode="single",
        )
        res.label = label
        results.append(res)
        ece_s = f"{res.ece:.4f}" if res.ece is not None else "  nan"
        print(f"  [{label}] ECE={ece_s} bets={res.n_bets} pnl={res.pnl:+.0f} "
              f"[elapsed {time.time()-t0:.0f}s]", flush=True)
    summary = _summarize(results)
    summary["config"] = name
    summary["n_features"] = len(feature_cols)
    summary["runtime_sec"] = time.time() - t0
    return summary, results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="over_2_5_rounds")
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--save", default="data/context_ablation_sweep.json")
    ap.add_argument("--configs", default="G1,G2,G3,G4")
    args = ap.parse_args()

    from database.db import get_connection

    print("Loading feature matrix...", flush=True)
    df = build_feature_matrix()
    df = impute_with_weight_class_averages(df)
    df = df.dropna(subset=[args.target]).copy()
    df[args.target] = df[args.target].astype(int)
    feature_cols_all = get_feature_columns(df)
    vr_cols = _venue_referee_cols(feature_cols_all)
    pruned = [c for c in feature_cols_all if c not in set(vr_cols)]
    all_context = set(get_fight_context_feature_columns())
    base_no_context = [c for c in pruned if c not in all_context]

    conn = get_connection()
    odds_map = _fetch_odds_map(conn, LINE_TYPE_MAP[args.target])
    conn.close()
    windows = quarterly_windows(args.start, args.end)
    print(f"Matrix: {len(df)} fights, base_no_context={len(base_no_context)}, "
          f"{len(windows)} windows, {len(odds_map)} odds-rows", flush=True)

    requested = [c.strip() for c in args.configs.split(",") if c.strip()]
    summaries = []
    per_config_windows = {}

    def _default(o):
        if hasattr(o, "item"):
            return o.item()
        if hasattr(o, "tolist"):
            return o.tolist()
        raise TypeError(f"not serializable: {type(o).__name__}")

    for key in requested:
        if key not in CONFIGS:
            print(f"Unknown config '{key}'; skipping")
            continue
        name, include = CONFIGS[key]
        feats = base_no_context + [c for c in pruned if c in include]
        summary, results = _run_config(
            name, df, feats, odds_map, args.target, windows,
        )
        summary["key"] = key
        summary["context_features"] = sorted(include)
        summaries.append(summary)
        per_config_windows[key] = [
            {k: v for k, v in asdict(r).items()
             if k not in ("bet_returns", "p_aware", "p_blind", "y_win", "fids")}
            for r in results
        ]
        if args.save:
            os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
            with open(args.save, "w") as f:
                json.dump({"summaries": summaries,
                           "per_config_windows": per_config_windows},
                          f, indent=2, default=_default)
            print(f"  saved → {args.save}", flush=True)

    print("\n=== SUMMARY ===")
    for s in summaries:
        gate = f"{s['ece_gate_pass']}/{s['ece_gate_total']}"
        print(f"  {s['key']} {s['config']:35s} feats={s['n_features']:3d} "
              f"ROI={s['roi_pct']:+6.2f}% "
              f"[{s['roi_ci95_pct'][0]:+6.2f},{s['roi_ci95_pct'][1]:+6.2f}]  "
              f"ECE={s['ece_size_weighted']:.4f}  "
              f"Brier={s['brier_size_weighted']:.4f}  gate {gate}  "
              f"bets={s['n_bets']}")


if __name__ == "__main__":
    main()
