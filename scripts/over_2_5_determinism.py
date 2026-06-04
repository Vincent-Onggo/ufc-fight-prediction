"""Phase 2a — determinism check on the over_2_5 cap A/B.

Re-run the same cap A/B with a different XGBoost random_state (default
in models.train_over_under is 42 — switch to 17). Same windows, same
matrix, same calibration; only the seed changes. Compare treatment
ROI to the prior +0.86% to gauge seed sensitivity.

Decision rule per the task brief:
    delta from +0.86% > 1.5pp → seed-luck partly drove it; be cautious
    delta within 1.0pp        → robust to seed
"""

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")

import config
from features.engineer import (
    build_feature_matrix, get_feature_columns,
    impute_with_weight_class_averages,
)
from scripts.walk_forward_backtest import (
    LINE_TYPE_MAP, _fetch_odds_map, _run_window, _bootstrap_roi_ci,
    quarterly_windows, WindowResult,
)
from models.train_over_under import drop_dead_weight_features
from models import train_over_under as tou
from scripts import walk_forward_backtest as wfb
from database.db import get_connection


SEED = 17
ORIGINAL_DEFAULT_PARAMS = tou._default_params


def patched_default_params(model_type: str):
    p = ORIGINAL_DEFAULT_PARAMS(model_type)
    p["random_state"] = SEED
    return p


def aggregate(results):
    total_bets = sum(r.n_bets for r in results)
    total_wagered = sum(r.wagered for r in results)
    total_pnl = sum(r.pnl for r in results)
    all_returns = [x for r in results for x in r.bet_returns]
    overall_roi = (total_pnl / total_wagered * 100) if total_wagered else 0.0
    lo, hi = _bootstrap_roi_ci(np.asarray(all_returns, dtype=float))
    return {
        "n_bets": total_bets,
        "wagered": total_wagered,
        "pnl": total_pnl,
        "roi_pct": overall_roi,
        "roi_ci95_pct": [lo, hi],
        "win_rate": sum(r.wins for r in results) / total_bets if total_bets else 0.0,
        "ev_per_bet": total_pnl / total_bets if total_bets else 0.0,
    }


def run_arm(label, df, feature_cols, odds_map, target, windows):
    print(f"\n[{label}] cap={getattr(config, 'USE_EDGE_CAP', False)} seed={SEED}")
    results = []
    for win_label, w_start, w_end in windows:
        train_df = df[df["event_date"] < w_start]
        win_df = df[(df["event_date"] >= w_start) & (df["event_date"] < w_end)]
        if len(win_df) == 0:
            continue
        res = _run_window(
            train_df=train_df, win_df=win_df,
            feature_cols=feature_cols, target=target, model_type="xgboost",
            odds_map=odds_map, edge_threshold=config.EDGE_THRESHOLD,
            kelly_fraction=config.KELLY_FRACTION, per_bet_cap=0.05,
            max_lines_per_fight=getattr(config, "MAX_LINES_PER_FIGHT", 2),
        )
        res.label = win_label
        results.append(res)
        roi = (res.pnl / res.wagered * 100) if res.wagered else 0.0
        print(f"  {win_label}: bets={res.n_bets:3d} PnL={res.pnl:+8.2f} ROI={roi:+5.1f}%")
    return results


def main():
    t0 = time.time()
    setattr(config, "USE_ELO_FEATURES", False)
    setattr(config, "USE_FIXED_STYLE_CLASH", False)
    setattr(config, "USE_KELLY_TAPER", False)

    target = "over_2_5_rounds"
    print(f"Building canonical legacy matrix; seed override = {SEED}")
    # Patch BOTH bindings: the module-level definition AND the name imported
    # into walk_forward_backtest.py. WF imports `_default_params` directly
    # into its own namespace, so patching only `tou._default_params` is a
    # no-op for the kernel.
    tou._default_params = patched_default_params
    wfb._default_params = patched_default_params

    df = build_feature_matrix(rebuild=False)
    df = impute_with_weight_class_averages(df)
    df = df.dropna(subset=[target]).copy()
    df[target] = df[target].astype(int)
    feature_cols = get_feature_columns(df)
    if getattr(config, "DROP_DEAD_WEIGHT_FEATURES", False):
        feature_cols = drop_dead_weight_features(feature_cols)
    print(f"  features: {len(feature_cols)}")

    conn = get_connection()
    odds_map = _fetch_odds_map(conn, LINE_TYPE_MAP[target])
    conn.close()
    windows = quarterly_windows("2021-01-01", end=None)

    setattr(config, "USE_EDGE_CAP", False)
    base = run_arm("BASELINE seed=17", df, feature_cols, odds_map, target, windows)
    setattr(config, "USE_EDGE_CAP", True)
    treat = run_arm("TREATMENT cap=0.80 seed=17", df, feature_cols, odds_map, target, windows)
    setattr(config, "USE_EDGE_CAP", False)
    tou._default_params = ORIGINAL_DEFAULT_PARAMS
    wfb._default_params = ORIGINAL_DEFAULT_PARAMS

    base_a = aggregate(base)
    treat_a = aggregate(treat)
    delta_pp = treat_a["roi_pct"] - base_a["roi_pct"]

    prior_treat_roi = 0.86
    delta_from_prior = treat_a["roi_pct"] - prior_treat_roi
    if abs(delta_from_prior) > 1.5:
        verdict = "SEED-SENSITIVE — original result partly seed-luck"
    elif abs(delta_from_prior) <= 1.0:
        verdict = "ROBUST — within 1pp of prior"
    else:
        verdict = "MODERATE — between 1.0 and 1.5pp from prior"

    print("\n" + "=" * 72)
    print("Phase 2a — determinism check (seed=17)")
    print("=" * 72)
    print(f"  baseline   ROI={base_a['roi_pct']:+.4f}%  n={base_a['n_bets']}")
    print(f"  treatment  ROI={treat_a['roi_pct']:+.4f}%  n={treat_a['n_bets']}")
    print(f"  Δ pp (treat − base): {delta_pp:+.2f}")
    print(f"  prior treatment ROI (seed=42): +0.86%")
    print(f"  Δ from prior: {delta_from_prior:+.2f} pp")
    print(f"  verdict: {verdict}")

    out = {
        "seed": SEED,
        "prior_seed": 42,
        "prior_treatment_roi_pct": prior_treat_roi,
        "baseline_aggregate": base_a,
        "treatment_aggregate": treat_a,
        "delta_treat_minus_base_pp": delta_pp,
        "delta_from_prior_pp": delta_from_prior,
        "verdict": verdict,
    }
    Path("data/over_2_5_determinism_seed17.json").write_text(
        json.dumps(out, indent=2, default=float))
    print(f"\nWrote data/over_2_5_determinism_seed17.json  ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
