"""Test Direction 3: Market gap features with rolling walk-forward evaluation.

Tests each feature set independently against keep criteria before stacking.
"""

import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")

import config
from features.engineer import (
    build_feature_matrix, get_feature_columns,
    impute_with_weight_class_averages,
)
from features.market_gap_features import (
    add_market_gap_features, get_market_gap_feature_columns,
    add_referee_finish_rate_residuals,
    add_round_specific_finish_rates,
    add_style_mismatch_features,
)
from models.train_over_under import drop_dead_weight_features
from scripts.walk_forward_backtest import (
    LINE_TYPE_MAP, _fetch_odds_map, quarterly_windows, _run_window,
)
from models import train_over_under as tou
from scripts import walk_forward_backtest as wfb
from database.db import get_connection
from rich.console import Console

console = Console()

SEEDS = (42, 17)
LINES = ("over_1_5_rounds", "over_2_5_rounds")  # Focus on main lines
START = "2021-01-01"

# Original params for patching
ORIGINAL_DEFAULT_PARAMS = tou._default_params


def make_params_for_seed(seed: int):
    def patched(model_type: str):
        p = ORIGINAL_DEFAULT_PARAMS(model_type)
        p["random_state"] = seed
        return p
    return patched


def restore_params():
    tou._default_params = ORIGINAL_DEFAULT_PARAMS
    wfb._default_params = ORIGINAL_DEFAULT_PARAMS


def patch_seed(seed: int):
    p = make_params_for_seed(seed)
    tou._default_params = p
    wfb._default_params = p


def test_feature_set(
    df: pd.DataFrame,
    feature_set_name: str,
    feature_set_func,
    line: str,
    seed: int,
    conn,
    windows
) -> dict:
    """Test a specific feature set with rolling walk-forward."""
    console.print(f"\n  Testing {feature_set_name} for {line}...")
    
    # Apply feature set
    df_test = feature_set_func(df.copy())
    
    # Get feature columns
    feature_cols = get_feature_columns(df_test)
    if getattr(config, "DROP_DEAD_WEIGHT_FEATURES", False):
        feature_cols = drop_dead_weight_features(feature_cols)
    
    # Get odds
    odds_map = _fetch_odds_map(conn, LINE_TYPE_MAP[line])
    
    # Run rolling evaluation
    quarterly_results = []
    
    for win_label, w_start, w_end in windows:
        train_df = df_test[df_test["event_date"] < w_start].copy()
        win_df = df_test[(df_test["event_date"] >= w_start) & (df_test["event_date"] < w_end)].copy()
        
        # Filter for target line
        train_df = train_df.dropna(subset=[line])
        win_df = win_df.dropna(subset=[line])
        
        if len(train_df) < 200 or len(win_df) < 10:
            continue
            
        # No-leakage check
        assert train_df["event_date"].max() < w_start, f"LEAKAGE: train data >= {w_start}"
        
        try:
            res = _run_window(
                train_df=train_df, win_df=win_df,
                feature_cols=feature_cols, target=line, model_type="xgboost",
                odds_map=odds_map, edge_threshold=config.EDGE_THRESHOLD,
                kelly_fraction=config.KELLY_FRACTION, per_bet_cap=0.05,
                max_lines_per_fight=getattr(config, "MAX_LINES_PER_FIGHT", 2),
            )
            
            roi = (res.pnl / res.wagered * 100) if res.wagered else 0.0
            quarterly_results.append({
                "quarter": win_label,
                "n_bets": int(res.n_bets),
                "roi_pct": float(roi),
            })
            
        except Exception as e:
            console.print(f"[yellow]Warning: Failed window {win_label}: {e}[/]")
            continue
    
    # Aggregate results
    if not quarterly_results:
        return {
            "feature_set": feature_set_name,
            "line": line,
            "seed": seed,
            "status": "no_windows",
            "mean_roi_unweighted_pct": 0.0,
            "std_roi_pct": 0.0,
            "profitable_quarters": 0,
            "total_quarters": 0,
            "total_n_bets": 0,
        }
    
    rois = np.array([q["roi_pct"] for q in quarterly_results])
    ns = np.array([q["n_bets"] for q in quarterly_results])
    
    # Unweighted stats
    nonzero = ns > 0
    rois_nz = rois[nonzero]
    if len(rois_nz) > 0:
        mean_unweighted = float(rois_nz.mean())
        std_roi = float(rois_nz.std(ddof=1)) if len(rois_nz) > 1 else 0.0
        profitable = int((rois_nz > 0).sum())
        total_q = int(len(rois_nz))
    else:
        mean_unweighted = std_roi = profitable = total_q = 0
    
    return {
        "feature_set": feature_set_name,
        "line": line,
        "seed": seed,
        "status": "evaluated",
        "mean_roi_unweighted_pct": mean_unweighted,
        "std_roi_pct": std_roi,
        "profitable_quarters": profitable,
        "total_quarters": total_q,
        "total_n_bets": int(ns.sum()),
    }


def main():
    t0 = time.time()
    
    # Config
    setattr(config, "USE_ELO_FEATURES", False)
    setattr(config, "USE_FIXED_STYLE_CLASH", False)
    setattr(config, "USE_KELLY_TAPER", False)
    
    console.print("Building feature matrix for market gap testing...")
    df_base = build_feature_matrix()
    df_base = impute_with_weight_class_averages(df_base)
    
    console.print(f"  Base features: {len(get_feature_columns(df_base))}")
    
    conn = get_connection()
    windows = quarterly_windows(START, end=None)
    console.print(f"  Quarters: {len(windows)} from {windows[0][0]} to {windows[-1][0]}")
    
    # Define feature sets to test
    feature_sets = [
        ("referee_residuals", add_referee_finish_rate_residuals),
        ("round_specific_rates", add_round_specific_finish_rates),
        ("style_mismatch", add_style_mismatch_features),
        ("all_market_gaps", add_market_gap_features),  # Combined
    ]
    
    # Get baseline for comparison
    with open('data/rolling_wf_eval.json', 'r') as f:
        baseline_data = json.load(f)
    
    baseline_roi_42_1_5 = baseline_data['results']['seed_42']['over_1_5_rounds']['aggregate']['mean_roi_unweighted_pct']
    baseline_roi_42_2_5 = baseline_data['results']['seed_42']['over_2_5_rounds']['aggregate']['mean_roi_unweighted_pct']
    
    console.print(f"\nBaseline ROI (seed 42):")
    console.print(f"  over_1_5_rounds: {baseline_roi_42_1_5:+.2f}%")
    console.print(f"  over_2_5_rounds: {baseline_roi_42_2_5:+.2f}%")
    
    # Test all feature sets
    all_results = {}
    
    for seed in SEEDS:
        console.print(f"\n{'='*60}\nMARKET GAP FEATURES TEST SEED={seed}\n{'='*60}")
        patch_seed(seed)
        
        all_results[f"seed_{seed}"] = {}
        
        for line in LINES:
            console.print(f"\n--- {line} ---")
            baseline_roi = baseline_roi_42_1_5 if line == 'over_1_5_rounds' else baseline_roi_42_2_5
            
            line_results = []
            
            for feature_set_name, feature_set_func in feature_sets:
                result = test_feature_set(
                    df_base, feature_set_name, feature_set_func,
                    line, seed, conn, windows
                )
                line_results.append(result)
                
                # Print result
                if result["status"] == "evaluated" and result["total_quarters"] > 0:
                    if result["std_roi_pct"] > 0 and result["total_quarters"] > 1:
                        z_score = result["mean_roi_unweighted_pct"] / (result["std_roi_pct"] / (result["total_quarters"] ** 0.5))
                    else:
                        z_score = 0.0
                    
                    improvement = result["mean_roi_unweighted_pct"] - baseline_roi
                    
                    console.print(
                        f"    {feature_set_name}: ROI={result['mean_roi_unweighted_pct']:+.2f}% "
                        f"(z={z_score:+.2f}), improvement={improvement:+.2f}%, "
                        f"{result['profitable_quarters']}/{result['total_quarters']} Q"
                    )
                else:
                    console.print(f"    {feature_set_name}: {result['status']}")
            
            all_results[f"seed_{seed}"][line] = line_results
    
    restore_params()
    conn.close()
    
    # Save results
    out = {
        "phase": "Direction 3: Market gap features test",
        "date": str(date.today()),
        "config": {
            "edge_threshold": config.EDGE_THRESHOLD,
            "kelly_fraction": config.KELLY_FRACTION,
            "start": START,
            "n_quarters": len(windows),
        },
        "baseline_roi": {
            "over_1_5_rounds": baseline_roi_42_1_5,
            "over_2_5_rounds": baseline_roi_42_2_5,
        },
        "results": all_results,
    }
    
    Path("data/market_gap_features_test.json").write_text(json.dumps(out, indent=2, default=float))
    console.print(f"\nTotal runtime: {time.time()-t0:.1f}s")
    console.print("Wrote data/market_gap_features_test.json")
    
    return out


if __name__ == "__main__":
    main()
