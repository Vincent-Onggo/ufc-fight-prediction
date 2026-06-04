"""Test model performance before ELO features were added.

Hypothesis: The model was profitable before ELO features were introduced,
and ELO features may have introduced noise or overfitting.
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


def get_elo_feature_columns():
    """Return list of ELO-related feature columns."""
    elo_cols = []
    for col in ["elo_f1", "elo_f2", "elo_diff", "elo_prob_f1", "elo_prob_f2"]:
        elo_cols.append(col)
        # Also check for variations
        elo_cols.extend([c for c in [f"prev_{col}", f"avg_{col}", f"recent_{col}"]])
    return elo_cols


def test_without_elo_features(seed: int, df: pd.DataFrame, conn, windows) -> dict:
    """Test model performance without ELO features."""
    console.print(f"\n{'='*60}\nPRE-ELO MODEL TEST SEED={seed}\n{'='*60}")
    
    # Get all feature columns
    all_feature_cols = get_feature_columns(df)
    
    # Identify ELO features
    elo_cols = get_elo_feature_columns()
    elo_cols_present = [col for col in elo_cols if col in all_feature_cols]
    
    console.print(f"Total features: {len(all_feature_cols)}")
    console.print(f"ELO features found: {len(elo_cols_present)}")
    if elo_cols_present:
        console.print(f"ELO features: {elo_cols_present}")
    
    # Create feature set without ELO
    non_elo_features = [col for col in all_feature_cols if col not in elo_cols_present]
    
    if getattr(config, "DROP_DEAD_WEIGHT_FEATURES", False):
        non_elo_features = drop_dead_weight_features(non_elo_features)
    
    console.print(f"Features without ELO: {len(non_elo_features)}")
    
    # Get baseline for comparison
    with open('data/rolling_wf_eval.json', 'r') as f:
        baseline_data = json.load(f)
    
    baseline_results = {}
    
    for line in LINES:
        console.print(f"\n--- {line} ---")
        
        # Get baseline ROI
        baseline_roi = baseline_data['results'][f'seed_{seed}'][line]['aggregate']['mean_roi_unweighted_pct']
        console.print(f"Baseline ROI (with ELO): {baseline_roi:+.2f}%")
        
        # Get odds
        odds_map = _fetch_odds_map(conn, LINE_TYPE_MAP[line])
        
        # Run rolling evaluation without ELO
        quarterly_results = []
        
        for win_label, w_start, w_end in windows:
            train_df = df[df["event_date"] < w_start].copy()
            win_df = df[(df["event_date"] >= w_start) & (df["event_date"] < w_end)].copy()
            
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
                    feature_cols=non_elo_features, target=line, model_type="xgboost",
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
        if quarterly_results:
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
            
            # Calculate z-score
            if std_roi > 0 and total_q > 1:
                z_score = mean_unweighted / (std_roi / (total_q ** 0.5))
            else:
                z_score = 0.0
            
            improvement = mean_unweighted - baseline_roi
            
            console.print(f"Pre-ELO ROI: {mean_unweighted:+.2f}% (z={z_score:+.2f})")
            console.print(f"Improvement vs ELO: {improvement:+.2f}%")
            console.print(f"Profitable quarters: {profitable}/{total_q}")
            
            baseline_results[line] = {
                "pre_elo_roi": mean_unweighted,
                "baseline_roi": baseline_roi,
                "improvement": improvement,
                "z_score": z_score,
                "profitable_quarters": profitable,
                "total_quarters": total_q,
                "total_n_bets": int(ns.sum()),
            }
        else:
            console.print("No valid quarters for evaluation")
            baseline_results[line] = {
                "pre_elo_roi": 0.0,
                "baseline_roi": baseline_roi,
                "improvement": 0.0,
                "z_score": 0.0,
                "profitable_quarters": 0,
                "total_quarters": 0,
                "total_n_bets": 0,
            }
    
    return baseline_results


def main():
    t0 = time.time()
    
    # Config - disable ELO features
    setattr(config, "USE_ELO_FEATURES", False)
    setattr(config, "USE_FIXED_STYLE_CLASH", False)
    setattr(config, "USE_KELLY_TAPER", False)
    
    console.print("Building feature matrix without ELO features...")
    df = build_feature_matrix()
    df = impute_with_weight_class_averages(df)
    
    console.print(f"Feature matrix: {df.shape[0]} fights x {df.shape[1]} columns")
    
    conn = get_connection()
    windows = quarterly_windows(START, end=None)
    console.print(f"Quarters: {len(windows)} from {windows[0][0]} to {windows[-1][0]}")
    
    # Test both seeds
    all_results = {}
    
    for seed in SEEDS:
        patch_seed(seed)
        all_results[f"seed_{seed}"] = test_without_elo_features(seed, df, conn, windows)
    
    restore_params()
    conn.close()
    
    # Save results
    out = {
        "phase": "Pre-ELO performance test",
        "date": str(date.today()),
        "config": {
            "edge_threshold": config.EDGE_THRESHOLD,
            "kelly_fraction": config.KELLY_FRACTION,
            "start": START,
            "n_quarters": len(windows),
            "elo_features_disabled": True,
        },
        "results": all_results,
    }
    
    Path("data/pre_elo_performance_test.json").write_text(json.dumps(out, indent=2, default=float))
    console.print(f"\nTotal runtime: {time.time()-t0:.1f}s")
    console.print("Wrote data/pre_elo_performance_test.json")
    
    return out


if __name__ == "__main__":
    main()
