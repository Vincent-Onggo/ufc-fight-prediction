"""Direction 2: Sub-segment edge search.

Hypothesis: model has zero edge on average but non-zero edge in specific 
conditions, washed out in aggregate.

Pre-specified cuts (multiple-testing discipline):
- Main event 5-round vs prelim 3-round  
- Heavy favorite (close < -250) vs pick-em (close ±125) vs heavy dog
- Weight class buckets (FLW-LW / WW-MW / LHW-HW)
- Rematch vs first meeting
- Days-since-last-fight buckets for both fighters
"""

import json
import sys
import time
from datetime import date
from pathlib import Path
from typing import Dict, List, Tuple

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
SMALL_QUARTER_THRESHOLD = 20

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


def create_segment_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create pre-specified segment features."""
    console.print("[bold]Creating segment features...[/]")
    
    df = df.copy()
    
    # 1. Main event vs prelim (based on scheduled_rounds)
    df["segment_main_event"] = df.get("scheduled_rounds", 3) == 5
    df["segment_prelim"] = df.get("scheduled_rounds", 3) == 3
    
    # 2. Betting odds segments (need closing odds)
    if "close_odds_f1" in df.columns and "close_odds_f2" in df.columns:
        # Convert to American odds if needed and get favorite
        df["segment_heavy_favorite"] = ((df["close_odds_f1"] < -250) | (df["close_odds_f2"] < -250))
        df["segment_pick_em"] = ((df["close_odds_f1"].between(-125, 125)) & (df["close_odds_f2"].between(-125, 125)))
        df["segment_heavy_dog"] = ((df["close_odds_f1"] > 200) | (df["close_odds_f2"] > 200))
    else:
        # Fallback: use ELO difference if odds not available
        if "elo_diff" in df.columns:
            df["segment_heavy_favorite"] = df["elo_diff"].abs() > 100
            df["segment_pick_em"] = df["elo_diff"].abs() <= 50
            df["segment_heavy_dog"] = False  # Can't determine from ELO alone
        else:
            console.print("[yellow]Warning: No odds or ELO data for betting segments[/]")
            df["segment_heavy_favorite"] = False
            df["segment_pick_em"] = False  
            df["segment_heavy_dog"] = False
    
    # 3. Weight class buckets
    def map_weight_class(weight_class):
        if pd.isna(weight_class):
            return "unknown"
        weight_class = str(weight_class).lower()
        if any(w in weight_class for w in ["flyweight", "bantamweight"]):
            return "FLW-LW"
        elif any(w in weight_class for w in ["featherweight", "lightweight"]):
            return "FLW-LW" 
        elif any(w in weight_class for w in ["welterweight", "middleweight"]):
            return "WW-MW"
        elif any(w in weight_class for w in ["light heavyweight", "heavyweight"]):
            return "LHW-HW"
        else:
            return "other"
    
    if "weight_class" in df.columns:
        df["segment_weight_bucket"] = df["weight_class"].apply(map_weight_class)
    else:
        df["segment_weight_bucket"] = "unknown"
    
    # 4. Rematch vs first meeting
    if "rematch" in df.columns:
        df["segment_rematch"] = df["rematch"] == True
    else:
        df["segment_rematch"] = False
    
    # 5. Days since last fight buckets
    def bucket_days_since(days):
        if pd.isna(days):
            return "unknown"
        days = float(days)
        if days <= 30:
            return "0-30_days"
        elif days <= 90:
            return "31-90_days" 
        elif days <= 180:
            return "91-180_days"
        else:
            return "180+_days"
    
    if "days_since_last_fight_f1" in df.columns:
        df["segment_days_since_f1"] = df["days_since_last_fight_f1"].apply(bucket_days_since)
    else:
        df["segment_days_since_f1"] = "unknown"
        
    if "days_since_last_fight_f2" in df.columns:
        df["segment_days_since_f2"] = df["days_since_last_fight_f2"].apply(bucket_days_since)
    else:
        df["segment_days_since_f2"] = "unknown"
    
    # Show segment distributions
    console.print("  Segment distributions:")
    segment_cols = [c for c in df.columns if c.startswith("segment_")]
    for col in segment_cols[:10]:  # Limit output
        if df[col].dtype == 'object':
            dist = df[col].value_counts()
            console.print(f"    {col}: {dict(dist)}")
        else:
            dist = df[col].value_counts()
            console.print(f"    {col}: {dict(dist)}")
    
    return df


def evaluate_segment_cut(
    df: pd.DataFrame,
    segment_col: str,
    segment_value: any,
    line: str,
    feature_cols: List[str],
    odds_map: Dict,
    seed: int,
    windows: List[Tuple]
) -> Dict:
    """Evaluate model performance on a specific segment cut."""
    
    # Filter to segment
    segment_mask = df[segment_col] == segment_value
    segment_df = df[segment_mask].copy()
    
    if len(segment_df) < 200:  # Not enough data
        return {
            "segment": f"{segment_col}={segment_value}",
            "n_fights": len(segment_df),
            "mean_roi_unweighted_pct": 0.0,
            "std_roi_pct": 0.0,
            "profitable_quarters": 0,
            "total_quarters": 0,
            "total_n_bets": 0,
            "status": "insufficient_data"
        }
    
    # Run rolling evaluation on this segment
    quarterly_results = []
    
    for win_label, w_start, w_end in windows:
        train_df = segment_df[segment_df["event_date"] < w_start].copy()
        win_df = segment_df[(segment_df["event_date"] >= w_start) & (segment_df["event_date"] < w_end)].copy()
        
        if len(train_df) < 100 or len(win_df) == 0:
            continue
            
        # No-leakage check
        assert train_df["event_date"].max() < w_start, f"LEAKAGE: train data >= {w_start}"
        
        # Run window evaluation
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
                "small_n_flag": res.n_bets < SMALL_QUARTER_THRESHOLD,
            })
            
        except Exception as e:
            console.print(f"[yellow]Warning: Failed window {win_label} for {segment_col}={segment_value}: {e}[/]")
            continue
    
    # Aggregate results
    if not quarterly_results:
        return {
            "segment": f"{segment_col}={segment_value}",
            "n_fights": len(segment_df),
            "mean_roi_unweighted_pct": 0.0,
            "std_roi_pct": 0.0,
            "profitable_quarters": 0,
            "total_quarters": 0,
            "total_n_bets": 0,
            "status": "no_windows"
        }
    
    rois = np.array([q["roi_pct"] for q in quarterly_results])
    ns = np.array([q["n_bets"] for q in quarterly_results])
    
    # Unweighted stats (only quarters with bets)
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
        "segment": f"{segment_col}={segment_value}",
        "n_fights": len(segment_df),
        "mean_roi_unweighted_pct": mean_unweighted,
        "std_roi_pct": std_roi,
        "profitable_quarters": profitable,
        "total_quarters": total_q,
        "total_n_bets": int(ns.sum()),
        "status": "evaluated"
    }


def run_segment_search(seed: int, df: pd.DataFrame, feature_cols: List[str], conn, windows) -> Dict:
    """Run sub-segment search for one seed."""
    console.print(f"\n{'='*60}\nSUB-SEGMENT SEARCH SEED={seed}\n{'='*60}")
    
    # Get odds maps
    odds_maps = {}
    for line in LINES:
        odds_maps[line] = _fetch_odds_map(conn, LINE_TYPE_MAP[line])
    
    # Define segment cuts to test
    segment_cuts = [
        ("segment_main_event", True),
        ("segment_main_event", False),
        ("segment_weight_bucket", "FLW-LW"),
        ("segment_weight_bucket", "WW-MW"), 
        ("segment_weight_bucket", "LHW-HW"),
        ("segment_rematch", True),
        ("segment_rematch", False),
        ("segment_days_since_f1", "0-30_days"),
        ("segment_days_since_f1", "31-90_days"),
        ("segment_days_since_f1", "91-180_days"),
        ("segment_days_since_f1", "180+_days"),
    ]
    
    # Add betting segments if available
    if "segment_heavy_favorite" in df.columns:
        segment_cuts.extend([
            ("segment_heavy_favorite", True),
            ("segment_pick_em", True),
        ])
    
    results = {}
    
    for line in LINES:
        console.print(f"\n  --- {line} ---")
        results[line] = []
        
        for segment_col, segment_value in segment_cuts:
            # Skip if segment doesn't exist in data
            if segment_col not in df.columns:
                continue
                
            result = evaluate_segment_cut(
                df, segment_col, segment_value, line, 
                feature_cols, odds_maps[line], seed, windows
            )
            results[line].append(result)
            
            # Print result
            if result["status"] == "evaluated" and result["total_quarters"] > 0:
                if result["std_roi_pct"] > 0 and result["total_quarters"] > 1:
                    z_score = result["mean_roi_unweighted_pct"] / (result["std_roi_pct"] / (result["total_quarters"] ** 0.5))
                else:
                    z_score = 0.0
                    
                console.print(
                    f"    {result['segment']}: ROI={result['mean_roi_unweighted_pct']:+.2f}% "
                    f"(z={z_score:.2f}), {result['profitable_quarters']}/{result['total_quarters']} Q, "
                    f"{result['total_n_bets']} bets"
                )
            else:
                console.print(f"    {result['segment']}: {result['status']}")
    
    return results


def main():
    t0 = time.time()
    
    # Config
    setattr(config, "USE_ELO_FEATURES", False)
    setattr(config, "USE_FIXED_STYLE_CLASH", False)
    setattr(config, "USE_KELLY_TAPER", False)
    
    console.print("Building feature matrix with segments...")
    df_full = build_feature_matrix()
    df_full = impute_with_weight_class_averages(df_full)
    df_full = create_segment_features(df_full)
    
    feature_cols = get_feature_columns(df_full)
    if getattr(config, "DROP_DEAD_WEIGHT_FEATURES", False):
        feature_cols = drop_dead_weight_features(feature_cols)
    console.print(f"  Features: {len(feature_cols)}")
    
    conn = get_connection()
    windows = quarterly_windows(START, end=None)
    console.print(f"  Quarters: {len(windows)} from {windows[0][0]} to {windows[-1][0]}")
    
    results = {}
    
    for seed in SEEDS:
        patch_seed(seed)
        results[f"seed_{seed}"] = run_segment_search(seed, df_full, feature_cols, conn, windows)
    
    restore_params()
    conn.close()
    
    # Save results
    out = {
        "phase": "Direction 2: Sub-segment edge search",
        "date": str(date.today()),
        "config": {
            "edge_threshold": config.EDGE_THRESHOLD,
            "kelly_fraction": config.KELLY_FRACTION,
            "start": START,
            "n_quarters": len(windows),
        },
        "results": results,
    }
    
    Path("data/sub_segment_search.json").write_text(json.dumps(out, indent=2, default=float))
    console.print(f"\nTotal runtime: {time.time()-t0:.1f}s")
    console.print("Wrote data/sub_segment_search.json")
    
    return out


if __name__ == "__main__":
    main()
