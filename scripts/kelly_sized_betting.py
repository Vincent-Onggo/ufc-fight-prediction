"""Kelly sizing implementation for UFC totals betting.

Implements proper Kelly criterion with fractional Kelly and safety constraints
for optimal bankroll management.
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
from predict.kelly import american_to_decimal, no_vig_probabilities
from rich.console import Console

console = Console()

SEEDS = (42, 17)
LINES = ("over_1_5_rounds", "over_2_5_rounds")
START = "2021-01-01"

# Kelly sizing parameters
KELLY_FRACTIONS = [0.25, 0.5, 0.75, 1.0]  # Test different fractional Kelly
MAX_BET_SIZE = 0.05  # Maximum 5% of bankroll per bet
MIN_EDGE_THRESHOLD = 0.02  # Minimum 2% edge to bet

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


def calculate_kelly_fraction(
    model_prob: float,
    book_prob: float,
    american_odds: int,
    kelly_fraction: float = 0.25,
    max_bet: float = 0.05
) -> Tuple[float, float, float]:
    """
    Calculate optimal Kelly fraction for a bet.
    
    Args:
        model_prob: Model's predicted probability
        book_prob: Bookmaker's implied probability (no-vig)
        american_odds: American odds for the bet
        kelly_fraction: Fractional Kelly multiplier (0.25 = quarter Kelly)
        max_bet: Maximum bet size as fraction of bankroll
    
    Returns:
        Tuple of (kelly_fraction, edge, decimal_odds)
    """
    # Calculate edge
    edge = model_prob - book_prob
    
    # Skip if no edge
    if edge <= MIN_EDGE_THRESHOLD:
        return 0.0, edge, 1.0
    
    # Convert American odds to decimal
    decimal_odds = american_to_decimal(american_odds) if american_odds else 1.0 / book_prob
    
    # Calculate Kelly fraction
    # Kelly = (bp - q) / b where b = decimal odds - 1, p = model prob, q = 1 - model prob
    if decimal_odds > 1:
        b = decimal_odds - 1
        p = model_prob
        q = 1 - p
        
        if b > 0:
            kelly = (b * p - q) / b
            # Apply fractional Kelly and cap
            kelly = max(0, kelly * kelly_fraction)
            kelly = min(kelly, max_bet)
        else:
            kelly = 0.0
    else:
        kelly = 0.0
    
    return kelly, edge, decimal_odds


def run_kelly_sized_window(
    train_df: pd.DataFrame,
    win_df: pd.DataFrame,
    feature_cols: List[str],
    target: str,
    odds_map: Dict,
    kelly_fraction: float = 0.25,
    edge_threshold: float = 0.05,
    max_bet: float = 0.05
) -> Dict:
    """Run a single walk-forward window with Kelly sizing."""
    
    # Train model
    result = _run_window(
        train_df=train_df, win_df=win_df,
        feature_cols=feature_cols, target=target, model_type="xgboost",
        odds_map=odds_map, edge_threshold=edge_threshold,
        kelly_fraction=kelly_fraction, per_bet_cap=max_bet,
        max_lines_per_fight=getattr(config, "MAX_LINES_PER_FIGHT", 2),
    )
    
    # Add Kelly sizing analysis
    kelly_analysis = analyze_kelly_sizing(
        win_df, result, target, odds_map, kelly_fraction, max_bet
    )
    
    return {
        "pnl": result.pnl,
        "wagered": result.wagered,
        "n_bets": result.n_bets,
        "win_rate": result.win_rate,
        "kelly_analysis": kelly_analysis
    }


def analyze_kelly_sizing(
    win_df: pd.DataFrame,
    result,
    target: str,
    odds_map: Dict,
    kelly_fraction: float,
    max_bet: float
) -> Dict:
    """Analyze Kelly sizing performance."""
    
    # Get actual bets placed
    bets = []
    total_edge = 0.0
    total_kelly = 0.0
    max_kelly_used = 0.0
    
    for idx, (_, row) in enumerate(win_df.iterrows()):
        if idx >= len(result.predictions):
            break
            
        fight_id = row["fight_id"]
        actual = row[target]
        model_p = result.predictions[idx]
        
        # Get odds
        odds = odds_map.get(fight_id)
        if not odds:
            continue
            
        over_odds, under_odds = odds
        
        # Convert to implied probabilities
        over_dec = american_to_decimal(over_odds)
        under_dec = american_to_decimal(under_odds)
        book_over_p, book_under_p = no_vig_probabilities(over_dec, under_dec)
        
        # Calculate Kelly for both sides
        over_kelly, over_edge, _ = calculate_kelly_fraction(
            model_p, book_over_p, over_odds, kelly_fraction, max_bet
        )
        under_kelly, under_edge, _ = calculate_kelly_fraction(
            1 - model_p, book_under_p, under_odds, kelly_fraction, max_bet
        )
        
        # Track bets
        if over_kelly > 0:
            bets.append({
                "side": "over",
                "kelly": over_kelly,
                "edge": over_edge,
                "result": 1 if actual == 1 else 0
            })
            total_edge += over_edge
            total_kelly += over_kelly
            max_kelly_used = max(max_kelly_used, over_kelly)
        
        if under_kelly > 0:
            bets.append({
                "side": "under", 
                "kelly": under_kelly,
                "edge": under_edge,
                "result": 1 if actual == 0 else 0
            })
            total_edge += under_edge
            total_kelly += under_kelly
            max_kelly_used = max(max_kelly_used, under_kelly)
    
    # Calculate statistics
    if bets:
        avg_edge = total_edge / len(bets)
        avg_kelly = total_kelly / len(bets)
        kelly_utilization = total_kelly / (len(bets) * max_bet) if max_bet > 0 else 0
        
        # Calculate actual vs theoretical performance
        theoretical_ev = sum(bet["edge"] * bet["kelly"] for bet in bets)
        actual_ev = sum(bet["result"] * bet["kelly"] for bet in bets) - sum(bet["kelly"] for bet in bets)
    else:
        avg_edge = avg_kelly = kelly_utilization = theoretical_ev = actual_ev = 0.0
    
    return {
        "total_bets": len(bets),
        "avg_edge": avg_edge,
        "avg_kelly_size": avg_kelly,
        "max_kelly_used": max_kelly_used,
        "kelly_utilization": kelly_utilization,
        "theoretical_ev": theoretical_ev,
        "actual_ev": actual_ev
    }


def test_kelly_sizing(seed: int, df: pd.DataFrame, conn, windows) -> Dict:
    """Test different Kelly sizing strategies."""
    console.print(f"\n{'='*60}\nKELLY SIZING TEST SEED={seed}\n{'='*60}")
    
    # Get feature columns
    feature_cols = get_feature_columns(df)
    if getattr(config, "DROP_DEAD_WEIGHT_FEATURES", False):
        feature_cols = drop_dead_weight_features(feature_cols)
    
    console.print(f"Features: {len(feature_cols)}")
    
    results = {}
    
    for line in LINES:
        console.print(f"\n--- {line} ---")
        
        # Get odds
        odds_map = _fetch_odds_map(conn, LINE_TYPE_MAP[line])
        
        line_results = {}
        
        for kelly_frac in KELLY_FRACTIONS:
            console.print(f"\n  Testing Kelly fraction: {kelly_frac}")
            
            quarterly_results = []
            kelly_stats = []
            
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
                    result = run_kelly_sized_window(
                        train_df=train_df, win_df=win_df,
                        feature_cols=feature_cols, target=line,
                        odds_map=odds_map, kelly_fraction=kelly_frac,
                        edge_threshold=MIN_EDGE_THRESHOLD, max_bet=MAX_BET_SIZE
                    )
                    
                    roi = (result["pnl"] / result["wagered"] * 100) if result["wagered"] else 0.0
                    
                    quarterly_results.append({
                        "quarter": win_label,
                        "n_bets": int(result["n_bets"]),
                        "roi_pct": float(roi),
                        "pnl": float(result["pnl"]),
                        "wagered": float(result["wagered"]),
                    })
                    
                    kelly_stats.append(result["kelly_analysis"])
                    
                except Exception as e:
                    console.print(f"[yellow]Warning: Failed window {win_label}: {e}[/]")
                    continue
            
            # Aggregate results
            if quarterly_results:
                rois = np.array([q["roi_pct"] for q in quarterly_results])
                ns = np.array([q["n_bets"] for q in quarterly_results])
                pnls = np.array([q["pnl"] for q in quarterly_results])
                wagereds = np.array([q["wagered"] for q in quarterly_results])
                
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
                
                # Aggregate Kelly stats
                total_bets = sum(ks["total_bets"] for ks in kelly_stats)
                avg_edge = np.mean([ks["avg_edge"] for ks in kelly_stats if ks["total_bets"] > 0]) if kelly_stats else 0.0
                avg_kelly_size = np.mean([ks["avg_kelly_size"] for ks in kelly_stats if ks["total_bets"] > 0]) if kelly_stats else 0.0
                max_kelly_used = max([ks["max_kelly_used"] for ks in kelly_stats]) if kelly_stats else 0.0
                
                console.print(f"    ROI={mean_unweighted:+.2f}% (z={z_score:+.2f})")
                console.print(f"    {profitable}/{total_q} profitable quarters")
                console.print(f"    Total bets: {total_bets}, Avg Kelly: {avg_kelly_size:.3f}")
                
                line_results[f"kelly_{kelly_frac}"] = {
                    "mean_roi_unweighted_pct": mean_unweighted,
                    "std_roi_pct": std_roi,
                    "z_score": z_score,
                    "profitable_quarters": profitable,
                    "total_quarters": total_q,
                    "total_n_bets": int(ns.sum()),
                    "total_pnl": float(pnls.sum()),
                    "total_wagered": float(wagereds.sum()),
                    "kelly_stats": {
                        "total_bets": total_bets,
                        "avg_edge": avg_edge,
                        "avg_kelly_size": avg_kelly_size,
                        "max_kelly_used": max_kelly_used
                    }
                }
            else:
                console.print(f"    No valid quarters for Kelly {kelly_frac}")
                line_results[f"kelly_{kelly_frac}"] = {
                    "mean_roi_unweighted_pct": 0.0,
                    "std_roi_pct": 0.0,
                    "z_score": 0.0,
                    "profitable_quarters": 0,
                    "total_quarters": 0,
                    "total_n_bets": 0,
                    "total_pnl": 0.0,
                    "total_wagered": 0.0,
                    "kelly_stats": {}
                }
        
        results[line] = line_results
    
    return results


def main():
    t0 = time.time()
    
    # Config - disable ELO features based on previous analysis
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
    
    console.print(f"\nKelly sizing parameters:")
    console.print(f"  Kelly fractions: {KELLY_FRACTIONS}")
    console.print(f"  Max bet size: {MAX_BET_SIZE * 100:.1f}%")
    console.print(f"  Min edge threshold: {MIN_EDGE_THRESHOLD * 100:.1f}%")
    
    # Test both seeds
    all_results = {}
    
    for seed in SEEDS:
        patch_seed(seed)
        all_results[f"seed_{seed}"] = test_kelly_sizing(seed, df, conn, windows)
    
    restore_params()
    conn.close()
    
    # Save results
    out = {
        "phase": "Kelly sizing optimization",
        "date": str(date.today()),
        "config": {
            "kelly_fractions": KELLY_FRACTIONS,
            "max_bet_size": MAX_BET_SIZE,
            "min_edge_threshold": MIN_EDGE_THRESHOLD,
            "start": START,
            "n_quarters": len(windows),
            "elo_features_disabled": True,
        },
        "results": all_results,
    }
    
    Path("data/kelly_sizing_results.json").write_text(json.dumps(out, indent=2, default=float))
    console.print(f"\nTotal runtime: {time.time()-t0:.1f}s")
    console.print("Wrote data/kelly_sizing_results.json")
    
    return out


if __name__ == "__main__":
    main()
