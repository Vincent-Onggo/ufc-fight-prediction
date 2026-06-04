"""Rolling walk-forward evaluation for pooled multi-line model.

Tests Direction 1 hypothesis: pooled model with line as feature
may find structure that per-line models miss.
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
from models.train_pooled_multi_line import (
    build_pooled_dataset, create_pooled_feature_columns,
)
from models.train_over_under import drop_dead_weight_features
from scripts.walk_forward_backtest import (
    LINE_TYPE_MAP, _fetch_odds_map, quarterly_windows,
)
from models import train_over_under as tou
from scripts import walk_forward_backtest as wfb
from database.db import get_connection
from rich.console import Console

console = Console()

SEEDS = (42, 17)
LINES = (
    "over_1_5_rounds",
    "over_2_5_rounds", 
    "over_3_5_rounds",
    "over_4_5_rounds",
)
START = "2021-01-01"
SMALL_QUARTER_THRESHOLD = 20

# Keep track of original params for patching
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


def train_pooled_window_model(
    train_df: pd.DataFrame, 
    feature_cols: List[str], 
    seed: int
) -> object:
    """Train pooled model on training window."""
    from models.train_over_under import _create_model, _default_params, compute_sample_weights
    from models.calibration import select_best_calibrator, compute_ece
    from models.train_over_under import CalibratedModel
    
    # Prepare data
    X_train = train_df[feature_cols].values
    y_train = train_df["target"].values
    
    # Sample weights
    w_train = compute_sample_weights(train_df["event_date"])
    
    # Train model
    params = _default_params("xgboost")
    params["random_state"] = seed
    base_model = _create_model("xgboost", params)
    base_model.fit(X_train, y_train, sample_weight=w_train)
    
    # Simple calibration (use 20% of training data)
    cal_cutoff_idx = int(0.8 * len(train_df))
    cal_mask = train_df.index >= train_df.index[cal_cutoff_idx]
    fit_mask = ~cal_mask
    
    if cal_mask.sum() > 10 and fit_mask.sum() > 50:
        X_fit = train_df.loc[fit_mask, feature_cols].values
        y_fit = train_df.loc[fit_mask, "target"].values
        X_cal = train_df.loc[cal_mask, feature_cols].values
        y_cal = train_df.loc[cal_mask, "target"].values
        
        # Refit on fit portion
        w_fit = compute_sample_weights(train_df.loc[fit_mask, "event_date"])
        base_model = _create_model("xgboost", params)
        base_model.fit(X_fit, y_fit, sample_weight=w_fit)
        
        # Calibrate
        raw_cal = base_model.predict_proba(X_cal)[:, 1]
        calibrator, cal_name, _ = select_best_calibrator(raw_cal, y_cal)
        if calibrator is not None:
            model = CalibratedModel(base_model, calibrator)
        else:
            model = base_model
    else:
        model = base_model
    
    return model


def run_pooled_window(
    train_df: pd.DataFrame,
    win_df: pd.DataFrame, 
    feature_cols: List[str],
    odds_maps: Dict[str, Dict],
    seed: int
) -> List[Dict]:
    """Run pooled model on one evaluation window, return per-line results."""
    from models.train_over_under import compute_sample_weights
    from predict.kelly import american_to_decimal
    
    # Train pooled model
    model = train_pooled_window_model(train_df, feature_cols, seed)
    
    # Prepare evaluation data
    X_win = win_df[feature_cols].values
    win_proba = model.predict_proba(X_win)[:, 1]
    
    results = []
    
    # Evaluate each line separately
    for line in LINES:
        line_mask = win_df["target_line"] == line
        if line_mask.sum() == 0:
            continue
            
        line_win_df = win_df[line_mask].copy()
        line_proba = win_proba[line_mask]
        odds_map = odds_maps[line]
        
        # Get odds for this line's fights
        line_results = []
        for idx, (_, row) in enumerate(line_win_df.iterrows()):
            fight_id = row["fight_id"]
            target = row["target"]
            model_p = line_proba[idx]
            
            # Get odds
            odds = odds_map.get(fight_id)
            if not odds:
                continue
                
            over_odds, under_odds = odds  # odds_map returns tuple
            
            # Convert American odds to implied probabilities
            from predict.kelly import american_to_decimal, no_vig_probabilities
            over_dec = american_to_decimal(over_odds)
            under_dec = american_to_decimal(under_odds)
            book_over_p, book_under_p = no_vig_probabilities(over_dec, under_dec)
            
            if book_over_p is None:
                continue
            
            # Check for edges
            over_edge = model_p - book_over_p
            under_edge = (1 - model_p) - book_under_p
            
            # Simulate bets
            edge_threshold = config.EDGE_THRESHOLD
            kelly_fraction = config.KELLY_FRACTION
            
            for side, edge, book_p, american_odds in [
                ("over", over_edge, book_over_p, over_odds),
                ("under", under_edge, book_under_p, under_odds),
            ]:
                if edge > edge_threshold:
                    dec_odds = american_to_decimal(american_odds) if american_odds else 1.0 / book_p
                    kelly = kelly_fraction * max(0, edge / (dec_odds - 1)) if dec_odds > 1 else 0
                    wager = 1000.0 * min(kelly, 0.10)  # Fixed $1k bankroll per quarter for simplicity
                    
                    if wager >= 1.0:
                        won = (target == 1) if side == "over" else (target == 0)
                        profit = wager * (dec_odds - 1) if won else -wager
                        
                        line_results.append({
                            "wagered": wager,
                            "pnl": profit,
                            "won": won,
                            "edge": edge,
                        })
        
        # Aggregate line results
        if line_results:
            line_df = pd.DataFrame(line_results)
            results.append({
                "line": line,
                "n_bets": len(line_results),
                "wins": line_df["won"].sum(),
                "wagered": line_df["wagered"].sum(),
                "pnl": line_df["pnl"].sum(),
                "roi_pct": (line_df["pnl"].sum() / line_df["wagered"].sum() * 100) if line_df["wagered"].sum() > 0 else 0.0,
                "win_rate": line_df["won"].sum() / len(line_results) if line_results else 0.0,
            })
        else:
            results.append({
                "line": line,
                "n_bets": 0,
                "wins": 0,
                "wagered": 0.0,
                "pnl": 0.0,
                "roi_pct": 0.0,
                "win_rate": 0.0,
            })
    
    return results


def run_pooled_evaluation(seed: int, df_pooled: pd.DataFrame, feature_cols: List[str], conn, windows) -> Dict:
    """Run full pooled evaluation for one seed."""
    console.print(f"\n{'='*60}\nPOOLED MODEL SEED={seed}\n{'='*60}")
    
    # Get odds maps for all lines
    odds_maps = {}
    for line in LINES:
        odds_maps[line] = _fetch_odds_map(conn, LINE_TYPE_MAP[line])
    
    # Store quarterly results per line
    quarterly_results = {line: [] for line in LINES}
    
    for win_label, w_start, w_end in windows:
        # Split data
        train_df = df_pooled[df_pooled["event_date"] < w_start].copy()
        win_df = df_pooled[(df_pooled["event_date"] >= w_start) & (df_pooled["event_date"] < w_end)].copy()
        
        if len(train_df) < 200 or len(win_df) == 0:
            continue
            
        # No-leakage check
        assert train_df["event_date"].max() < w_start, f"LEAKAGE: train data >= {w_start}"
        
        # Run window
        line_results = run_pooled_window(train_df, win_df, feature_cols, odds_maps, seed)
        
        # Store results
        for result in line_results:
            line = result["line"]
            quarterly_results[line].append({
                "quarter": win_label,
                **result,
                "small_n_flag": result["n_bets"] < SMALL_QUARTER_THRESHOLD,
            })
        
        # Print progress
        line_strs = []
        for result in line_results:
            line_strs.append(f"{result['line']}: {result['n_bets']} bets, {result['roi_pct']:+.1f}%")
        console.print(f"  {win_label}: {' | '.join(line_strs)}")
    
    # Aggregate per line
    aggregates = {}
    for line, quarters in quarterly_results.items():
        if not quarters:
            aggregates[line] = {
                "mean_roi_weighted_pct": 0.0, "mean_roi_unweighted_pct": 0.0,
                "std_roi_pct": 0.0, "profitable_quarters": 0,
                "total_quarters": 0, "min_roi_pct": 0.0, "max_roi_pct": 0.0,
                "total_n_bets": 0, "total_wagered": 0.0, "total_pnl": 0.0,
                "small_n_quarter_count": 0,
            }
            continue
            
        rois = np.array([q["roi_pct"] for q in quarters])
        ns = np.array([q["n_bets"] for q in quarters])
        wagered = np.array([q["wagered"] for q in quarters])
        pnl = np.array([q["pnl"] for q in quarters])
        
        total_w = wagered.sum()
        total_p = pnl.sum()
        weighted_roi = (total_p / total_w * 100) if total_w else 0.0
        
        # Unweighted stats (only quarters with bets)
        nonzero = ns > 0
        rois_nz = rois[nonzero]
        if len(rois_nz) > 0:
            mean_unweighted = float(rois_nz.mean())
            std_roi = float(rois_nz.std(ddof=1)) if len(rois_nz) > 1 else 0.0
            profitable = int((rois_nz > 0).sum())
            total_q = int(len(rois_nz))
            min_roi = float(rois_nz.min())
            max_roi = float(rois_nz.max())
        else:
            mean_unweighted = std_roi = min_roi = max_roi = 0.0
            profitable = total_q = 0
            
        aggregates[line] = {
            "mean_roi_weighted_pct": float(weighted_roi),
            "mean_roi_unweighted_pct": mean_unweighted,
            "std_roi_pct": std_roi,
            "profitable_quarters": profitable,
            "total_quarters": total_q,
            "min_roi_pct": min_roi,
            "max_roi_pct": max_roi,
            "total_n_bets": int(ns.sum()),
            "total_wagered": float(total_w),
            "total_pnl": float(total_p),
            "small_n_quarter_count": int(sum(1 for q in quarters if q["small_n_flag"])),
        }
        
        # Print aggregate
        agg = aggregates[line]
        if std_roi > 0 and total_q > 1:
            z_score = mean_unweighted / (std_roi / (total_q ** 0.5))
        else:
            z_score = 0.0
            
        console.print(
            f"  {line}: ROI={mean_unweighted:+.2f}% (z={z_score:.2f}), "
            f"{profitable}/{total_q} profitable, {agg['total_n_bets']} bets"
        )
    
    return {
        "quarters": quarterly_results,
        "aggregates": aggregates,
    }


def main():
    t0 = time.time()
    
    # Config
    setattr(config, "USE_ELO_FEATURES", False)
    setattr(config, "USE_FIXED_STYLE_CLASH", False)
    setattr(config, "USE_KELLY_TAPER", False)
    
    console.print("Building pooled dataset...")
    df_pooled = build_pooled_dataset()
    feature_cols = create_pooled_feature_columns(df_pooled)
    if getattr(config, "DROP_DEAD_WEIGHT_FEATURES", False):
        feature_cols = drop_dead_weight_features(feature_cols)
    console.print(f"  Features: {len(feature_cols)}")
    
    conn = get_connection()
    windows = quarterly_windows(START, end=None)
    console.print(f"  Quarters: {len(windows)} from {windows[0][0]} to {windows[-1][0]}")
    
    results = {}
    
    for seed in SEEDS:
        patch_seed(seed)
        results[f"seed_{seed}"] = run_pooled_evaluation(seed, df_pooled, feature_cols, conn, windows)
    
    restore_params()
    conn.close()
    
    # Save results
    out = {
        "phase": "Direction 1: Pooled multi-line model evaluation",
        "date": str(date.today()),
        "config": {
            "use_edge_cap": getattr(config, "USE_EDGE_CAP", False),
            "edge_threshold": config.EDGE_THRESHOLD,
            "kelly_fraction": config.KELLY_FRACTION,
            "start": START,
            "n_quarters": len(windows),
        },
        "results": results,
    }
    
    Path("data/pooled_multi_line_eval.json").write_text(json.dumps(out, indent=2, default=float))
    console.print(f"\nTotal runtime: {time.time()-t0:.1f}s")
    console.print("Wrote data/pooled_multi_line_eval.json")
    
    return out


if __name__ == "__main__":
    main()
