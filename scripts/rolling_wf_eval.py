"""Rolling walk-forward evaluation — per-quarter ROI distribution.

Replaces the single-window 2026-onwards test split with a quarterly
rolling walk-forward across all four O/U lines and two seeds, so we
can distinguish "is the model profitable" from "did one quarter
happen to win." Reuses the existing WF kernel (_run_window) and the
shipped cap config (EDGE_CAP_MAX_MODEL_P_BY_LINE).

Per-quarter row schema:
    quarter, n_fights_total, n_with_odds, n_bets, wagered, pnl, roi_pct,
    win_rate, train_window_size

Per-(line, seed) aggregates:
    mean_roi_weighted (by n_bets, matches the pooled ROI)
    mean_roi_unweighted (cross-quarter mean — what tells you "is this
        actually profitable on average")
    std_roi (cross-quarter standard deviation)
    profitable_quarters / total_quarters
    min_roi, max_roi, total_n_bets

Output: data/rolling_wf_eval.json (raw rows) and a Markdown report
written to notes/walkforward_eval_<date>.md.

Determinism patch: the WF kernel imports `_default_params` directly
into its own namespace, so we patch BOTH `tou._default_params` and
`wfb._default_params`. The 2026-04-27 over_2_5 determinism check was
silently a no-op until that fix landed.
"""

import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")

import config
from features.engineer import (
    build_feature_matrix, get_feature_columns,
    impute_with_weight_class_averages,
)
from scripts.walk_forward_backtest import (
    LINE_TYPE_MAP, _fetch_odds_map, _run_window, quarterly_windows,
)
from models.train_over_under import drop_dead_weight_features
from models import train_over_under as tou
from scripts import walk_forward_backtest as wfb
from database.db import get_connection


SEEDS = (42, 17)
LINES = (
    "over_1_5_rounds",
    "over_2_5_rounds",
    "over_3_5_rounds",
    "over_4_5_rounds",
)
START = "2021-01-01"  # earliest quarter; matches prior overnight run
                      # window. Training history before 2021 is the
                      # entire historical UFC corpus (8505 fights),
                      # so the 2-year minimum is satisfied with margin.
SMALL_QUARTER_THRESHOLD = 20  # flag (don't drop) below this n_bets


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


def run_one(line: str, seed: int, df_full, feature_cols, conn, windows):
    df = df_full.dropna(subset=[line]).copy()
    df[line] = df[line].astype(int)
    odds_map = _fetch_odds_map(conn, LINE_TYPE_MAP[line])

    quarter_rows = []
    for win_label, w_start, w_end in windows:
        train_df = df[df["event_date"] < w_start]
        win_df = df[(df["event_date"] >= w_start) & (df["event_date"] < w_end)]
        # No-leakage assertion (cheap; mirrors what the test asserts).
        if len(train_df) > 0:
            assert train_df["event_date"].max() < w_start, (
                f"LEAKAGE: train row with date >= window start {w_start}"
            )
        if len(win_df) == 0:
            continue
        if len(train_df) < 200:
            # WF kernel returns an empty result with bets=0; skip to keep
            # the per-quarter table clean.
            continue
        res = _run_window(
            train_df=train_df, win_df=win_df,
            feature_cols=feature_cols, target=line, model_type="xgboost",
            odds_map=odds_map, edge_threshold=config.EDGE_THRESHOLD,
            kelly_fraction=config.KELLY_FRACTION, per_bet_cap=0.05,
            max_lines_per_fight=getattr(config, "MAX_LINES_PER_FIGHT", 2),
        )
        roi = (res.pnl / res.wagered * 100) if res.wagered else 0.0
        quarter_rows.append({
            "quarter": win_label,
            "n_fights_total": int(res.n_fights),
            "n_with_odds": int(res.n_with_odds),
            "n_bets": int(res.n_bets),
            "wins": int(res.wins),
            "wagered": float(res.wagered),
            "pnl": float(res.pnl),
            "roi_pct": float(roi),
            "win_rate": (res.wins / res.n_bets) if res.n_bets else 0.0,
            "train_window_size": int(len(train_df)),
            "small_n_flag": res.n_bets < SMALL_QUARTER_THRESHOLD,
        })
    return quarter_rows


def aggregate(rows):
    if not rows:
        return {
            "mean_roi_weighted_pct": 0.0, "mean_roi_unweighted_pct": 0.0,
            "std_roi_pct": 0.0, "profitable_quarters": 0,
            "total_quarters": 0, "min_roi_pct": 0.0, "max_roi_pct": 0.0,
            "total_n_bets": 0, "total_wagered": 0.0, "total_pnl": 0.0,
            "small_n_quarter_count": 0,
        }
    rois = np.array([r["roi_pct"] for r in rows])
    ns = np.array([r["n_bets"] for r in rows])
    wagered = np.array([r["wagered"] for r in rows])
    pnl = np.array([r["pnl"] for r in rows])

    total_w = wagered.sum()
    total_p = pnl.sum()
    weighted_roi = (total_p / total_w * 100) if total_w else 0.0

    # Filter quarters with any bets for the unweighted cross-quarter stats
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

    return {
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
        "small_n_quarter_count": int(sum(1 for r in rows if r["small_n_flag"])),
    }


def main():
    t0 = time.time()
    # Lock the canonical legacy matrix; keep the cap config as shipped.
    setattr(config, "USE_ELO_FEATURES", False)
    setattr(config, "USE_FIXED_STYLE_CLASH", False)
    setattr(config, "USE_KELLY_TAPER", False)
    # USE_EDGE_CAP stays at whatever config has shipped (currently True).
    print(f"USE_EDGE_CAP={getattr(config, 'USE_EDGE_CAP', False)}  "
          f"global_thr={getattr(config, 'EDGE_CAP_MAX_MODEL_P', 0.80)}  "
          f"per_line={getattr(config, 'EDGE_CAP_MAX_MODEL_P_BY_LINE', {})}")

    print("Building canonical legacy matrix...")
    df_full = build_feature_matrix(rebuild=False)
    df_full = impute_with_weight_class_averages(df_full)
    feature_cols = get_feature_columns(df_full)
    if getattr(config, "DROP_DEAD_WEIGHT_FEATURES", False):
        feature_cols = drop_dead_weight_features(feature_cols)
    print(f"  features: {len(feature_cols)}")

    conn = get_connection()
    windows = quarterly_windows(START, end=None)
    print(f"  quarters: {len(windows)} from {windows[0][0]} to {windows[-1][0]}")

    out = {
        "phase": "Rolling WF eval — per-quarter distribution",
        "date": str(date.today()),
        "config": {
            "use_edge_cap": getattr(config, "USE_EDGE_CAP", False),
            "global_threshold": getattr(config, "EDGE_CAP_MAX_MODEL_P", 0.80),
            "per_line_overrides": dict(
                getattr(config, "EDGE_CAP_MAX_MODEL_P_BY_LINE", {})
            ),
            "edge_threshold": config.EDGE_THRESHOLD,
            "kelly_fraction": config.KELLY_FRACTION,
            "start": START,
            "n_quarters": len(windows),
        },
        "results": {},
    }

    for seed in SEEDS:
        print(f"\n{'='*60}\nSEED={seed}\n{'='*60}")
        patch_seed(seed)
        out["results"][f"seed_{seed}"] = {}
        for line in LINES:
            print(f"\n  --- {line} ---")
            rows = run_one(line, seed, df_full, feature_cols, conn, windows)
            agg = aggregate(rows)
            out["results"][f"seed_{seed}"][line] = {
                "quarters": rows, "aggregate": agg,
            }
            print(
                f"  n_quarters={agg['total_quarters']:2d}  "
                f"profitable={agg['profitable_quarters']:2d}/{agg['total_quarters']:2d}  "
                f"mean(unw)={agg['mean_roi_unweighted_pct']:+.2f}%  "
                f"std={agg['std_roi_pct']:.2f}%  "
                f"weighted={agg['mean_roi_weighted_pct']:+.2f}%  "
                f"n_bets={agg['total_n_bets']}"
            )
    restore_params()
    conn.close()

    Path("data/rolling_wf_eval.json").write_text(
        json.dumps(out, indent=2, default=float))
    print(f"\nTotal runtime: {time.time()-t0:.1f}s")
    print("Wrote data/rolling_wf_eval.json")
    return out


if __name__ == "__main__":
    main()
