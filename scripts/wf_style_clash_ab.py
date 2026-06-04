"""Walk-forward A/B: legacy vs fixed style_clash_score.

Builds the feature matrix twice (once per flag value), runs the
production WF harness on each, reports ROI/EV deltas. Mirrors
scripts/wf_elo_ab.py.

Run: python -m scripts.wf_style_clash_ab
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np

import config
from features.engineer import (
    build_feature_matrix, get_feature_columns,
    impute_with_weight_class_averages,
    FEATURE_CACHE_PATH,
)
from scripts.walk_forward_backtest import (
    LINE_TYPE_MAP, _fetch_odds_map, _run_window, _bootstrap_roi_ci,
    quarterly_windows, WindowResult,
)
from models.train_over_under import drop_dead_weight_features
from database.db import get_connection
import pandas as pd


def _aggregate(results):
    total_bets = sum(r.n_bets for r in results)
    total_wagered = sum(r.wagered for r in results)
    total_pnl = sum(r.pnl for r in results)
    all_returns = [x for r in results for x in r.bet_returns]
    overall_roi = (total_pnl / total_wagered * 100) if total_wagered else 0.0
    lo, hi = _bootstrap_roi_ci(np.asarray(all_returns, dtype=float))
    n_total = sum(r.n_fights for r in results)
    ece = (
        sum((r.n_fights * r.ece) for r in results if r.ece is not None) / n_total
        if n_total else None
    )
    brier = (
        sum((r.n_fights * r.brier) for r in results if r.brier is not None) / n_total
        if n_total else None
    )
    return {
        "n_windows": len(results),
        "n_bets": total_bets,
        "wagered": total_wagered,
        "pnl": total_pnl,
        "roi_pct": overall_roi,
        "roi_ci95_pct": [lo, hi],
        "ece_size_weighted": ece,
        "brier_size_weighted": brier,
        "win_rate": sum(r.wins for r in results) / total_bets if total_bets else 0.0,
        "ev_per_bet": total_pnl / total_bets if total_bets else 0.0,
    }


def _build_with_flag(use_fixed: bool, cache_dst: Path):
    """Rebuild matrix with the flag set, copy result to cache_dst."""
    setattr(config, "USE_FIXED_STYLE_CLASH", use_fixed)
    print(f"\n[build] USE_FIXED_STYLE_CLASH={use_fixed} → rebuilding matrix...")
    df = build_feature_matrix(rebuild=True)
    # Copy out so the second build doesn't clobber it.
    shutil.copy(FEATURE_CACHE_PATH, cache_dst)
    print(f"[build] saved to {cache_dst}  shape={df.shape}")


def _run(label, df_path, target, model_type, windows, odds_map):
    df = pd.read_parquet(df_path)
    df = impute_with_weight_class_averages(df)
    df = df.dropna(subset=[target]).copy()
    df[target] = df[target].astype(int)
    feature_cols = get_feature_columns(df)
    if getattr(config, "DROP_DEAD_WEIGHT_FEATURES", False):
        feature_cols = drop_dead_weight_features(feature_cols)
    print(f"\n[{label}] {len(feature_cols)} features, {len(windows)} windows")

    results = []
    for win_label, w_start, w_end in windows:
        train_df = df[df["event_date"] < w_start]
        win_df = df[(df["event_date"] >= w_start) & (df["event_date"] < w_end)]
        if len(win_df) == 0:
            continue
        res = _run_window(
            train_df=train_df,
            win_df=win_df,
            feature_cols=feature_cols,
            target=target,
            model_type=model_type,
            odds_map=odds_map,
            edge_threshold=config.EDGE_THRESHOLD,
            kelly_fraction=config.KELLY_FRACTION,
            per_bet_cap=0.05,
            max_lines_per_fight=getattr(config, "MAX_LINES_PER_FIGHT", 2),
            blind_feature_cols=None,
            blend_alpha=None,
        )
        res.label = win_label
        results.append(res)
        roi_str = (
            f"{(res.pnl/res.wagered*100):+5.1f}%" if res.wagered else "  n/a"
        )
        ece_str = f"{res.ece:.3f}" if res.ece is not None else "n/a"
        print(
            f"  {win_label}: bets={res.n_bets:3d} PnL={res.pnl:+8.2f} "
            f"ROI={roi_str} ECE={ece_str}"
        )
    return results


def main(target: str = "over_2_5_rounds"):
    legacy_path = Path("data/feature_matrix_legacy_clash.parquet")
    fixed_path = Path("data/feature_matrix_fixed_clash.parquet")

    _build_with_flag(False, legacy_path)
    _build_with_flag(True, fixed_path)

    conn = get_connection()
    odds_map = _fetch_odds_map(conn, LINE_TYPE_MAP[target])
    conn.close()
    print(f"\nOdds map: {len(odds_map)} fights with {target} closing lines")
    windows = quarterly_windows("2021-01-01", end=None)

    legacy_results = _run("LEGACY (USE_FIXED_STYLE_CLASH=False)",
                          legacy_path, target, "xgboost", windows, odds_map)
    fixed_results = _run("FIXED (USE_FIXED_STYLE_CLASH=True)",
                         fixed_path, target, "xgboost", windows, odds_map)

    leg = _aggregate(legacy_results)
    fix = _aggregate(fixed_results)

    print("\n" + "=" * 84)
    print(f"WF A/B aggregate — target={target}, "
          f"edge={config.EDGE_THRESHOLD}, Kelly={config.KELLY_FRACTION:.4f}")
    print("=" * 84)
    print(f"{'metric':28s} {'legacy':>14s} {'fixed':>14s}  delta")
    for k in ("n_bets", "wagered", "pnl", "roi_pct", "win_rate", "ev_per_bet",
              "ece_size_weighted", "brier_size_weighted"):
        a = leg[k]; b = fix[k]
        if a is None or b is None:
            print(f"{k:28s} {str(a):>14s} {str(b):>14s}")
            continue
        print(f"{k:28s} {a:>14.4f} {b:>14.4f}  Δ={b-a:+.4f}")
    print(
        f"{'roi_ci95_pct':28s} "
        f"[{leg['roi_ci95_pct'][0]:+5.2f}, {leg['roi_ci95_pct'][1]:+5.2f}]"
        f"  [{fix['roi_ci95_pct'][0]:+5.2f}, {fix['roi_ci95_pct'][1]:+5.2f}]"
    )

    out = {"target": target, "legacy": leg, "fixed": fix}
    Path("data/wf_style_clash_ab.json").write_text(
        json.dumps(out, indent=2, default=float))
    print(f"\nWrote data/wf_style_clash_ab.json")


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "over_2_5_rounds"
    main(target)
