"""Narrow Elo A/B: only quality_adj_finish_rate + quality_adj_been_finished_rate.

Tests whether the WF degradation from the full 26-col Elo set is feature
bloat (variance from too many correlated cols) vs the core idea being
wrong. Keeps just the 6 columns most directly aligned with the user's
Zalal observation:
  - f1/f2_quality_adj_finish_rate
  - f1/f2_quality_adj_been_finished_rate
  - diff_quality_adj_finish_rate
  - diff_quality_adj_been_finished_rate

Run: python -m scripts.wf_elo_narrow
"""

import json
import sys
from pathlib import Path

import numpy as np

import config
from features.engineer import (
    build_feature_matrix,
    get_feature_columns,
    impute_with_weight_class_averages,
)
from scripts.walk_forward_backtest import (
    LINE_TYPE_MAP, _fetch_odds_map, _run_window, _bootstrap_roi_ci,
    quarterly_windows, WindowResult,
)
from scripts.compare_elo_features import is_elo_col
from models.train_over_under import drop_dead_weight_features
from database.db import get_connection


NARROW_KEEP = {
    "f1_quality_adj_finish_rate",
    "f2_quality_adj_finish_rate",
    "f1_quality_adj_been_finished_rate",
    "f2_quality_adj_been_finished_rate",
    "diff_quality_adj_finish_rate",
    "diff_quality_adj_been_finished_rate",
}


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


def run(label, df, feature_cols, odds_map, target, model_type, windows):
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
    print("Building feature matrix...")
    df = build_feature_matrix()
    df = impute_with_weight_class_averages(df)
    df = df.dropna(subset=[target]).copy()
    df[target] = df[target].astype(int)

    all_cols = get_feature_columns(df)
    if getattr(config, "DROP_DEAD_WEIGHT_FEATURES", False):
        all_cols = drop_dead_weight_features(all_cols)
    elo_cols = [c for c in all_cols if is_elo_col(c)]
    base_cols = [c for c in all_cols if c not in elo_cols]
    narrow_cols = base_cols + [c for c in all_cols if c in NARROW_KEEP]

    print(f"Total: {len(all_cols)}  base: {len(base_cols)}  "
          f"full-elo: {len(all_cols)}  narrow: {len(narrow_cols)}")
    print("Narrow keep:", sorted(NARROW_KEEP & set(all_cols)))

    conn = get_connection()
    odds_map = _fetch_odds_map(conn, LINE_TYPE_MAP[target])
    conn.close()

    windows = quarterly_windows("2021-01-01", end=None)

    base_results = run("BASELINE", df, base_cols, odds_map, target, "xgboost", windows)
    narrow_results = run("NARROW (quality_adj only)", df, narrow_cols, odds_map,
                         target, "xgboost", windows)
    full_results = run("FULL (26 elo cols)", df, all_cols, odds_map, target,
                       "xgboost", windows)

    base_agg = _aggregate(base_results)
    narrow_agg = _aggregate(narrow_results)
    full_agg = _aggregate(full_results)

    print("\n" + "=" * 84)
    print(f"WF A/B aggregate — target={target}, "
          f"edge={config.EDGE_THRESHOLD}, Kelly={config.KELLY_FRACTION:.4f}")
    print("=" * 84)
    print(f"{'metric':28s} {'baseline':>14s} {'narrow':>14s} {'full':>14s}")
    for k in ("n_bets", "wagered", "pnl", "roi_pct", "win_rate", "ev_per_bet",
              "ece_size_weighted", "brier_size_weighted"):
        b = base_agg[k]
        n = narrow_agg[k]
        f = full_agg[k]
        print(f"{k:28s} {b:>14.4f} {n:>14.4f} {f:>14.4f}")
    print(
        f"{'roi_ci95_pct':28s} "
        f"[{base_agg['roi_ci95_pct'][0]:+.2f},{base_agg['roi_ci95_pct'][1]:+.2f}]  "
        f"[{narrow_agg['roi_ci95_pct'][0]:+.2f},{narrow_agg['roi_ci95_pct'][1]:+.2f}]  "
        f"[{full_agg['roi_ci95_pct'][0]:+.2f},{full_agg['roi_ci95_pct'][1]:+.2f}]"
    )

    # Δ vs baseline
    print()
    print(f"{'Δ vs baseline':28s} {'narrow':>14s} {'full':>14s}")
    for k in ("roi_pct", "ev_per_bet", "ece_size_weighted", "brier_size_weighted"):
        print(f"{k:28s} {narrow_agg[k]-base_agg[k]:>+14.4f} "
              f"{full_agg[k]-base_agg[k]:>+14.4f}")

    out = {
        "target": target,
        "baseline": base_agg,
        "narrow": narrow_agg,
        "full": full_agg,
        "narrow_cols": sorted(NARROW_KEEP & set(all_cols)),
    }
    out_path = Path("data/wf_elo_narrow.json")
    out_path.write_text(json.dumps(out, indent=2, default=float))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "over_2_5_rounds"
    main(target)
