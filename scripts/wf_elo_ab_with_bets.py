"""Re-run of scripts/wf_elo_ab.py with per-bet record retention.

Identical logic to wf_elo_ab.py, only difference: each WindowResult's
`bets` list survives to the JSON output. Saves to
`data/wf_elo_ab_with_bets.json` so the prior `wf_elo_ab.json` is
preserved.
"""

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

import config
from features.engineer import (
    build_feature_matrix, get_feature_columns,
    impute_with_weight_class_averages,
)
from scripts.walk_forward_backtest import (
    LINE_TYPE_MAP, _fetch_odds_map, _run_window, _bootstrap_roi_ci,
    quarterly_windows, WindowResult,
)
from scripts.compare_elo_features import is_elo_col
from models.train_over_under import drop_dead_weight_features
from database.db import get_connection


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
        roi = (res.pnl / res.wagered * 100) if res.wagered else 0.0
        ece_str = f"{res.ece:.3f}" if res.ece is not None else "n/a"
        print(
            f"  {win_label}: bets={res.n_bets:3d} PnL={res.pnl:+8.2f} "
            f"ROI={roi:+5.1f}% ECE={ece_str}"
        )
    return results


def _serialize_window(r: WindowResult, retain: bool) -> dict:
    d = asdict(r)
    # Always strip the heavyweight per-row arrays.
    for k in ("p_aware", "p_blind", "y_win", "fids"):
        d.pop(k, None)
    if not retain:
        d.pop("bet_returns", None)
        d.pop("bets", None)
    return d


def main(target: str = "over_2_5_rounds"):
    t0 = time.time()
    print("Building feature matrix (with USE_ELO_FEATURES=True for treatment)...")
    # Force USE_ELO_FEATURES on so the matrix has the elo columns; the
    # baseline arm just doesn't include them in feature_cols.
    setattr(config, "USE_ELO_FEATURES", True)
    df = build_feature_matrix(rebuild=True)
    df = impute_with_weight_class_averages(df)
    df = df.dropna(subset=[target]).copy()
    df[target] = df[target].astype(int)

    all_cols = get_feature_columns(df)
    if getattr(config, "DROP_DEAD_WEIGHT_FEATURES", False):
        all_cols = drop_dead_weight_features(all_cols)
    elo_cols = [c for c in all_cols if is_elo_col(c)]
    base_cols = [c for c in all_cols if c not in elo_cols]
    print(f"Total features: {len(all_cols)}  elo: {len(elo_cols)}  "
          f"base: {len(base_cols)}")

    conn = get_connection()
    odds_map = _fetch_odds_map(conn, LINE_TYPE_MAP[target])
    conn.close()
    print(f"Odds map: {len(odds_map)} fights with {target} closing lines")

    windows = quarterly_windows("2021-01-01", end=None)

    base_results = run("BASELINE (no Elo)", df, base_cols, odds_map, target,
                       "xgboost", windows)
    elo_results = run("WITH ELO", df, all_cols, odds_map, target, "xgboost",
                      windows)

    base_agg = _aggregate(base_results)
    elo_agg = _aggregate(elo_results)

    # Serialize with retention ON.
    out = {
        "target": target,
        "retain_per_bet_records": True,
        "baseline": {
            "aggregate": base_agg,
            "windows": [_serialize_window(r, retain=True) for r in base_results],
        },
        "with_elo": {
            "aggregate": elo_agg,
            "windows": [_serialize_window(r, retain=True) for r in elo_results],
        },
        "elo_cols": sorted(elo_cols),
    }
    total_bets_baseline = sum(len(w["bets"]) for w in out["baseline"]["windows"])
    total_bets_elo = sum(len(w["bets"]) for w in out["with_elo"]["windows"])
    print(
        f"\n  retained per-bet records: True, "
        f"N={total_bets_baseline}+{total_bets_elo}={total_bets_baseline+total_bets_elo}"
    )

    out_path = Path("data/wf_elo_ab_with_bets.json")
    out_path.write_text(json.dumps(out, indent=2, default=float))
    elapsed = time.time() - t0
    print(f"\nWrote {out_path} in {elapsed:.1f}s")

    # Sanity print of aggregates so we can confirm match with prior run.
    print("\nAggregate sanity check:")
    for label, agg in [("baseline", base_agg), ("with_elo", elo_agg)]:
        print(
            f"  {label}: bets={agg['n_bets']} roi={agg['roi_pct']:+.4f} "
            f"ev={agg['ev_per_bet']:+.4f} ece={agg['ece_size_weighted']:.4f}"
        )


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "over_2_5_rounds"
    main(target)
