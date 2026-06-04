"""Phase 4: WF A/B for the Kelly taper (cap explicitly OFF in both arms).

Tests taper independently of the cap so its marginal effect is clean.
Phase 5 will combine them if both ship.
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


def _serialize_window(r: WindowResult) -> dict:
    d = asdict(r)
    for k in ("p_aware", "p_blind", "y_win", "fids"):
        d.pop(k, None)
    return d


def run_arm(label, df, feature_cols, odds_map, target, model_type, windows):
    print(f"\n[{label}] {len(feature_cols)} features, {len(windows)} windows  "
          f"USE_KELLY_TAPER={getattr(config, 'USE_KELLY_TAPER', False)} "
          f"start={getattr(config, 'KELLY_TAPER_START_EDGE', 0.10)} "
          f"floor={getattr(config, 'KELLY_TAPER_FLOOR', 0.0)}")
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
        print(f"  {win_label}: bets={res.n_bets:3d} PnL={res.pnl:+8.2f} "
              f"ROI={roi:+5.1f}%")
    return results


def main(target: str = "over_2_5_rounds"):
    t0 = time.time()
    setattr(config, "USE_ELO_FEATURES", False)
    setattr(config, "USE_FIXED_STYLE_CLASH", False)

    print("Building canonical legacy matrix...")
    df = build_feature_matrix(rebuild=True)
    df = impute_with_weight_class_averages(df)
    df = df.dropna(subset=[target]).copy()
    df[target] = df[target].astype(int)

    feature_cols = get_feature_columns(df)
    if getattr(config, "DROP_DEAD_WEIGHT_FEATURES", False):
        feature_cols = drop_dead_weight_features(feature_cols)
    print(f"Features: {len(feature_cols)}")

    conn = get_connection()
    odds_map = _fetch_odds_map(conn, LINE_TYPE_MAP[target])
    conn.close()
    windows = quarterly_windows("2021-01-01", end=None)

    # Both arms: cap OFF (testing taper independently).
    setattr(config, "USE_EDGE_CAP", False)

    setattr(config, "USE_KELLY_TAPER", False)
    base = run_arm("BASELINE (cap off, taper off)", df, feature_cols,
                   odds_map, target, "xgboost", windows)

    setattr(config, "USE_KELLY_TAPER", True)
    setattr(config, "KELLY_TAPER_START_EDGE", 0.10)
    setattr(config, "KELLY_TAPER_FLOOR", 0.0)
    treat = run_arm("TREATMENT (cap off, taper on, start=0.10, floor=0)",
                    df, feature_cols, odds_map, target, "xgboost", windows)

    # Reset
    setattr(config, "USE_KELLY_TAPER", False)
    # Restore cap to True since Phase 3 shipped.
    setattr(config, "USE_EDGE_CAP", True)

    base_agg = _aggregate(base)
    treat_agg = _aggregate(treat)

    out = {
        "target": target,
        "phase": "Phase 4 — Kelly taper",
        "taper_start": 0.10,
        "taper_floor": 0.0,
        "taper_end": 0.30,
        "baseline": {"aggregate": base_agg,
                     "windows": [_serialize_window(r) for r in base]},
        "treatment": {"aggregate": treat_agg,
                      "windows": [_serialize_window(r) for r in treat]},
    }
    Path("data/wf_kelly_taper_ab.json").write_text(
        json.dumps(out, indent=2, default=float))
    elapsed = time.time() - t0

    print("\n" + "=" * 84)
    print("WF A/B aggregate — Kelly taper (cap off in both arms)")
    print("=" * 84)
    print(f"{'metric':28s} {'baseline':>14s} {'treatment':>14s}  delta")
    for k in ("n_bets", "wagered", "pnl", "roi_pct", "win_rate", "ev_per_bet",
              "ece_size_weighted", "brier_size_weighted"):
        a = base_agg[k]; b = treat_agg[k]
        if a is None or b is None:
            print(f"{k:28s} {str(a):>14s} {str(b):>14s}")
            continue
        print(f"{k:28s} {a:>14.4f} {b:>14.4f}  Δ={b-a:+.4f}")
    print(f"{'roi_ci95_pct':28s} "
          f"[{base_agg['roi_ci95_pct'][0]:+5.2f},{base_agg['roi_ci95_pct'][1]:+5.2f}]"
          f"  [{treat_agg['roi_ci95_pct'][0]:+5.2f},{treat_agg['roi_ci95_pct'][1]:+5.2f}]")
    print(f"\nTotal runtime: {elapsed:.1f}s")
    print(f"Wrote data/wf_kelly_taper_ab.json")


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "over_2_5_rounds"
    main(target)
