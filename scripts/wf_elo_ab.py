"""Walk-forward A/B: O/U 2.5 ROI/EV with vs without Elo features.

Reuses the production WF harness (`scripts.walk_forward_backtest`)
internals so the betting loop, edge gate, Kelly fraction, and
calibration kernel match production exactly. Only difference between
the two runs is the feature column set fed into the model.

Run: python -m scripts.wf_elo_ab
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


def _aggregate(results: list[WindowResult]) -> dict:
    total_bets = sum(r.n_bets for r in results)
    total_wagered = sum(r.wagered for r in results)
    total_pnl = sum(r.pnl for r in results)
    all_returns = [x for r in results for x in r.bet_returns]
    overall_roi = (total_pnl / total_wagered * 100) if total_wagered else 0.0
    lo, hi = _bootstrap_roi_ci(np.asarray(all_returns, dtype=float))

    # Size-weighted ECE/Brier across windows
    n_total = sum(r.n_fights for r in results)
    if n_total:
        ece = sum(
            (r.n_fights * r.ece) for r in results if r.ece is not None
        ) / n_total
        brier = sum(
            (r.n_fights * r.brier) for r in results if r.brier is not None
        ) / n_total
    else:
        ece = brier = None

    return {
        "n_windows": len(results),
        "n_bets": total_bets,
        "wagered": total_wagered,
        "pnl": total_pnl,
        "roi_pct": overall_roi,
        "roi_ci95_pct": [lo, hi],
        "ece_size_weighted": ece,
        "brier_size_weighted": brier,
        "win_rate": (
            sum(r.wins for r in results) / total_bets if total_bets else 0.0
        ),
    }


def run(label: str, df, feature_cols, odds_map, target, model_type, windows):
    print(f"\n[{label}] running {len(windows)} windows on "
          f"{len(feature_cols)} features...")
    results: list[WindowResult] = []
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
        print(
            f"  {win_label}: n={res.n_fights:3d} bets={res.n_bets:3d} "
            f"PnL={res.pnl:+7.2f} ROI=" + (
                f"{(res.pnl/res.wagered*100):+5.1f}%" if res.wagered else "  n/a"
            ) + f" ECE={res.ece:.3f}" if res.ece is not None
            else f"  {win_label}: skipped"
        )
    return results


def main(target: str = "over_2_5_rounds"):
    print("Building feature matrix (cached if fresh)...")
    df = build_feature_matrix()
    df = impute_with_weight_class_averages(df)
    df = df.dropna(subset=[target]).copy()
    df[target] = df[target].astype(int)

    all_cols = get_feature_columns(df)
    if getattr(config, "DROP_DEAD_WEIGHT_FEATURES", False):
        all_cols = drop_dead_weight_features(all_cols)
    elo_cols = [c for c in all_cols if is_elo_col(c)]
    base_cols = [c for c in all_cols if c not in elo_cols]
    print(f"Features: total={len(all_cols)}  elo={len(elo_cols)}  base={len(base_cols)}")

    conn = get_connection()
    odds_map = _fetch_odds_map(conn, LINE_TYPE_MAP[target])
    conn.close()
    print(f"Odds map: {len(odds_map)} fights with {target} closing lines")

    windows = quarterly_windows("2021-01-01", end=None)

    base_results = run("BASELINE (no Elo)", df, base_cols, odds_map, target,
                       "xgboost", windows)
    elo_results = run("WITH ELO", df, all_cols, odds_map, target, "xgboost", windows)

    base_agg = _aggregate(base_results)
    elo_agg = _aggregate(elo_results)

    print("\n" + "=" * 78)
    print(f"WF A/B aggregate — target={target}, "
          f"edge_thresh={config.EDGE_THRESHOLD}, "
          f"Kelly={config.KELLY_FRACTION:.4f}")
    print("=" * 78)
    print(f"{'metric':28s} {'baseline':>14s} {'+elo':>14s}  delta")
    for k in ("n_bets", "wagered", "pnl", "roi_pct", "win_rate",
              "ece_size_weighted", "brier_size_weighted"):
        b = base_agg[k]
        e = elo_agg[k]
        if b is None or e is None:
            print(f"{k:28s} {str(b):>14s} {str(e):>14s}")
            continue
        delta = e - b
        print(f"{k:28s} {b:>14.4f} {e:>14.4f}  Δ={delta:+.4f}")
    print(f"{'roi_ci95_pct (lo, hi)':28s} "
          f"[{base_agg['roi_ci95_pct'][0]:+5.2f}, {base_agg['roi_ci95_pct'][1]:+5.2f}] "
          f"  [{elo_agg['roi_ci95_pct'][0]:+5.2f}, {elo_agg['roi_ci95_pct'][1]:+5.2f}]")

    # Per-bet EV: PnL / n_bets
    if base_agg["n_bets"] and elo_agg["n_bets"]:
        ev_base = base_agg["pnl"] / base_agg["n_bets"]
        ev_elo = elo_agg["pnl"] / elo_agg["n_bets"]
        print(f"{'EV per bet (units)':28s} {ev_base:>14.4f} {ev_elo:>14.4f}  "
              f"Δ={ev_elo - ev_base:+.4f}")

    out = {
        "target": target,
        "baseline": base_agg,
        "with_elo": elo_agg,
        "elo_cols": sorted(elo_cols),
    }
    out_path = Path("data/wf_elo_ab.json")
    out_path.write_text(json.dumps(out, indent=2, default=float))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "over_2_5_rounds"
    main(target)
