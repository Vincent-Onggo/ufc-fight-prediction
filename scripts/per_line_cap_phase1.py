"""Per-line edge cap extension — Phase 1 of the 2026-04-27 follow-up.

For each of (over_1_5_rounds, over_3_5_rounds, over_4_5_rounds):
    1. Run a WF baseline (USE_EDGE_CAP=False) with per-bet retention.
    2. Compute the edge-decile analysis (n, edge_mean, kelly_mean, win%,
       ROI%, EV/bet per decile + Spearman ρ on the decile-vs-ROI ranking).
    3. Decide whether the leak is present:
         leak_present := (rho < 0.3) AND (deciles 8-9 PnL loss is more
                          than 10 % of total baseline PnL loss).
    4. If the leak is present, sweep counterfactual cap thresholds at
       {0.60..0.90} on the baseline bets and pick the round-number
       threshold at the upper-regime peak.

Saves:
    data/wf_<line>_baseline_with_bets.json
    data/wf_<line>_decile_analysis.json
    data/wf_<line>_cap_search.json (only for leaky lines)
    data/wf_edge_cap_per_line_phase1.json (combined index)
"""

import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

# Ensure project root on path when run as script.
sys.path.insert(0, ".")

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
    return {
        "n_windows": len(results),
        "n_bets": total_bets,
        "wagered": total_wagered,
        "pnl": total_pnl,
        "roi_pct": overall_roi,
        "roi_ci95_pct": [lo, hi],
        "win_rate": sum(r.wins for r in results) / total_bets if total_bets else 0.0,
        "ev_per_bet": total_pnl / total_bets if total_bets else 0.0,
    }


def _serialize_window(r: WindowResult) -> dict:
    d = asdict(r)
    for k in ("p_aware", "p_blind", "y_win", "fids"):
        d.pop(k, None)
    return d


def run_baseline_arm(label, df, feature_cols, odds_map, target, model_type, windows):
    print(f"\n[{label}] {len(feature_cols)} features, {len(windows)} windows")
    setattr(config, "USE_EDGE_CAP", False)
    setattr(config, "USE_KELLY_TAPER", False)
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


def collect_bets(results):
    bets = []
    for w in results:
        for b in w.bets:
            bb = dict(b)
            bb["window"] = w.label
            bets.append(bb)
    return bets


def decile_analysis(bets):
    if len(bets) < 10:
        return {"insufficient": True, "n": len(bets)}
    edges = np.array([b["edge"] for b in bets])
    order = np.argsort(edges)
    decile_ids = np.empty(len(edges), dtype=int)
    bins = np.array_split(order, 10)
    for did, idxs in enumerate(bins):
        decile_ids[idxs] = did

    rows = []
    for did in range(10):
        sub = [bets[i] for i in range(len(bets)) if decile_ids[i] == did]
        n = len(sub)
        wagered = sum(b["stake"] for b in sub)
        pnl = sum(b["pnl"] for b in sub)
        wins = sum(b["won"] for b in sub)
        roi = (pnl / wagered * 100) if wagered else 0.0
        ev = pnl / n if n else 0.0
        wr = wins / n if n else 0.0
        edge_m = float(np.mean([b["edge"] for b in sub]))
        kelly_m = float(np.mean([b["kelly_frac_applied"] for b in sub]))
        rows.append({
            "decile": did, "n": n, "edge_mean": edge_m,
            "kelly_mean": kelly_m, "win_rate": wr,
            "roi_pct": roi, "ev_per_bet": ev,
            "wagered": wagered, "pnl": pnl,
        })

    deciles_arr = np.arange(10, dtype=float)
    roi_arr = np.array([r["roi_pct"] for r in rows], dtype=float)
    roi_ranks = np.argsort(np.argsort(roi_arr))
    rho = float(np.corrcoef(deciles_arr, roi_ranks)[0, 1])
    top2_pnl = sum(r["pnl"] for r in rows if r["decile"] >= 8)
    bot2_pnl = sum(r["pnl"] for r in rows if r["decile"] <= 1)
    total_pnl = sum(r["pnl"] for r in rows)

    # Leak rule: rho < 0.3 AND deciles 8-9 lose > 10% of total absolute
    # (negative) PnL. If the baseline made money overall, the leak is not
    # the dominant pathology; treat as not present.
    leak_pnl_share = None
    if total_pnl < 0:
        leak_pnl_share = top2_pnl / total_pnl  # both negative ⇒ positive ratio
    leak_present = (
        rho < 0.3
        and total_pnl < 0
        and (top2_pnl < 0 and abs(top2_pnl) > 0.10 * abs(total_pnl))
    )

    return {
        "rows": rows,
        "spearman_rho": rho,
        "top2_pnl": top2_pnl,
        "bot2_pnl": bot2_pnl,
        "total_pnl": total_pnl,
        "deciles_8_9_share_of_loss": leak_pnl_share,
        "leak_present": leak_present,
    }


def cap_search(bets, thresholds=(0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90)):
    rows = []
    total_n = len(bets)
    total_wagered = sum(b["stake"] for b in bets)
    total_pnl = sum(b["pnl"] for b in bets)
    base_roi = (total_pnl / total_wagered * 100) if total_wagered else 0.0
    for thr in thresholds:
        kept = [b for b in bets if b["model_p"] <= thr]
        n = len(kept)
        wagered = sum(b["stake"] for b in kept)
        pnl = sum(b["pnl"] for b in kept)
        roi = (pnl / wagered * 100) if wagered else 0.0
        rows.append({
            "threshold": thr,
            "n_kept": n,
            "drop_pct": 100 * (1 - n / total_n) if total_n else 0.0,
            "wagered": wagered,
            "pnl": pnl,
            "roi_pct": roi,
            "delta_vs_baseline_pp": roi - base_roi,
        })
    return {"baseline_roi_pct": base_roi, "rows": rows}


def pick_threshold(cap_rows):
    """Pick round-number threshold at upper-regime peak (skip 0.60 if it's
    the global max — it usually drops too many bets).

    Heuristic, mirroring Phase 1 of the prior overnight run:
        among thresholds in [0.70, 0.85], pick the one with the best
        ROI; tie-break to the higher threshold (drops fewer bets).
        If 0.85 is best by < 0.5pp over 0.80, prefer 0.80 ("flattening").
    """
    upper = [r for r in cap_rows if 0.70 <= r["threshold"] <= 0.85]
    if not upper:
        return None
    best = max(upper, key=lambda r: r["roi_pct"])
    # Flattening preference: if 0.80 is within 0.5pp of best, pick 0.80.
    eighty = next((r for r in upper if abs(r["threshold"] - 0.80) < 1e-6), None)
    if eighty and (best["roi_pct"] - eighty["roi_pct"]) < 0.5:
        return 0.80
    return best["threshold"]


def process_line(target, df, feature_cols, conn, windows, model_type="xgboost"):
    line_short = target.replace("_rounds", "")  # over_1_5
    print(f"\n{'='*72}\nLine: {target}\n{'='*72}")
    odds_map = _fetch_odds_map(conn, LINE_TYPE_MAP[target])
    print(f"  odds rows: {len(odds_map)}")

    # 1. Baseline
    base_results = run_baseline_arm(
        f"BASELINE {target}", df, feature_cols, odds_map, target,
        model_type, windows,
    )
    base_agg = _aggregate(base_results)
    bets = collect_bets(base_results)
    print(f"\n  baseline n_bets={base_agg['n_bets']} ROI={base_agg['roi_pct']:+.2f}%  "
          f"PnL=${base_agg['pnl']:+,.0f}")

    # Save baseline-with-bets
    out_baseline = {
        "target": target,
        "phase": "Phase 1 — per-line baseline with bets",
        "aggregate": base_agg,
        "windows": [_serialize_window(r) for r in base_results],
    }
    Path(f"data/wf_{line_short}_baseline_with_bets.json").write_text(
        json.dumps(out_baseline, indent=2, default=float))

    # 2. Decile analysis
    dec = decile_analysis(bets)
    if dec.get("insufficient"):
        print(f"  INSUFFICIENT bets ({dec['n']}) for decile analysis — skipping.")
        Path(f"data/wf_{line_short}_decile_analysis.json").write_text(
            json.dumps(dec, indent=2, default=float))
        return {
            "target": target,
            "baseline": base_agg,
            "decile": dec,
            "leak_present": False,
            "skip_reason": f"insufficient_bets:{dec['n']}",
        }
    print(f"\n  Edge deciles ({target}):")
    print(f"  {'decile':>6s} {'n':>5s} {'edge_mean':>10s} {'kelly_mean':>11s} "
          f"{'win%':>7s} {'ROI%':>7s} {'EV/bet':>9s}")
    for r in dec["rows"]:
        print(f"  {r['decile']:>6d} {r['n']:>5d} {r['edge_mean']:>+10.4f} "
              f"{r['kelly_mean']:>11.4f} {r['win_rate']*100:>6.1f}% "
              f"{r['roi_pct']:>+7.2f} {r['ev_per_bet']:>+9.3f}")
    print(f"  Spearman ρ: {dec['spearman_rho']:+.3f}  "
          f"top2 PnL: ${dec['top2_pnl']:+,.0f}  "
          f"bot2 PnL: ${dec['bot2_pnl']:+,.0f}")
    print(f"  leak_present: {dec['leak_present']}")
    Path(f"data/wf_{line_short}_decile_analysis.json").write_text(
        json.dumps(dec, indent=2, default=float))

    if not dec["leak_present"]:
        print(f"  → no leak on {target}, cap not applicable (skipping cap search)")
        return {
            "target": target,
            "baseline": base_agg,
            "decile": dec,
            "leak_present": False,
        }

    # 3. Cap threshold search
    print(f"\n  Cap threshold search on {target}:")
    cap = cap_search(bets)
    print(f"  baseline ROI = {cap['baseline_roi_pct']:+.2f}%")
    print(f"  {'thr':>5s} {'drop%':>7s} {'n_kept':>7s} {'ROI%':>8s} "
          f"{'Δpp':>7s}")
    for r in cap["rows"]:
        print(f"  {r['threshold']:>5.2f} {r['drop_pct']:>6.1f}% "
              f"{r['n_kept']:>7d} {r['roi_pct']:>+8.2f} "
              f"{r['delta_vs_baseline_pp']:>+7.2f}")
    chosen = pick_threshold(cap["rows"])
    print(f"  → chosen threshold: {chosen}")
    cap["chosen_threshold"] = chosen
    Path(f"data/wf_{line_short}_cap_search.json").write_text(
        json.dumps(cap, indent=2, default=float))

    return {
        "target": target,
        "baseline": base_agg,
        "decile": dec,
        "leak_present": True,
        "cap_search": cap,
        "chosen_threshold": chosen,
    }


def main():
    t0 = time.time()
    setattr(config, "USE_ELO_FEATURES", False)
    setattr(config, "USE_FIXED_STYLE_CLASH", False)
    # Force off for clean baseline.
    setattr(config, "USE_EDGE_CAP", False)
    setattr(config, "USE_KELLY_TAPER", False)

    print("Building canonical legacy matrix...")
    df_full = build_feature_matrix(rebuild=True)
    df_full = impute_with_weight_class_averages(df_full)
    feature_cols = get_feature_columns(df_full)
    if getattr(config, "DROP_DEAD_WEIGHT_FEATURES", False):
        feature_cols = drop_dead_weight_features(feature_cols)
    print(f"  features: {len(feature_cols)}")

    conn = get_connection()
    windows = quarterly_windows("2021-01-01", end=None)

    summary = {}
    for target in ("over_1_5_rounds", "over_3_5_rounds", "over_4_5_rounds"):
        df = df_full.dropna(subset=[target]).copy()
        df[target] = df[target].astype(int)
        try:
            summary[target] = process_line(target, df, feature_cols, conn, windows)
        except Exception as e:
            print(f"  ERROR on {target}: {type(e).__name__}: {e}")
            summary[target] = {"target": target, "error": str(e)}

    conn.close()

    Path("data/wf_edge_cap_per_line_phase1.json").write_text(
        json.dumps(summary, indent=2, default=float))

    elapsed = time.time() - t0
    print(f"\nTotal Phase 1 step 1-3 runtime: {elapsed:.1f}s")
    print(f"Wrote data/wf_edge_cap_per_line_phase1.json")
    return summary


if __name__ == "__main__":
    main()
