"""Part 3 audit — α grid sweep, ECE gate, CLV gate, and feature-source ranking.

Runs the walk-forward once in blend mode (trains market-aware + market-blind
siblings per quarter), caches their OOF-calibrated predictions, then
post-hoc evaluates every α on a 21-point grid (0.00 → 1.00 in 0.05 steps).
For each α, reports:

* Size-weighted ECE / Brier across windows
* Size-weighted ECE / Brier on the ECE-gated subset (drop windows with
  ECE > ECE_GATE — default 0.08 to catch the worst miscalibration)
* Total ROI and bootstrap 95 % CI on per-bet returns
* Model-vs-close gap (``gap_all``) and recommendation-only gap
  (``gap_rec``) plus ΔCLV = mean(p_model − p_close) across *bet* fights
  on the bet side, with bootstrap 95 % CI
* Fraction of windows passing the ECE gate

Also trains one XGBoost head on the full odds-era, runs TreeSHAP, and
buckets mean |SHAP| by feature-source (market / cardio / venue / style /
recency / referee / base).

Usage
-----
    python -m scripts.part3_sweep
    python -m scripts.part3_sweep --save data/part3_sweep.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

warnings.filterwarnings("ignore")
sys.path.insert(0, ".")

import config
from features.engineer import (
    build_feature_matrix,
    get_feature_columns,
    impute_with_weight_class_averages,
)
from features.market_features import get_market_feature_columns
from models.train_over_under import (
    _create_model,
    _default_params,
    compute_sample_weights,
)
from models.calibration import (
    compute_ece,
    cross_fit_oof_predictions,
    select_best_calibrator,
)
from predict.kelly import american_to_decimal, no_vig_probabilities
from scripts.walk_forward_backtest import (
    LINE_TYPE_MAP,
    _fetch_odds_map,
    _fit_calibrated_branch,
    quarterly_windows,
)


ECE_GATE = 0.08  # windows with ECE above this are considered miscalibrated


@dataclass
class CachedWindow:
    label: str
    start: str
    end: str
    y: np.ndarray
    fids: np.ndarray
    p_aware: np.ndarray
    p_blind: np.ndarray
    n_fights: int
    n_with_odds: int
    odds: dict[str, tuple[int, int]]


def _train_windows_cached(
    target: str,
    model_type: str,
    start: str,
    end: str | None,
) -> list[CachedWindow]:
    """Run the WF training pass once and cache per-window predictions."""
    from database.db import get_connection
    from rich.console import Console

    console = Console()

    df = build_feature_matrix()
    df = impute_with_weight_class_averages(df)
    df = df.dropna(subset=[target]).copy()
    df[target] = df[target].astype(int)
    feature_cols = get_feature_columns(df)
    blind_cols_drop = set(get_market_feature_columns())
    blind_feature_cols = [c for c in feature_cols if c not in blind_cols_drop]

    conn = get_connection()
    odds_map = _fetch_odds_map(conn, LINE_TYPE_MAP[target])
    conn.close()

    windows = quarterly_windows(start, end)
    cache: list[CachedWindow] = []
    params = _default_params(model_type)

    for label, w_start, w_end in windows:
        tr = df[df["event_date"] < w_start]
        win = df[(df["event_date"] >= w_start) & (df["event_date"] < w_end)]
        if len(tr) < 200 or len(win) < 5:
            continue
        console.print(f"  [dim]training {label}  train={len(tr)} win={len(win)}[/]")

        X_tr = tr[feature_cols].values
        y_tr = tr[target].astype(int).values
        w_tr = compute_sample_weights(tr["event_date"])
        train_dates = tr["event_date"]
        X_win = win[feature_cols].values
        y_win = win[target].astype(int).values

        p_aware = _fit_calibrated_branch(
            model_type, params, X_tr, y_tr, w_tr, train_dates, X_win,
        )

        X_tr_b = tr[blind_feature_cols].values
        X_win_b = win[blind_feature_cols].values
        p_blind = _fit_calibrated_branch(
            model_type, params, X_tr_b, y_tr, w_tr, train_dates, X_win_b,
        )

        fids = win["fight_id"].values
        n_with_odds = sum(1 for f in fids if f in odds_map)
        win_odds = {f: odds_map[f] for f in fids if f in odds_map}

        cache.append(CachedWindow(
            label=label,
            start=w_start,
            end=w_end,
            y=y_win,
            fids=np.asarray(fids),
            p_aware=p_aware,
            p_blind=p_blind,
            n_fights=len(win),
            n_with_odds=n_with_odds,
            odds=win_odds,
        ))

    return cache


def _evaluate_alpha(
    cache: list[CachedWindow],
    alpha: float,
    edge_threshold: float,
    kelly_fraction: float,
    per_bet_cap: float,
    max_lines_per_fight: int,
) -> dict[str, Any]:
    """Given cached per-window aware+blind probs, evaluate one α value."""
    per_window = []
    all_returns: list[float] = []
    all_gaps_all: list[float] = []
    all_gaps_rec: list[float] = []

    for w in cache:
        p_win = alpha * w.p_aware + (1.0 - alpha) * w.p_blind

        # Window-level classification metrics
        ece = float(compute_ece(w.y, p_win))
        brier = float(brier_score_loss(w.y, p_win))
        try:
            auc = float(roc_auc_score(w.y, p_win)) if len(set(w.y)) > 1 else None
        except Exception:
            auc = None

        gaps_all: list[float] = []
        gaps_rec: list[float] = []
        bets_info: list[dict] = []
        for i, fid in enumerate(w.fids):
            if fid not in w.odds:
                continue
            oo, uo = w.odds[fid]
            p_over_nv, p_under_nv = no_vig_probabilities(oo, uo)
            gap = float(p_win[i] - p_over_nv)
            gaps_all.append(gap)

            over_edge = p_win[i] - p_over_nv
            under_edge = (1 - p_win[i]) - p_under_nv
            best = None
            if over_edge > edge_threshold:
                best = ("OVER", float(over_edge), oo, p_over_nv, p_under_nv)
            if under_edge > edge_threshold and under_edge > over_edge:
                best = ("UNDER", float(under_edge), uo, p_over_nv, p_under_nv)
            if best is None:
                continue
            side, edge, odds, p_o, p_u = best
            bets_info.append({
                "i": i, "side": side, "edge": edge, "odds": odds,
                "p_over_nv": p_o, "p_under_nv": p_u, "fid": fid,
            })

        # MAX_LINES_PER_FIGHT — fake here (1 line per fight per WF spec)
        # but keep the logic for symmetry.
        by_fight: dict[str, list[dict]] = {}
        for b in bets_info:
            by_fight.setdefault(b["fid"], []).append(b)
        recs: list[dict] = []
        for _, items in by_fight.items():
            items.sort(key=lambda x: x["edge"], reverse=True)
            recs.extend(items[:max_lines_per_fight])

        bankroll = 10_000.0
        start_br = bankroll
        wins = 0
        n_bets = 0
        wagered = 0.0
        returns: list[float] = []
        for b in recs:
            side = b["side"]
            odds = b["odds"]
            i = b["i"]
            p = p_win[i] if side == "OVER" else 1 - p_win[i]
            dec = american_to_decimal(odds)
            profit = dec - 1.0
            f_k = max(0.0, (p * profit - (1 - p)) / profit) if profit > 0 else 0.0
            wager = min(bankroll * kelly_fraction * f_k, bankroll * per_bet_cap)
            if wager < 1.0:
                continue
            actual = w.y[i]
            is_win = (actual == 1 and side == "OVER") or (actual == 0 and side == "UNDER")
            n_bets += 1
            wagered += wager
            if is_win:
                bankroll += wager * profit
                wins += 1
                returns.append(profit)
            else:
                bankroll -= wager
                returns.append(-1.0)

            rec_gap = (
                p_win[i] - b["p_over_nv"] if side == "OVER"
                else (1 - p_win[i]) - b["p_under_nv"]
            )
            gaps_rec.append(float(rec_gap))

        pnl = bankroll - start_br
        roi = (pnl / wagered * 100) if wagered else 0.0
        per_window.append({
            "label": w.label,
            "n_fights": w.n_fights,
            "n_with_odds": w.n_with_odds,
            "auc": auc,
            "brier": brier,
            "ece": ece,
            "n_bets": n_bets,
            "wins": wins,
            "wagered": wagered,
            "pnl": pnl,
            "roi_pct": roi,
            "gap_all": float(np.mean(gaps_all)) if gaps_all else None,
            "gap_rec": float(np.mean(gaps_rec)) if gaps_rec else None,
        })
        all_returns.extend(returns)
        all_gaps_all.extend(gaps_all)
        all_gaps_rec.extend(gaps_rec)

    def wavg_pairs(pairs):
        ws = sum(n for n, _ in pairs)
        if ws == 0:
            return None
        return sum(n * v for n, v in pairs) / ws

    briers_all = [(w["n_fights"], w["brier"]) for w in per_window]
    eces_all = [(w["n_fights"], w["ece"]) for w in per_window]
    gated = [w for w in per_window if w["ece"] <= ECE_GATE]
    briers_gated = [(w["n_fights"], w["brier"]) for w in gated]
    eces_gated = [(w["n_fights"], w["ece"]) for w in gated]

    total_wagered = sum(w["wagered"] for w in per_window)
    total_pnl = sum(w["pnl"] for w in per_window)
    gated_wagered = sum(w["wagered"] for w in gated)
    gated_pnl = sum(w["pnl"] for w in gated)

    def boot_ci(arr, n_iter=5000, seed=42):
        arr = np.asarray(arr, dtype=float)
        if len(arr) < 2:
            return (float("nan"), float("nan"))
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(arr), size=(n_iter, len(arr)))
        m = arr[idx].mean(axis=1)
        return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))

    roi_ci = boot_ci(np.asarray(all_returns) * 100)
    gap_rec_arr = np.asarray(all_gaps_rec)
    clv_ci = boot_ci(gap_rec_arr)

    return {
        "alpha": alpha,
        "windows_total": len(per_window),
        "windows_gated": len(gated),
        "n_bets_total": sum(w["n_bets"] for w in per_window),
        "wagered": total_wagered,
        "pnl": total_pnl,
        "roi_pct": (total_pnl / total_wagered * 100) if total_wagered else 0.0,
        "roi_ci95": list(roi_ci),
        "gated_n_bets": sum(w["n_bets"] for w in gated),
        "gated_wagered": gated_wagered,
        "gated_pnl": gated_pnl,
        "gated_roi_pct": (gated_pnl / gated_wagered * 100) if gated_wagered else 0.0,
        "brier_size_weighted": wavg_pairs(briers_all),
        "ece_size_weighted": wavg_pairs(eces_all),
        "brier_size_weighted_gated": wavg_pairs(briers_gated),
        "ece_size_weighted_gated": wavg_pairs(eces_gated),
        "gap_all_mean": float(np.mean(all_gaps_all)) if all_gaps_all else None,
        "gap_rec_mean": float(np.mean(all_gaps_rec)) if all_gaps_rec else None,
        "clv_rec_ci95": list(clv_ci),
        "per_window": per_window,
    }


def run_sweep(
    target: str,
    model_type: str,
    start: str,
    end: str | None,
    save_path: str | None,
) -> dict[str, Any]:
    from rich.console import Console
    from rich.table import Table

    console = Console()
    console.print(f"[bold]Part 3 sweep — {target}/{model_type}  start={start}[/]")

    cache = _train_windows_cached(target, model_type, start, end)
    console.print(f"[dim]Cached {len(cache)} windows. Sweeping α grid.[/]")

    alphas = np.round(np.linspace(0.0, 1.0, 21), 3)
    results = []
    for a in alphas:
        r = _evaluate_alpha(
            cache, float(a),
            edge_threshold=config.EDGE_THRESHOLD,
            kelly_fraction=config.KELLY_FRACTION,
            per_bet_cap=0.05,
            max_lines_per_fight=getattr(config, "MAX_LINES_PER_FIGHT", 2),
        )
        results.append(r)

    # Summary table
    table = Table(title="α grid sweep")
    for col in ("α", "ECE", "Brier", "ROI%", "ROI 95%CI",
                "bets", "windows_gated", "ECE_gated", "ROI_gated%",
                "gap_all", "gap_rec", "ΔCLV CI"):
        table.add_column(col, justify="right")

    best_alpha_by = {"ece": None, "brier": None, "roi": None, "clv_rec": None}
    best = {"ece": 1.0, "brier": 1.0, "roi": -1e9, "clv_rec": -1e9}
    for r in results:
        if r["ece_size_weighted"] is not None and r["ece_size_weighted"] < best["ece"]:
            best["ece"] = r["ece_size_weighted"]
            best_alpha_by["ece"] = r["alpha"]
        if r["brier_size_weighted"] is not None and r["brier_size_weighted"] < best["brier"]:
            best["brier"] = r["brier_size_weighted"]
            best_alpha_by["brier"] = r["alpha"]
        if r["roi_pct"] > best["roi"]:
            best["roi"] = r["roi_pct"]
            best_alpha_by["roi"] = r["alpha"]
        if r["gap_rec_mean"] is not None and r["gap_rec_mean"] > best["clv_rec"]:
            best["clv_rec"] = r["gap_rec_mean"]
            best_alpha_by["clv_rec"] = r["alpha"]

        ci = r["roi_ci95"]
        clv_ci = r["clv_rec_ci95"]
        table.add_row(
            f"{r['alpha']:.2f}",
            f"{r['ece_size_weighted']:.4f}" if r['ece_size_weighted'] is not None else "—",
            f"{r['brier_size_weighted']:.4f}" if r['brier_size_weighted'] is not None else "—",
            f"{r['roi_pct']:+.2f}",
            f"[{ci[0]:+.1f},{ci[1]:+.1f}]",
            str(r["n_bets_total"]),
            f"{r['windows_gated']}/{r['windows_total']}",
            f"{r['ece_size_weighted_gated']:.4f}" if r['ece_size_weighted_gated'] is not None else "—",
            f"{r['gated_roi_pct']:+.2f}",
            f"{r['gap_all_mean']:+.3f}" if r['gap_all_mean'] is not None else "—",
            f"{r['gap_rec_mean']:+.3f}" if r['gap_rec_mean'] is not None else "—",
            f"[{clv_ci[0]:+.3f},{clv_ci[1]:+.3f}]",
        )
    console.print(table)

    console.print("\n[bold]Optimum by metric[/]")
    for k, a in best_alpha_by.items():
        console.print(f"  {k}: α={a}  value={best[k]:.4f}")

    out = {
        "target": target,
        "model_type": model_type,
        "ece_gate": ECE_GATE,
        "alpha_grid": results,
        "best_alpha_by": best_alpha_by,
        "best_value_by": best,
    }

    if save_path:
        for r in out["alpha_grid"]:
            r.pop("per_window", None)  # heavy; keep in-memory only
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(out, f, indent=2, default=lambda o: float(o) if isinstance(o, np.floating) else o.item() if isinstance(o, np.integer) else None)
        console.print(f"Saved sweep to {save_path}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", default="over_2_5_rounds")
    ap.add_argument("--model", default="xgboost")
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--save", default="data/part3_sweep.json")
    args = ap.parse_args()
    run_sweep(
        target=args.target,
        model_type=args.model,
        start=args.start,
        end=args.end,
        save_path=args.save,
    )
