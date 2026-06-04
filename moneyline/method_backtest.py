"""Backtest comparing binary moneyline vs. method-routing aggregation.

Same betting rules as ``moneyline.backtest`` (edge gate, 1/6 Kelly,
edge cap), but allows three probability-source modes per WF window:

    binary  : direct LightGBM binary classifier on fundamentals features
    method  : multinomial classifier on method-routing features, then
              aggregate to P(fav) = Σ P(fav_class)
    blend   : α · binary_p + (1 − α) · method_p, α searched per-call

Tracks for each mode: n_bets, ROI, bootstrap CI, gap_rec (model-vs-close
on bets), max drawdown.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

import config
from models.calibration import compute_ece
from moneyline.features.builder import build_moneyline_feature_matrix
from moneyline.method_model import run_walk_forward_method
from moneyline.walk_forward import (
    quarterly_windows, _default_lightgbm_factory, _fit_calibrated,
)
from predict.kelly import american_to_decimal


def _bootstrap_ci(returns: np.ndarray, n: int = 5000) -> tuple[float, float]:
    if len(returns) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(returns), size=(n, len(returns)))
    means = returns[idx].mean(axis=1) * 100
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _alpha_search(
    bin_w: list[np.ndarray],
    meth_w: list[np.ndarray],
    y_w: list[np.ndarray],
) -> tuple[float, list[tuple[float, float]]]:
    grid = np.linspace(0.0, 1.0, 21)
    best_a = 1.0
    best_b = float("inf")
    curve = []
    for a in grid:
        n_tot = 0
        bsum = 0.0
        for pb, pm, y in zip(bin_w, meth_w, y_w):
            p = a * pb + (1 - a) * pm
            bsum += len(y) * float(brier_score_loss(y, p))
            n_tot += len(y)
        if n_tot == 0:
            continue
        avg = bsum / n_tot
        curve.append((float(a), float(avg)))
        if avg < best_b:
            best_b = avg
            best_a = float(a)
    return best_a, curve


def _run_one_mode(
    windows_data: list[dict],
    *,
    edge_threshold: float,
    kelly_fraction: float,
    edge_cap: float,
    prob_key: str,
) -> dict[str, Any]:
    bankroll = 10_000.0
    peak = bankroll
    max_dd = 0.0
    all_returns: list[float] = []
    n_bets = wins = 0
    wagered = pnl = 0.0
    pairs_brier: list[tuple[int, float]] = []
    pairs_gap_rec: list[tuple[int, float]] = []

    for w in windows_data:
        p_pred = np.clip(w[prob_key], 1e-6, 1 - 1e-6)
        y = w["y"]
        p_close = w["p_close"]
        gaps_rec: list[float] = []
        bets_this = 0
        for i in range(len(y)):
            p_model_fav = float(p_pred[i])
            p_close_fav = float(p_close[i])
            edge_fav = p_model_fav - p_close_fav
            edge_dog = (1 - p_model_fav) - (1 - p_close_fav)
            side = None
            if edge_fav > edge_threshold and edge_fav >= edge_dog:
                side = "FAV"; p_side = p_model_fav; close_p = p_close_fav; odds = w["fav_odds"][i]
            elif edge_dog > edge_threshold and edge_dog > edge_fav:
                side = "DOG"; p_side = 1 - p_model_fav; close_p = 1 - p_close_fav; odds = w["dog_odds"][i]
            if side is None or p_side > edge_cap:
                continue
            dec = american_to_decimal(odds)
            b_profit = dec - 1.0
            f_kelly = max(0.0, (p_side * b_profit - (1 - p_side)) / b_profit) if b_profit > 0 else 0.0
            wager = min(bankroll * kelly_fraction * f_kelly, bankroll * 0.05)
            if wager < 1.0:
                continue
            won = (y[i] == 1 and side == "FAV") or (y[i] == 0 and side == "DOG")
            n_bets += 1
            bets_this += 1
            wagered += wager
            if won:
                payoff = wager * b_profit
                bankroll += payoff
                wins += 1
                all_returns.append(b_profit)
                pnl += payoff
            else:
                bankroll -= wager
                all_returns.append(-1.0)
                pnl += -wager
            peak = max(peak, bankroll)
            max_dd = max(max_dd, (peak - bankroll) / peak)
            gaps_rec.append(p_side - close_p)

        pairs_brier.append((len(y), float(brier_score_loss(y, p_pred))))
        if gaps_rec:
            pairs_gap_rec.append((bets_this, float(np.mean(gaps_rec))))

    arr = np.asarray(all_returns, dtype=float)
    lo, hi = _bootstrap_ci(arr) if len(arr) >= 2 else (float("nan"), float("nan"))

    def wavg(p):
        ws = sum(n for n, _ in p)
        return sum(n * v for n, v in p) / ws if ws else None

    return {
        "n_bets": int(n_bets),
        "wins": int(wins),
        "wagered": float(wagered),
        "pnl": float(pnl),
        "roi_pct": float((pnl / wagered * 100) if wagered else 0.0),
        "roi_ci95_pct": [lo, hi],
        "max_drawdown_pct": float(max_dd * 100),
        "brier": wavg(pairs_brier),
        "gap_rec_mean": wavg(pairs_gap_rec),
    }


def run_method_backtest(
    *,
    start: str = "2022-01-01",
    end: str | None = None,
    edge_threshold: float = 0.10,
    kelly_fraction: float = 1 / 6,
    edge_cap: float = 0.80,
    seed: int = 42,
    force_alpha: float | None = None,
) -> dict[str, Any]:
    bundle = build_moneyline_feature_matrix()
    df = bundle.df.copy()
    df["event_date"] = df["event_date"].astype(str)
    df = df.dropna(subset=["favorite_won"]).copy()
    df["favorite_won"] = df["favorite_won"].astype(int)

    aware_cols = bundle.cols["fundamentals"]
    method_cols = bundle.cols["method_routing"]

    factory = _default_lightgbm_factory()
    if seed != 42:
        from lightgbm import LGBMClassifier
        def factory():
            return LGBMClassifier(
                n_estimators=400, max_depth=4, learning_rate=0.03,
                num_leaves=15, min_child_samples=30, subsample=0.8,
                colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=1.0,
                objective="binary", metric="binary_logloss",
                random_state=int(seed), verbose=-1,
            )

    # Per window: train binary head + run method WF in parallel; collect.
    bin_w: list[np.ndarray] = []
    y_w: list[np.ndarray] = []
    bundles_per_window: list[dict] = []
    for label, w_start, w_end in quarterly_windows(start, end):
        train_df = df[df["event_date"] < w_start]
        val_df = df[(df["event_date"] >= w_start) & (df["event_date"] < w_end)]
        if len(train_df) < 200 or len(val_df) < 5:
            continue
        X_tr = train_df[aware_cols].to_numpy(dtype=float)
        y_tr = train_df["favorite_won"].to_numpy(dtype=int)
        X_va = val_df[aware_cols].to_numpy(dtype=float)
        y_va = val_df["favorite_won"].to_numpy(dtype=int)
        p_va, _ = _fit_calibrated(factory, X_tr, y_tr, train_df["event_date"], X_va)
        p_va = np.clip(p_va, 1e-6, 1 - 1e-6)
        bin_w.append(p_va)
        y_w.append(y_va)
        bundles_per_window.append({
            "label": label,
            "y": y_va,
            "p_close": val_df["p_fav_no_vig"].to_numpy(dtype=float),
            "fav_odds": val_df["favorite_odds"].astype(int).to_numpy(),
            "dog_odds": val_df["underdog_odds"].astype(int).to_numpy(),
            "binary": p_va,
        })

    # Method routing in parallel — same window layout
    mr = run_walk_forward_method(bundle.df, method_cols, start=start, end=end, seed=seed)
    if len(mr) != len(bundles_per_window):
        raise RuntimeError(
            f"Window count mismatch: binary={len(bundles_per_window)} method={len(mr)}"
        )
    for w_data, mw in zip(bundles_per_window, mr):
        w_data["method"] = np.clip(np.asarray(mw.p_fav_method, dtype=float), 1e-6, 1 - 1e-6)

    # Alpha search (or forced)
    alpha = force_alpha
    curve = []
    if alpha is None:
        meth_w = [w["method"] for w in bundles_per_window]
        alpha, curve = _alpha_search(bin_w, meth_w, y_w)

    # Build the blend column
    for w_data in bundles_per_window:
        w_data["blend"] = np.clip(
            alpha * w_data["binary"] + (1 - alpha) * w_data["method"],
            1e-6, 1 - 1e-6,
        )

    out: dict[str, Any] = {
        "seed": seed,
        "edge_threshold": edge_threshold,
        "edge_cap": edge_cap,
        "kelly_fraction": kelly_fraction,
        "alpha": float(alpha),
        "alpha_search_curve": curve,
        "modes": {},
    }
    for mode in ("binary", "method", "blend"):
        out["modes"][mode] = _run_one_mode(
            bundles_per_window,
            edge_threshold=edge_threshold,
            kelly_fraction=kelly_fraction,
            edge_cap=edge_cap,
            prob_key=mode,
        )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--edge", type=float, default=0.10)
    ap.add_argument("--cap", type=float, default=0.80)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force-alpha", type=float, default=None)
    ap.add_argument("--seeds", action="store_true",
                    help="Run a 5-seed robustness sweep on all modes.")
    ap.add_argument("--save", default=None)
    args = ap.parse_args()

    if args.seeds:
        all_runs = []
        for s in (17, 42, 101, 314, 2718):
            res = run_method_backtest(
                edge_threshold=args.edge, edge_cap=args.cap,
                seed=s, force_alpha=args.force_alpha,
            )
            print(f"\n=== seed {s} (α={res['alpha']:.2f}) ===")
            for mode, r in res["modes"].items():
                print(f"  {mode:6s}: n={r['n_bets']:3d}  ROI={r['roi_pct']:+6.2f}%  "
                      f"PnL={r['pnl']:+7.0f}  gap={r['gap_rec_mean'] or 0:+.4f}  "
                      f"CI=[{r['roi_ci95_pct'][0]:+.2f},{r['roi_ci95_pct'][1]:+.2f}]")
            all_runs.append(res)

        print("\n=== seed summary by mode ===")
        for mode in ("binary", "method", "blend"):
            rois = [r["modes"][mode]["roi_pct"] for r in all_runs]
            pnls = [r["modes"][mode]["pnl"] for r in all_runs]
            n_pos = sum(1 for x in rois if x > 0)
            print(f"  {mode:6s}: ROI mean={np.mean(rois):+6.2f}%  "
                  f"PnL mean=${np.mean(pnls):+7.0f}  positive {n_pos}/5")
        out = {"runs": all_runs}
    else:
        out = run_method_backtest(
            edge_threshold=args.edge, edge_cap=args.cap,
            seed=args.seed, force_alpha=args.force_alpha,
        )
        for k, v in out.items():
            if k == "modes":
                for mode, r in v.items():
                    print(f"  {mode}: {r}")
            elif k == "alpha_search_curve":
                print(f"  {k}: " + ", ".join(f"α={a:.2f}→{b:.4f}" for a, b in v))
            else:
                print(f"  {k}: {v}")

    if args.save:
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        with open(args.save, "w") as f:
            json.dump(out, f, indent=2, default=str)
        print(f"saved → {args.save}")


if __name__ == "__main__":
    main()
