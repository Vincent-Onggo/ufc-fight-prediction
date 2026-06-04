"""Market-aware × market-blind blending for the moneyline model.

Mirrors the totals model's ``--blend`` mode. Per WF window:

    aware head : market + lean age   (production "fundamentals" preset)
    blind head : lean age only       (no closing-line price feature)

Each head is trained and OOF-calibrated independently. Blended probability
is ``α · aware + (1 − α) · blind`` where α is picked by minimizing
size-weighted Brier across all WF windows. The betting loop then re-runs
on the blended probabilities and reports ROI / gap_rec / CI.

Why try this:
    Concatenating market + age into one LightGBM means both feature
    types fight for the same gradient. The market column dominates,
    and age signal that's *orthogonal* to market gets washed out. A
    market-blind sibling can chase that orthogonal signal cleanly,
    and the blend at the end recombines.

Outcome cases:
    α ≈ 1.0 → blind head adds nothing on Brier; ship the aware-only
              production model and stop.
    α < 1.0 → blind head's signal is real and orthogonal; blend
              improves Brier; check whether ROI / gap_rec also improve
              before declaring shippability.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, field, asdict
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

import config
from models.calibration import compute_ece
from moneyline.features.builder import build_moneyline_feature_matrix
from moneyline.walk_forward import (
    quarterly_windows, _default_lightgbm_factory, _fit_calibrated,
)
from moneyline.features import age as age_mod
from predict.kelly import american_to_decimal


@dataclass
class BlendWindowResult:
    label: str
    n_train: int
    n_val: int
    p_aware: list[float] = field(default_factory=list)
    p_blind: list[float] = field(default_factory=list)
    p_blend: list[float] = field(default_factory=list)
    y_true: list[int] = field(default_factory=list)
    p_fav_market: list[float] = field(default_factory=list)
    fav_odds: list[int] = field(default_factory=list)
    dog_odds: list[int] = field(default_factory=list)
    fight_ids: list[str] = field(default_factory=list)
    brier_aware: float | None = None
    brier_blind: float | None = None
    brier_blend: float | None = None
    n_bets: int = 0
    wins: int = 0
    wagered: float = 0.0
    pnl: float = 0.0
    bet_returns: list[float] = field(default_factory=list)
    gap_rec: float | None = None


def _train_two_heads(
    bundle, *, start: str, end: str | None, seed: int,
):
    """Per-window twin training. Returns list of BlendWindowResult with
    raw aware/blind probs filled, betting metrics empty."""
    df = bundle.df.copy()
    df["event_date"] = df["event_date"].astype(str)
    df = df.dropna(subset=["favorite_won"]).copy()
    df["favorite_won"] = df["favorite_won"].astype(int)

    aware_cols = bundle.cols["fundamentals"]
    # Blind = aware minus market column.
    blind_cols = [c for c in aware_cols if c != "p_fav_no_vig"]
    if not blind_cols:
        # Shouldn't happen with current preset, but guard.
        blind_cols = age_mod.feature_columns_lean()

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

    out: list[BlendWindowResult] = []
    for label, w_start, w_end in quarterly_windows(start, end):
        train_df = df[df["event_date"] < w_start]
        val_df = df[(df["event_date"] >= w_start) & (df["event_date"] < w_end)]
        if len(train_df) < 200 or len(val_df) < 5:
            continue

        X_tr_a = train_df[aware_cols].to_numpy(dtype=float)
        X_tr_b = train_df[blind_cols].to_numpy(dtype=float)
        y_tr = train_df["favorite_won"].to_numpy(dtype=int)
        X_va_a = val_df[aware_cols].to_numpy(dtype=float)
        X_va_b = val_df[blind_cols].to_numpy(dtype=float)
        y_va = val_df["favorite_won"].to_numpy(dtype=int)

        # Each head gets its own OOF calibration.
        p_aware, _ = _fit_calibrated(factory, X_tr_a, y_tr, train_df["event_date"], X_va_a)
        p_blind, _ = _fit_calibrated(factory, X_tr_b, y_tr, train_df["event_date"], X_va_b)
        p_aware = np.clip(p_aware, 1e-6, 1 - 1e-6)
        p_blind = np.clip(p_blind, 1e-6, 1 - 1e-6)

        win = BlendWindowResult(
            label=label, n_train=len(train_df), n_val=len(val_df),
            p_aware=p_aware.tolist(), p_blind=p_blind.tolist(),
            y_true=y_va.tolist(),
            p_fav_market=val_df["p_fav_no_vig"].to_numpy(dtype=float).tolist(),
            fav_odds=val_df["favorite_odds"].astype(int).tolist(),
            dog_odds=val_df["underdog_odds"].astype(int).tolist(),
            fight_ids=val_df["fight_id"].astype(str).tolist(),
            brier_aware=float(brier_score_loss(y_va, p_aware)),
            brier_blind=float(brier_score_loss(y_va, p_blind)),
        )
        out.append(win)
    return out


def _search_alpha(windows: list[BlendWindowResult]) -> tuple[float, float, list[tuple[float, float]]]:
    """Pick α minimizing size-weighted Brier across windows. Return curve."""
    grid = np.linspace(0.0, 1.0, 21)
    curve: list[tuple[float, float]] = []
    best_alpha = 1.0
    best_brier = float("inf")
    for a in grid:
        n_tot = 0
        bsum = 0.0
        for w in windows:
            y = np.asarray(w.y_true, dtype=int)
            pa = np.asarray(w.p_aware, dtype=float)
            pb = np.asarray(w.p_blind, dtype=float)
            p = a * pa + (1 - a) * pb
            bsum += len(y) * float(brier_score_loss(y, p))
            n_tot += len(y)
        if n_tot == 0:
            continue
        b_avg = bsum / n_tot
        curve.append((float(a), float(b_avg)))
        if b_avg < best_brier:
            best_brier = float(b_avg)
            best_alpha = float(a)
    return best_alpha, best_brier, curve


def _bootstrap_ci(returns: np.ndarray, n: int = 5000) -> tuple[float, float]:
    if len(returns) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(returns), size=(n, len(returns)))
    means = returns[idx].mean(axis=1) * 100
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _run_betting_loop(
    windows: list[BlendWindowResult], alpha: float, *,
    edge_threshold: float, kelly_fraction: float, edge_cap: float,
) -> dict[str, Any]:
    """Re-run the betting loop using blended probabilities at the chosen α."""
    bankroll = 10_000.0
    start_bankroll = bankroll
    peak = bankroll
    max_dd = 0.0
    all_returns: list[float] = []

    for w in windows:
        pa = np.asarray(w.p_aware, dtype=float)
        pb = np.asarray(w.p_blind, dtype=float)
        p_blend = np.clip(alpha * pa + (1 - alpha) * pb, 1e-6, 1 - 1e-6)
        w.p_blend = p_blend.tolist()
        y = np.asarray(w.y_true, dtype=int)
        p_close = np.asarray(w.p_fav_market, dtype=float)
        gaps_rec: list[float] = []
        w.brier_blend = float(brier_score_loss(y, p_blend))

        for i in range(len(y)):
            p_model_fav = float(p_blend[i])
            p_close_fav = float(p_close[i])
            edge_fav = p_model_fav - p_close_fav
            edge_dog = (1 - p_model_fav) - (1 - p_close_fav)
            side = None
            if edge_fav > edge_threshold and edge_fav >= edge_dog:
                side = "FAV"; p_side = p_model_fav; close_p = p_close_fav; odds = w.fav_odds[i]
            elif edge_dog > edge_threshold and edge_dog > edge_fav:
                side = "DOG"; p_side = 1 - p_model_fav; close_p = 1 - p_close_fav; odds = w.dog_odds[i]
            if side is None or p_side > edge_cap:
                continue
            dec = american_to_decimal(odds)
            b_profit = dec - 1.0
            f_kelly = max(0.0, (p_side * b_profit - (1 - p_side)) / b_profit) if b_profit > 0 else 0.0
            wager = min(bankroll * kelly_fraction * f_kelly, bankroll * 0.05)
            if wager < 1.0:
                continue
            won = (y[i] == 1 and side == "FAV") or (y[i] == 0 and side == "DOG")
            w.n_bets += 1
            w.wagered += wager
            if won:
                payoff = wager * b_profit
                bankroll += payoff
                w.wins += 1
                w.bet_returns.append(b_profit)
                w.pnl += payoff
            else:
                bankroll -= wager
                w.bet_returns.append(-1.0)
                w.pnl += -wager
            peak = max(peak, bankroll)
            max_dd = max(max_dd, (peak - bankroll) / peak)
            gaps_rec.append(p_side - close_p)

        if gaps_rec:
            w.gap_rec = float(np.mean(gaps_rec))
        all_returns.extend(w.bet_returns)

    total_bets = sum(w.n_bets for w in windows)
    total_wagered = sum(w.wagered for w in windows)
    total_pnl = sum(w.pnl for w in windows)
    arr = np.asarray(all_returns, dtype=float)
    lo, hi = _bootstrap_ci(arr) if len(arr) >= 2 else (float("nan"), float("nan"))

    pairs_brier_blend = [(len(w.y_true), w.brier_blend) for w in windows]
    pairs_brier_aware = [(len(w.y_true), w.brier_aware) for w in windows]
    pairs_brier_blind = [(len(w.y_true), w.brier_blind) for w in windows]
    pairs_gap = [(w.n_bets, w.gap_rec) for w in windows if w.gap_rec is not None]

    def wavg(p):
        ws = sum(n for n, _ in p)
        return sum(n * v for n, v in p) / ws if ws else None

    return {
        "alpha": float(alpha),
        "n_windows": len(windows),
        "n_bets": int(total_bets),
        "wagered": float(total_wagered),
        "pnl": float(total_pnl),
        "roi_pct": float((total_pnl / total_wagered * 100) if total_wagered else 0.0),
        "roi_ci95_pct": [lo, hi],
        "max_drawdown_pct": float(max_dd * 100),
        "brier_blend": wavg(pairs_brier_blend),
        "brier_aware": wavg(pairs_brier_aware),
        "brier_blind": wavg(pairs_brier_blind),
        "gap_rec_mean": wavg(pairs_gap),
    }


def run_blend(
    bundle, *,
    start: str = "2022-01-01",
    end: str | None = None,
    edge_threshold: float = 0.10,
    kelly_fraction: float = 1 / 6,
    edge_cap: float = 0.80,
    seed: int = 42,
    force_alpha: float | None = None,
) -> dict[str, Any]:
    """Train two heads, pick (or force) α, re-run betting loop."""
    windows = _train_two_heads(bundle, start=start, end=end, seed=seed)
    alpha, alpha_brier, curve = _search_alpha(windows)
    if force_alpha is not None:
        alpha = float(force_alpha)
    summary = _run_betting_loop(
        windows, alpha,
        edge_threshold=edge_threshold,
        kelly_fraction=kelly_fraction,
        edge_cap=edge_cap,
    )
    summary["alpha_search_curve"] = curve
    summary["alpha_min_brier"] = alpha_brier
    summary["seed"] = seed
    summary["edge_threshold"] = edge_threshold
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", default="2022-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--edge", type=float, default=0.10)
    ap.add_argument("--cap", type=float, default=0.80)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force-alpha", type=float, default=None)
    ap.add_argument("--seeds", action="store_true",
                    help="Run a 5-seed robustness sweep instead of a single run.")
    ap.add_argument("--save", default=None)
    args = ap.parse_args()

    bundle = build_moneyline_feature_matrix()
    out: dict[str, Any]
    if args.seeds:
        runs = []
        for s in (17, 42, 101, 314, 2718):
            r = run_blend(
                bundle, start=args.start, end=args.end,
                edge_threshold=args.edge, edge_cap=args.cap, seed=s,
                force_alpha=args.force_alpha,
            )
            print(f"seed={s:5d}: α={r['alpha']:.2f}  Brier_blend={r['brier_blend']:.4f}  "
                  f"n={r['n_bets']:3d}  ROI={r['roi_pct']:+6.2f}%  PnL={r['pnl']:+7.0f}  "
                  f"gap_rec={r['gap_rec_mean']:+.4f}  CI=[{r['roi_ci95_pct'][0]:+.2f},{r['roi_ci95_pct'][1]:+.2f}]")
            runs.append(r)
        n_pos_roi = sum(1 for x in runs if x["roi_pct"] > 0)
        n_pos_ci = sum(1 for x in runs if x["roi_ci95_pct"][0] > 0)
        n_pos_clv = sum(1 for x in runs if x["gap_rec_mean"] and x["gap_rec_mean"] > 0)
        print(f"\nPositive ROI {n_pos_roi}/5 | Positive CLV {n_pos_clv}/5 | CI lo>0 {n_pos_ci}/5")
        out = {"runs": runs}
    else:
        out = run_blend(
            bundle, start=args.start, end=args.end,
            edge_threshold=args.edge, edge_cap=args.cap, seed=args.seed,
            force_alpha=args.force_alpha,
        )
        for k, v in out.items():
            if k == "alpha_search_curve":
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
