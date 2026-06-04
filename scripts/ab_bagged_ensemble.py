"""A/B: single-LGBM (current production) vs bagged-30 ensemble.

Compares both on:
    * WF Brier
    * 5-seed-equivalent backtest ROI / gap_rec / CI / max DD
    * Selective prediction: skip bets where ensemble std > τ

Selective prediction: tries τ ∈ {disabled, 0.05, 0.07, 0.10}. Skipping
bets where the bag's 30 members disagree by more than τ on P(side)
should remove the highest-variance picks.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

import config
from models.calibration import compute_ece, select_best_calibrator
from moneyline.features.builder import build_moneyline_feature_matrix
from moneyline.walk_forward import quarterly_windows
from moneyline.ensemble import BaggedLightGBM
from moneyline.segments import weight_class_group
from predict.kelly import american_to_decimal


def _bag_calibrated(X_tr, y_tr, X_va, n_models=30, seed_base=1000):
    """Fit bagged LGBM + calibrator. Returns (mean_proba, std_proba on +class)."""
    bag = BaggedLightGBM(n_models=n_models, seed_base=seed_base)
    bag.fit(X_tr, y_tr)
    # Calibrator on OOF... but bagging makes OOF expensive. Cheap shortcut:
    # split tr 80/20 chronologically (caller must provide pre-sorted).
    n = len(X_tr)
    cut = int(0.8 * n)
    cal_X = X_tr[cut:]
    cal_y = y_tr[cut:]
    refit_bag = BaggedLightGBM(n_models=n_models, seed_base=seed_base)
    refit_bag.fit(X_tr[:cut], y_tr[:cut])
    cal_proba = refit_bag.predict_proba(cal_X)[:, 1]
    cal, _, _ = select_best_calibrator(cal_proba, cal_y)
    p_va_mean, p_va_std = bag.predict_proba_with_variance(X_va)
    p_va_pos = p_va_mean[:, 1]
    if cal is not None:
        p_va_pos = cal.predict(p_va_pos)
    return np.clip(p_va_pos, 1e-6, 1 - 1e-6), p_va_std


def _bootstrap_ci(returns: np.ndarray, n: int = 5000) -> tuple[float, float]:
    if len(returns) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(returns), size=(n, len(returns)))
    means = returns[idx].mean(axis=1) * 100
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def run_backtest_bagged(
    bundle, *, n_models=30, seed_base=1000,
    edge_threshold=0.10, edge_cap=0.80,
    min_priors=3,
    excluded_groups=("heavy", "womens"),
    selective_std_threshold: float | None = None,
):
    df = bundle.df.copy()
    df["event_date"] = df["event_date"].astype(str)
    df = df.dropna(subset=["favorite_won"]).copy()
    df["favorite_won"] = df["favorite_won"].astype(int)
    feature_cols = bundle.cols["fundamentals"]

    bankroll = 10_000.0
    peak = bankroll
    max_dd = 0.0
    n_bets = wins = 0
    wagered = pnl = 0.0
    all_returns = []
    pairs_brier = []
    pairs_gap_rec = []
    n_skipped_by_std = 0

    for label, w_start, w_end in quarterly_windows("2022-01-01"):
        train_df = df[df["event_date"] < w_start].sort_values("event_date")
        val_df = df[(df["event_date"] >= w_start) & (df["event_date"] < w_end)]
        if len(train_df) < 200 or len(val_df) < 5:
            continue

        X_tr = train_df[feature_cols].to_numpy(dtype=float)
        y_tr = train_df["favorite_won"].to_numpy(dtype=int)
        X_va = val_df[feature_cols].to_numpy(dtype=float)
        y_va = val_df["favorite_won"].to_numpy(dtype=int)
        p_close = val_df["p_fav_no_vig"].to_numpy(dtype=float)

        p_va, p_va_std = _bag_calibrated(X_tr, y_tr, X_va,
                                         n_models=n_models, seed_base=seed_base)

        pairs_brier.append((len(y_va), float(brier_score_loss(y_va, p_va))))
        gaps_rec_window = []
        bets_in_window = 0

        for i in range(len(y_va)):
            row = val_df.iloc[i]
            if weight_class_group(row.get("weight_class")) in excluded_groups:
                continue
            if min_priors > 0:
                fc_fav = row.get("fights_count_fav")
                fc_dog = row.get("fights_count_dog")
                if (
                    pd.isna(fc_fav) or pd.isna(fc_dog)
                    or int(fc_fav) < min_priors or int(fc_dog) < min_priors
                ):
                    continue

            p_model_fav = float(p_va[i])
            p_close_fav = float(p_close[i])
            edge_fav = p_model_fav - p_close_fav
            edge_dog = (1 - p_model_fav) - (1 - p_close_fav)
            side = None
            if edge_fav > edge_threshold and edge_fav >= edge_dog:
                side = "FAV"; p_side = p_model_fav
                close_p = p_close_fav; odds = int(row["favorite_odds"])
            elif edge_dog > edge_threshold and edge_dog > edge_fav:
                side = "DOG"; p_side = 1 - p_model_fav
                close_p = 1 - p_close_fav; odds = int(row["underdog_odds"])
            if side is None or p_side > edge_cap:
                continue

            # Selective prediction by ensemble std on positive-class.
            if selective_std_threshold is not None and selective_std_threshold > 0:
                if float(p_va_std[i]) > selective_std_threshold:
                    n_skipped_by_std += 1
                    continue

            dec = american_to_decimal(odds)
            b_profit = dec - 1.0
            f_kelly = max(0.0, (p_side * b_profit - (1 - p_side)) / b_profit) if b_profit > 0 else 0.0
            wager = min(bankroll * (1/6) * f_kelly, bankroll * 0.05)
            if wager < 1.0:
                continue
            won = (y_va[i] == 1 and side == "FAV") or (y_va[i] == 0 and side == "DOG")
            n_bets += 1
            bets_in_window += 1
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
            gaps_rec_window.append(p_side - close_p)

        if gaps_rec_window:
            pairs_gap_rec.append((bets_in_window, float(np.mean(gaps_rec_window))))

    arr = np.asarray(all_returns)
    lo, hi = _bootstrap_ci(arr)

    def wavg(p):
        ws = sum(n for n, _ in p)
        return sum(n * v for n, v in p) / ws if ws else None

    return {
        "n_models": n_models,
        "selective_std_threshold": selective_std_threshold,
        "n_bets": int(n_bets),
        "wins": int(wins),
        "wagered": float(wagered),
        "pnl": float(pnl),
        "roi_pct": float((pnl / wagered * 100) if wagered else 0),
        "roi_ci95_pct": [lo, hi],
        "max_drawdown_pct": float(max_dd * 100),
        "brier": wavg(pairs_brier),
        "gap_rec_mean": wavg(pairs_gap_rec),
        "n_skipped_by_std": int(n_skipped_by_std),
    }


def main():
    bundle = build_moneyline_feature_matrix()

    print("\n--- Bagged 30 vs single-LGBM (seed=42-equivalent) ---")
    print(f"{'config':35s}  {'n':>4}  {'ROI%':>7}  {'PnL':>9}  {'Brier':>6}  "
          f"{'gap_rec':>7}  {'CI lo':>7}  {'CI hi':>7}  {'maxDD':>5}  {'skipped':>7}")
    print("-" * 110)

    results = []
    # Bagged-30 with various selective thresholds
    for thr_label, thr in (
        ("bag30 no-select", None),
        ("bag30 std>0.05 skip", 0.05),
        ("bag30 std>0.07 skip", 0.07),
        ("bag30 std>0.10 skip", 0.10),
    ):
        r = run_backtest_bagged(bundle, n_models=30, selective_std_threshold=thr)
        r["label"] = thr_label
        results.append(r)
        print(f"{thr_label:35s}  {r['n_bets']:>4d}  {r['roi_pct']:+6.2f}%  ${r['pnl']:>+8.0f}  "
              f"{r['brier']:.4f}  {r['gap_rec_mean']:+.4f}  "
              f"{r['roi_ci95_pct'][0]:+6.2f}  {r['roi_ci95_pct'][1]:+6.2f}  "
              f"{r['max_drawdown_pct']:5.1f}  {r['n_skipped_by_std']:>7d}")

    with open("data/moneyline_ab_bagged.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print("\nsaved → data/moneyline_ab_bagged.json")


if __name__ == "__main__":
    main()
