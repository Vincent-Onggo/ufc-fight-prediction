"""A/B: heterogeneous stacking (logistic + LightGBM + RF) vs single LGBM.

Three base learners with different inductive biases:
    * LightGBM: nonlinear interactions
    * Logistic regression with interaction terms: linear bias, smooth probs
    * Random Forest: high-variance bagging, different from boosting

Stacker: logistic regression on OOF predictions of the 3 base learners.
Calibrated with isotonic on the held-out part of the chronological split.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from lightgbm import LGBMClassifier

from models.calibration import (
    IsotonicCalibrator, compute_ece, cross_fit_oof_predictions,
    select_best_calibrator,
)
from moneyline.features.builder import build_moneyline_feature_matrix
from moneyline.walk_forward import quarterly_windows
from moneyline.segments import weight_class_group
from predict.kelly import american_to_decimal


def _make_lgbm(seed):
    return LGBMClassifier(
        n_estimators=400, max_depth=4, learning_rate=0.03,
        num_leaves=15, min_child_samples=30, subsample=0.8,
        colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=1.0,
        objective="binary", metric="binary_logloss",
        random_state=int(seed), verbose=-1,
    )


def _make_rf(seed):
    return RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=20,
        min_samples_split=10, max_features="sqrt",
        random_state=int(seed), n_jobs=-1,
    )


def _make_logreg(seed):
    return LogisticRegression(
        C=0.5, max_iter=1000, random_state=int(seed),
    )


def _bootstrap_ci(returns, n=5000):
    if len(returns) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(returns), size=(n, len(returns)))
    means = returns[idx].mean(axis=1) * 100
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _per_window_stacked(X_tr, y_tr, X_va, dates_tr, seed):
    """Fit three base learners + logistic stacker via chronological OOF."""
    factories = [
        ("lgbm", lambda s=seed: _make_lgbm(s)),
        ("rf", lambda s=seed: _make_rf(s)),
        ("lr", lambda s=seed: _make_logreg(s)),
    ]
    oof_cols = []
    final_models = []
    for name, fac in factories:
        oof = cross_fit_oof_predictions(
            fac, X_tr, y_tr, dates_tr, sample_weights=None, n_splits=5,
        )
        oof_cols.append(oof)
        m = fac()
        m.fit(X_tr, y_tr)
        final_models.append(m)
    oof_arr = np.column_stack(oof_cols)
    mask = ~np.isnan(oof_arr).any(axis=1)
    if mask.sum() < 50:
        return None
    stacker = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    stacker.fit(oof_arr[mask], y_tr[mask])
    # OOF stacked preds for calibration
    stacked_oof = stacker.predict_proba(oof_arr[mask])[:, 1]
    cal, _, _ = select_best_calibrator(stacked_oof, y_tr[mask])
    # Val stacked preds
    val_base = np.column_stack([m.predict_proba(X_va)[:, 1] for m in final_models])
    p_va = stacker.predict_proba(val_base)[:, 1]
    if cal is not None:
        p_va = cal.predict(p_va)
    return np.clip(p_va, 1e-6, 1 - 1e-6)


def _per_window_baseline(X_tr, y_tr, X_va, dates_tr, seed):
    """Production single-LGBM path with OOF calibration."""
    fac = lambda s=seed: _make_lgbm(s)
    oof = cross_fit_oof_predictions(
        fac, X_tr, y_tr, dates_tr, sample_weights=None, n_splits=5,
    )
    mask = ~np.isnan(oof)
    cal, _, _ = select_best_calibrator(oof[mask], y_tr[mask])
    m = fac(); m.fit(X_tr, y_tr)
    raw = m.predict_proba(X_va)[:, 1]
    p_va = cal.predict(raw) if cal is not None else raw
    return np.clip(p_va, 1e-6, 1 - 1e-6)


def run_backtest_stacked(bundle, *, mode="single", edge_threshold=0.10,
                        edge_cap=0.80, min_priors=3,
                        excluded_groups=("heavy", "womens"), seed=42):
    df = bundle.df.copy()
    df["event_date"] = df["event_date"].astype(str)
    df = df.dropna(subset=["favorite_won"]).copy()
    df["favorite_won"] = df["favorite_won"].astype(int)
    feature_cols = bundle.cols["fundamentals"]

    bankroll = 10_000.0; peak = bankroll; max_dd = 0.0
    n_bets = wins = 0; wagered = pnl = 0.0
    all_returns = []
    pairs_brier = []
    pairs_gap_rec = []

    for label, w_start, w_end in quarterly_windows("2022-01-01"):
        train_df = df[df["event_date"] < w_start]
        val_df = df[(df["event_date"] >= w_start) & (df["event_date"] < w_end)]
        if len(train_df) < 200 or len(val_df) < 5:
            continue
        X_tr = train_df[feature_cols].to_numpy(dtype=float)
        y_tr = train_df["favorite_won"].to_numpy(dtype=int)
        X_va = val_df[feature_cols].to_numpy(dtype=float)
        y_va = val_df["favorite_won"].to_numpy(dtype=int)
        p_close = val_df["p_fav_no_vig"].to_numpy(dtype=float)

        if mode == "single":
            p_va = _per_window_baseline(X_tr, y_tr, X_va, train_df["event_date"], seed)
        elif mode == "stacked":
            p_va = _per_window_stacked(X_tr, y_tr, X_va, train_df["event_date"], seed)
            if p_va is None:
                continue
        else:
            raise ValueError(mode)

        pairs_brier.append((len(y_va), float(brier_score_loss(y_va, p_va))))
        gaps_rec = []; bets_in_window = 0
        for i in range(len(y_va)):
            row = val_df.iloc[i]
            if weight_class_group(row.get("weight_class")) in excluded_groups:
                continue
            fc_fav = row.get("fights_count_fav"); fc_dog = row.get("fights_count_dog")
            if pd.isna(fc_fav) or pd.isna(fc_dog) or int(fc_fav) < min_priors or int(fc_dog) < min_priors:
                continue
            p_model_fav = float(p_va[i]); p_close_fav = float(p_close[i])
            edge_fav = p_model_fav - p_close_fav
            edge_dog = (1 - p_model_fav) - (1 - p_close_fav)
            side = None
            if edge_fav > edge_threshold and edge_fav >= edge_dog:
                side = "FAV"; p_side = p_model_fav; close_p = p_close_fav; odds = int(row["favorite_odds"])
            elif edge_dog > edge_threshold and edge_dog > edge_fav:
                side = "DOG"; p_side = 1 - p_model_fav; close_p = 1 - p_close_fav; odds = int(row["underdog_odds"])
            if side is None or p_side > edge_cap:
                continue
            dec = american_to_decimal(odds); b_profit = dec - 1.0
            f_kelly = max(0.0, (p_side * b_profit - (1 - p_side)) / b_profit) if b_profit > 0 else 0.0
            wager = min(bankroll * (1/6) * f_kelly, bankroll * 0.05)
            if wager < 1.0:
                continue
            won = (y_va[i] == 1 and side == "FAV") or (y_va[i] == 0 and side == "DOG")
            n_bets += 1; bets_in_window += 1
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
        if gaps_rec:
            pairs_gap_rec.append((bets_in_window, float(np.mean(gaps_rec))))

    arr = np.asarray(all_returns)
    lo, hi = _bootstrap_ci(arr)

    def wavg(p):
        ws = sum(n for n, _ in p)
        return sum(n * v for n, v in p) / ws if ws else None

    return {
        "mode": mode, "seed": seed,
        "n_bets": int(n_bets), "wins": int(wins),
        "wagered": float(wagered), "pnl": float(pnl),
        "roi_pct": float((pnl / wagered * 100) if wagered else 0),
        "roi_ci95_pct": [lo, hi],
        "max_drawdown_pct": float(max_dd * 100),
        "brier": wavg(pairs_brier),
        "gap_rec_mean": wavg(pairs_gap_rec),
    }


def main():
    bundle = build_moneyline_feature_matrix()
    print(f"\n--- Heterogeneous stacking A/B ---")
    print(f"{'mode':>10}  {'seed':>5}  {'n':>4}  {'ROI%':>7}  {'PnL':>9}  "
          f"{'Brier':>6}  {'gap_rec':>7}  {'CI lo':>7}  {'CI hi':>7}  {'maxDD':>5}")
    print("-" * 100)
    results = []
    for mode in ("single", "stacked"):
        for seed in (17, 42, 101, 314, 2718):
            r = run_backtest_stacked(bundle, mode=mode, seed=seed)
            results.append(r)
            print(f"{mode:>10}  {seed:>5d}  {r['n_bets']:>4d}  "
                  f"{r['roi_pct']:+6.2f}%  ${r['pnl']:>+8.0f}  "
                  f"{r['brier']:.4f}  {r['gap_rec_mean']:+.4f}  "
                  f"{r['roi_ci95_pct'][0]:+6.2f}  {r['roi_ci95_pct'][1]:+6.2f}  "
                  f"{r['max_drawdown_pct']:5.1f}")
    with open("data/moneyline_ab_stacked.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print("\nsaved → data/moneyline_ab_stacked.json")
    for mode in ("single", "stacked"):
        sub = [r for r in results if r["mode"] == mode]
        print(f"\n{mode:>10s} mean ROI: {np.mean([r['roi_pct'] for r in sub]):+.2f}%, "
              f"PnL ${np.mean([r['pnl'] for r in sub]):+,.0f}, "
              f"pos {sum(1 for r in sub if r['roi_pct']>0)}/5, "
              f"CI lo>0 {sum(1 for r in sub if r['roi_ci95_pct'][0]>0)}/5")


if __name__ == "__main__":
    main()
