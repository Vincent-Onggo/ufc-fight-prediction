"""Optuna hyperparameter sweep on the moneyline LightGBM.

Search heavier-regularization region:
    n_estimators:     200-600
    max_depth:        3-6
    learning_rate:    0.01-0.05
    num_leaves:       6-20
    min_child_samples: 30-150
    subsample:        0.6-0.95
    colsample_bytree: 0.5-0.95
    reg_alpha:        0.0-2.0
    reg_lambda:       0.5-10.0

Objective: minimize size-weighted WF Brier across the 16 quarterly
windows, with WC exclusion + ≥3 priors guard active. Optuna picks
40 trials (single-seed=42 each — fast enough; full 5-seed re-test
of best params at the end).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import optuna
from sklearn.metrics import brier_score_loss
from lightgbm import LGBMClassifier

from models.calibration import (
    cross_fit_oof_predictions, select_best_calibrator,
)
from moneyline.features.builder import build_moneyline_feature_matrix
from moneyline.walk_forward import quarterly_windows
from moneyline.segments import weight_class_group
from predict.kelly import american_to_decimal


_BUNDLE = None  # cached for trial speed
_FEATURE_COLS = None


def _eval_params(params: dict, seed: int = 42) -> dict:
    df = _BUNDLE.df.copy()
    df["event_date"] = df["event_date"].astype(str)
    df = df.dropna(subset=["favorite_won"]).copy()
    df["favorite_won"] = df["favorite_won"].astype(int)

    def factory():
        return LGBMClassifier(
            **params,
            objective="binary", metric="binary_logloss",
            random_state=int(seed), verbose=-1,
        )

    pairs_brier = []
    bankroll = 10_000.0; peak = bankroll; max_dd = 0.0
    n_bets = wins = 0; wagered = pnl = 0.0
    all_returns = []
    pairs_gap_rec = []

    for label, w_start, w_end in quarterly_windows("2022-01-01"):
        train_df = df[df["event_date"] < w_start]
        val_df = df[(df["event_date"] >= w_start) & (df["event_date"] < w_end)]
        if len(train_df) < 200 or len(val_df) < 5:
            continue
        X_tr = train_df[_FEATURE_COLS].to_numpy(dtype=float)
        y_tr = train_df["favorite_won"].to_numpy(dtype=int)
        X_va = val_df[_FEATURE_COLS].to_numpy(dtype=float)
        y_va = val_df["favorite_won"].to_numpy(dtype=int)
        p_close = val_df["p_fav_no_vig"].to_numpy(dtype=float)

        oof = cross_fit_oof_predictions(
            factory, X_tr, y_tr, train_df["event_date"],
            sample_weights=None, n_splits=5,
        )
        mask = ~np.isnan(oof)
        if mask.sum() >= 50 and len(np.unique(y_tr[mask])) > 1:
            cal, _, _ = select_best_calibrator(oof[mask], y_tr[mask])
        else:
            cal = None
        m = factory()
        m.fit(X_tr, y_tr)
        raw_va = m.predict_proba(X_va)[:, 1]
        p_va = cal.predict(raw_va) if cal is not None else raw_va
        p_va = np.clip(p_va, 1e-6, 1 - 1e-6)
        pairs_brier.append((len(y_va), float(brier_score_loss(y_va, p_va))))

        gaps_rec = []; bets_in_window = 0
        for i in range(len(y_va)):
            row = val_df.iloc[i]
            if weight_class_group(row.get("weight_class")) in ("heavy", "womens"):
                continue
            fc_fav = row.get("fights_count_fav"); fc_dog = row.get("fights_count_dog")
            if pd.isna(fc_fav) or pd.isna(fc_dog) or int(fc_fav) < 3 or int(fc_dog) < 3:
                continue
            p_model_fav = float(p_va[i]); p_close_fav = float(p_close[i])
            edge_fav = p_model_fav - p_close_fav
            edge_dog = (1 - p_model_fav) - (1 - p_close_fav)
            side = None
            if edge_fav > 0.10 and edge_fav >= edge_dog:
                side = "FAV"; p_side = p_model_fav; close_p = p_close_fav; odds = int(row["favorite_odds"])
            elif edge_dog > 0.10 and edge_dog > edge_fav:
                side = "DOG"; p_side = 1 - p_model_fav; close_p = 1 - p_close_fav; odds = int(row["underdog_odds"])
            if side is None or p_side > 0.80:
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

    def wavg(p):
        ws = sum(n for n, _ in p)
        return sum(n * v for n, v in p) / ws if ws else None

    return {
        "brier": wavg(pairs_brier),
        "n_bets": int(n_bets),
        "roi_pct": float((pnl / wagered * 100) if wagered else 0),
        "pnl": float(pnl),
        "max_dd": float(max_dd * 100),
        "gap_rec": wavg(pairs_gap_rec),
    }


def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 600),
        "max_depth": trial.suggest_int("max_depth", 3, 6),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.05, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 6, 20),
        "min_child_samples": trial.suggest_int("min_child_samples", 30, 150),
        "subsample": trial.suggest_float("subsample", 0.6, 0.95),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.95),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 2.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 10.0, log=True),
    }
    res = _eval_params(params, seed=42)
    # Single-seed Brier as primary objective; could multi-objective on
    # (Brier, -ROI) but Brier is the cleaner gradient signal.
    return res["brier"]


def main():
    global _BUNDLE, _FEATURE_COLS
    _BUNDLE = build_moneyline_feature_matrix()
    _FEATURE_COLS = _BUNDLE.cols["fundamentals"]

    print("Baseline params (current production):")
    base_params = {
        "n_estimators": 400, "max_depth": 4, "learning_rate": 0.03,
        "num_leaves": 15, "min_child_samples": 30, "subsample": 0.8,
        "colsample_bytree": 0.7, "reg_alpha": 0.1, "reg_lambda": 1.0,
    }
    base_res = _eval_params(base_params)
    print(f"  Brier {base_res['brier']:.5f}  n_bets {base_res['n_bets']}  "
          f"ROI {base_res['roi_pct']:+.2f}%  PnL ${base_res['pnl']:+,.0f}")

    print("\nOptuna sweep (40 trials)...")
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    study.optimize(objective, n_trials=40, show_progress_bar=False)

    best = study.best_params
    best_brier = study.best_value
    print(f"\nBest Brier: {best_brier:.5f}")
    print("Best params:")
    for k, v in best.items():
        print(f"  {k}: {v}")

    # Re-eval best across 5 seeds
    print("\n5-seed verification of best params:")
    print(f"{'seed':>5}  {'n':>4}  {'Brier':>6}  {'ROI%':>7}  {'PnL':>9}  "
          f"{'gap_rec':>7}  {'maxDD':>5}")
    runs = []
    for seed in (17, 42, 101, 314, 2718):
        r = _eval_params(best, seed=seed)
        r["seed"] = seed
        runs.append(r)
        print(f"{seed:>5d}  {r['n_bets']:>4d}  {r['brier']:.4f}  "
              f"{r['roi_pct']:+6.2f}%  ${r['pnl']:>+8.0f}  "
              f"{r['gap_rec']:+.4f}  {r['max_dd']:5.1f}")
    pos = sum(1 for r in runs if r["roi_pct"] > 0)
    print(f"\npositive ROI {pos}/5  mean ROI {np.mean([r['roi_pct'] for r in runs]):+.2f}%  "
          f"mean PnL ${np.mean([r['pnl'] for r in runs]):+,.0f}")

    out = {
        "baseline": {**base_params, **base_res},
        "best_params": best,
        "best_brier": best_brier,
        "seed_runs": runs,
    }
    with open("data/moneyline_hyperopt.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print("\nsaved → data/moneyline_hyperopt.json")


if __name__ == "__main__":
    main()
