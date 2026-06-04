"""A/B: per-segment isotonic calibration vs single calibrator.

Production path uses one calibrator across the full 0-1 probability
range. Heavy favorites (raw p > 0.70), pickem (0.40 < p < 0.60), and
underdog regions have different miscalibration patterns. Fit three
separate isotonic calibrators on chronologically-out-of-fold preds,
route by raw prediction.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

import config
from models.calibration import (
    IsotonicCalibrator, compute_ece, cross_fit_oof_predictions,
    select_best_calibrator,
)
from moneyline.features.builder import build_moneyline_feature_matrix
from moneyline.walk_forward import quarterly_windows, _default_lightgbm_factory
from moneyline.segments import weight_class_group
from predict.kelly import american_to_decimal


SEGMENTS = [
    ("dog",       0.00, 0.40),
    ("pickem",    0.40, 0.60),
    ("mod_fav",   0.60, 0.75),
    ("heavy_fav", 0.75, 1.00),
]


def fit_segment_calibrators(raw_proba: np.ndarray, y: np.ndarray):
    """Fit one isotonic per segment. Falls back to identity if a
    segment has fewer than 30 samples."""
    cals = {}
    for name, lo, hi in SEGMENTS:
        mask = (raw_proba >= lo) & (raw_proba < hi)
        if mask.sum() < 30 or len(np.unique(y[mask])) < 2:
            cals[name] = None  # identity
        else:
            cals[name] = IsotonicCalibrator().fit(raw_proba[mask], y[mask])
    return cals


def apply_segment_calibrators(raw_proba: np.ndarray, cals: dict) -> np.ndarray:
    out = raw_proba.copy()
    for name, lo, hi in SEGMENTS:
        mask = (raw_proba >= lo) & (raw_proba < hi)
        cal = cals.get(name)
        if cal is not None and mask.any():
            out[mask] = cal.predict(raw_proba[mask])
    return out


def _bootstrap_ci(returns: np.ndarray, n: int = 5000) -> tuple[float, float]:
    if len(returns) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(returns), size=(n, len(returns)))
    means = returns[idx].mean(axis=1) * 100
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def run_backtest_calmode(bundle, *, calmode="single",
                        edge_threshold=0.10, edge_cap=0.80, min_priors=3,
                        excluded_groups=("heavy", "womens"), seed=42):
    df = bundle.df.copy()
    df["event_date"] = df["event_date"].astype(str)
    df = df.dropna(subset=["favorite_won"]).copy()
    df["favorite_won"] = df["favorite_won"].astype(int)
    feature_cols = bundle.cols["fundamentals"]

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

    bankroll = 10_000.0
    peak = bankroll; max_dd = 0.0
    n_bets = wins = 0; wagered = pnl = 0.0
    all_returns = []
    pairs_brier = []; pairs_ece = []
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

        # OOF cross-fit for both calmodes (consistent baseline)
        oof = cross_fit_oof_predictions(
            factory, X_tr, y_tr, train_df["event_date"],
            sample_weights=None, n_splits=5,
        )
        mask = ~np.isnan(oof)

        if calmode == "single":
            cal, _, _ = select_best_calibrator(oof[mask], y_tr[mask])
        elif calmode == "segment":
            cals = fit_segment_calibrators(oof[mask], y_tr[mask])
        else:
            raise ValueError(f"unknown calmode {calmode}")

        base = factory()
        base.fit(X_tr, y_tr)
        raw_va = base.predict_proba(X_va)[:, 1]

        if calmode == "single":
            p_va = cal.predict(raw_va) if cal is not None else raw_va
        else:
            p_va = apply_segment_calibrators(raw_va, cals)
        p_va = np.clip(p_va, 1e-6, 1 - 1e-6)

        pairs_brier.append((len(y_va), float(brier_score_loss(y_va, p_va))))
        pairs_ece.append((len(y_va), float(compute_ece(y_va, p_va))))
        gaps_rec = []; bets_in_window = 0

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

            dec = american_to_decimal(odds)
            b_profit = dec - 1.0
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
        "calmode": calmode,
        "seed": seed,
        "n_bets": int(n_bets),
        "wins": int(wins),
        "wagered": float(wagered),
        "pnl": float(pnl),
        "roi_pct": float((pnl / wagered * 100) if wagered else 0),
        "roi_ci95_pct": [lo, hi],
        "max_drawdown_pct": float(max_dd * 100),
        "brier": wavg(pairs_brier),
        "ece": wavg(pairs_ece),
        "gap_rec_mean": wavg(pairs_gap_rec),
    }


def main():
    bundle = build_moneyline_feature_matrix()
    print(f"\n--- Per-segment calibration A/B (seed sweep) ---")
    print(f"{'calmode':>10s}  {'seed':>5s}  {'n':>4s}  {'ROI%':>7s}  {'PnL':>9s}  "
          f"{'Brier':>6s}  {'ECE':>5s}  {'gap_rec':>7s}  {'CI lo':>7s}  {'CI hi':>7s}  {'maxDD':>5s}")
    print("-" * 105)
    results = []
    for calmode in ("single", "segment"):
        for seed in (17, 42, 101, 314, 2718):
            r = run_backtest_calmode(bundle, calmode=calmode, seed=seed)
            results.append(r)
            print(f"{calmode:>10s}  {seed:>5d}  {r['n_bets']:>4d}  "
                  f"{r['roi_pct']:+6.2f}%  ${r['pnl']:>+8.0f}  "
                  f"{r['brier']:.4f}  {r['ece']:.3f}  {r['gap_rec_mean']:+.4f}  "
                  f"{r['roi_ci95_pct'][0]:+6.2f}  {r['roi_ci95_pct'][1]:+6.2f}  "
                  f"{r['max_drawdown_pct']:5.1f}")
    with open("data/moneyline_ab_segcal.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print("\nsaved → data/moneyline_ab_segcal.json")
    import numpy as np
    for cm in ("single", "segment"):
        sub = [r for r in results if r["calmode"] == cm]
        print(f"\n{cm:>10s} mean ROI: {np.mean([r['roi_pct'] for r in sub]):+.2f}%, "
              f"PnL ${np.mean([r['pnl'] for r in sub]):+,.0f}, "
              f"ECE {np.mean([r['ece'] for r in sub]):.3f}, "
              f"pos {sum(1 for r in sub if r['roi_pct']>0)}/5, "
              f"CI lo>0 {sum(1 for r in sub if r['roi_ci95_pct'][0]>0)}/5")


if __name__ == "__main__":
    main()
