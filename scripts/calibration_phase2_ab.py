"""Phase 2 of data/calibration_plan.md — fix the bet-set miscalibration.

Phase 0 found the model is well-calibrated globally (ECE 0.029) but badly
miscalibrated on the side it actually bets (ECE 0.133), because the bet set
selects the disagreement-with-market tail where overconfidence lives. Generic
calibrator swaps tune the bulk, not the tail, so they don't help (Phase 0
bake-off). Two levers target the tail directly:

  2b — monotone constraint: force P(fav win) to be monotincreasing in the
       market prob `p_fav_no_vig`. A true prior that curbs tail overconfidence
       and improves generalization.
  2c — market-prior shrink: p' = (1-lam)*p_cal + lam*p_fav_no_vig. Pulls the
       model toward the (well-calibrated) market exactly in the region where
       it disagrees, which is where the bet-set error concentrates.

This A/Bs the 2x4 grid (monotone in {off,on} x lam in {0, .15, .3, .5}) on a
single WF replay each, scoring:
  * bet-set region-ECE (the Phase 0 defect) + bootstrap CI   <- primary
  * global ECE                                                <- guard (keep low)
  * WF ROI, gap_rec (CLV proxy), max drawdown, n_bets         <- non-regression

Ship gate (per plan): bet-set ECE drops with CI separation AND ROI/CLV hold.

Usage:
    python -m scripts.calibration_phase2_ab --save data/calibration_phase2_ab.json
    python -m scripts.calibration_phase2_ab --lams 0 0.15 0.3 0.5 --seed 42
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

import numpy as np

import config
from models.calibration import (
    BetaCalibrator, EnsembleCalibrator, IsotonicCalibrator, PlattCalibrator,
    compute_ece, cross_fit_oof_predictions, select_best_calibrator,
)
from moneyline.features.builder import build_moneyline_feature_matrix
from moneyline.segments import weight_class_group
from moneyline.walk_forward import _maybe_recency_weights, quarterly_windows
from predict.kelly import american_to_decimal
from scripts.calibration_diagnostics import (
    REGION_LO, REGION_HI, _bet_set_mask, _ece_ci, _ece_variants,
)


def _factory(monotone_idx: int | None, n_features: int, seed: int):
    """LightGBM factory matching walk_forward's, optionally with a monotone
    constraint (+1) on the feature at `monotone_idx`."""
    from lightgbm import LGBMClassifier

    constraints = None
    if monotone_idx is not None:
        constraints = [0] * n_features
        constraints[monotone_idx] = 1

    def make():
        return LGBMClassifier(
            n_estimators=400, max_depth=4, learning_rate=0.03,
            num_leaves=15, min_child_samples=30, subsample=0.8,
            colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=1.0,
            objective="binary", metric="binary_logloss",
            random_state=int(seed), verbose=-1,
            monotone_constraints=constraints,
        )
    return make


_CAL_CLASSES = {
    "ensemble": EnsembleCalibrator, "beta": BetaCalibrator,
    "isotonic": IsotonicCalibrator, "platt": PlattCalibrator,
}


def _fit_cal(name: str, oof_m, y_oof):
    if name == "current":
        cal, _, _ = select_best_calibrator(oof_m, y_oof)
        return cal
    return _CAL_CLASSES[name]().fit(oof_m, y_oof)


def run_variant(
    bundle, *, preset: str, monotone: bool, lam: float, calibrator: str,
    seed: int, start: str, end: str | None,
) -> dict[str, Any]:
    """One WF replay: pooled calibration arrays + a betting sim."""
    df = bundle.df.copy()
    df["event_date"] = df["event_date"].astype(str)
    df = df.dropna(subset=["favorite_won"]).copy()
    df["favorite_won"] = df["favorite_won"].astype(int)
    feature_cols = bundle.cols[preset]
    mkt_idx = feature_cols.index("p_fav_no_vig")
    monotone_idx = mkt_idx if monotone else None

    factory = _factory(monotone_idx, len(feature_cols), seed)

    # Config-driven betting params (gate is now 0.08).
    edge_thr = getattr(config, "MONEYLINE_EDGE_THRESHOLD", 0.08)
    cap = getattr(config, "EDGE_CAP_MAX_MODEL_P", 0.80)
    kelly_frac = getattr(config, "MONEYLINE_KELLY_FRACTION", 1 / 6)
    min_priors = getattr(config, "MONEYLINE_MIN_PRIORS", 3)
    excluded = tuple(getattr(config, "MONEYLINE_EXCLUDED_WEIGHT_GROUPS", ()))
    pickem = getattr(config, "MONEYLINE_PICKEM_BAND", 0.03)
    disable_dog = bool(getattr(config, "MONEYLINE_DISABLE_DOG_BETS", False))

    pooled = {k: [] for k in (
        "p_fav", "y", "p_market", "wc_group", "fc_fav", "fc_dog")}

    bankroll = 10_000.0
    peak = bankroll
    max_dd = 0.0
    n_bets = wins = 0
    wagered = pnl = 0.0
    gaps_rec: list[float] = []
    bet_returns: list[float] = []

    for label, w_start, w_end in quarterly_windows(start, end):
        train_df = df[df["event_date"] < w_start]
        val_df = df[(df["event_date"] >= w_start) & (df["event_date"] < w_end)]
        if len(train_df) < 200 or len(val_df) < 5:
            continue

        X_tr = train_df[feature_cols].to_numpy(dtype=float)
        y_tr = train_df["favorite_won"].to_numpy(dtype=int)
        X_va = val_df[feature_cols].to_numpy(dtype=float)
        y_va = val_df["favorite_won"].to_numpy(dtype=int)
        p_mkt = val_df["p_fav_no_vig"].to_numpy(dtype=float)

        sw = _maybe_recency_weights(train_df["event_date"])
        oof = cross_fit_oof_predictions(
            factory, X_tr, y_tr, train_df["event_date"],
            sample_weights=sw, n_splits=5,
        )
        mask = ~np.isnan(oof)
        if mask.sum() < 50 or len(np.unique(y_tr[mask])) < 2:
            continue
        cal = _fit_cal(calibrator, oof[mask], y_tr[mask])

        base = factory()
        if sw is not None:
            base.fit(X_tr, y_tr, sample_weight=sw)
        else:
            base.fit(X_tr, y_tr)
        raw_va = np.clip(base.predict_proba(X_va)[:, 1], 1e-6, 1 - 1e-6)
        p_cal = cal.predict(raw_va) if cal is not None else raw_va
        # 2c market-prior shrink (lam=0 -> no-op).
        p_fav = np.clip((1 - lam) * p_cal + lam * p_mkt, 1e-6, 1 - 1e-6)

        pooled["p_fav"].extend(p_fav.tolist())
        pooled["y"].extend(y_va.tolist())
        pooled["p_market"].extend(p_mkt.tolist())
        pooled["wc_group"].extend([
            weight_class_group(w) for w in val_df.get(
                "weight_class", [None] * len(val_df))
        ])
        pooled["fc_fav"].extend(
            val_df.get("fights_count_fav", [np.nan] * len(val_df)).tolist()
            if hasattr(val_df.get("fights_count_fav", None), "tolist")
            else [np.nan] * len(val_df))
        pooled["fc_dog"].extend(
            val_df.get("fights_count_dog", [np.nan] * len(val_df)).tolist()
            if hasattr(val_df.get("fights_count_dog", None), "tolist")
            else [np.nan] * len(val_df))

        # Betting sim, chronological (sequential compounding) within window.
        for i in range(len(val_df)):
            pf, pm = float(p_fav[i]), float(p_mkt[i])
            edge_fav, edge_dog = pf - pm, (1 - pf) - (1 - pm)
            if pickem > 0 and abs(pm - 0.5) < pickem:
                continue
            if edge_fav > edge_thr and edge_fav >= edge_dog:
                side, ps, close_ps = "FAV", pf, pm
                odds = int(val_df.iloc[i]["favorite_odds"])
                won = int(y_va[i] == 1)
            elif (not disable_dog) and edge_dog > edge_thr and edge_dog > edge_fav:
                side, ps, close_ps = "DOG", 1 - pf, 1 - pm
                odds = int(val_df.iloc[i]["underdog_odds"])
                won = int(y_va[i] == 0)
            else:
                continue
            if excluded and weight_class_group(val_df.iloc[i].get("weight_class")) in excluded:
                continue
            if min_priors > 0:
                fcf = val_df.iloc[i].get("fights_count_fav")
                fcd = val_df.iloc[i].get("fights_count_dog")
                if (fcf is None or fcd is None or np.isnan(fcf) or np.isnan(fcd)
                        or fcf < min_priors or fcd < min_priors):
                    continue
            if ps > cap:
                continue
            dec = american_to_decimal(odds)
            b = dec - 1.0
            if b <= 0:
                continue
            f_k = max(0.0, (ps * b - (1 - ps)) / b)
            stake = min(bankroll * kelly_frac * f_k, bankroll * 0.05)
            if stake < 1.0:
                continue
            n_bets += 1
            wagered += stake
            if won:
                bankroll += stake * b
                pnl += stake * b
                wins += 1
                bet_returns.append(b)
            else:
                bankroll -= stake
                pnl -= stake
                bet_returns.append(-1.0)
            peak = max(peak, bankroll)
            max_dd = max(max_dd, (peak - bankroll) / peak if peak > 0 else 0.0)
            gaps_rec.append(ps - close_ps)

    # ---- Calibration metrics on pooled arrays ----
    y = np.array(pooled["y"], dtype=float)
    p_fav = np.array(pooled["p_fav"], dtype=float)
    d = {
        "p_market": np.array(pooled["p_market"], dtype=float),
        "y": y,
        "wc_group": np.array(pooled["wc_group"], dtype=object),
        "fc_fav": np.array(pooled["fc_fav"], dtype=float),
        "fc_dog": np.array(pooled["fc_dog"], dtype=float),
    }
    global_ece = float(compute_ece(y, p_fav, n_bins=10, strategy="quantile"))
    bet, p_side, side_won = _bet_set_mask(d, p_fav)
    betset = {"n": int(bet.sum())}
    if bet.sum() > 20:
        betset["ece_q10"] = float(
            compute_ece(side_won[bet], p_side[bet], n_bins=10, strategy="quantile"))
        betset["ece_ci95"] = _ece_ci(side_won[bet], p_side[bet])
        betset["mean_pred"] = float(p_side[bet].mean())
        betset["hit_rate"] = float(side_won[bet].mean())

    roi = (pnl / wagered * 100) if wagered else 0.0
    return {
        "monotone": monotone, "lam": lam, "calibrator": calibrator, "seed": seed,
        "global_ece": global_ece,
        "betset_ece": betset.get("ece_q10"),
        "betset_ece_ci95": betset.get("ece_ci95"),
        "betset_n": betset["n"],
        "betset_mean_pred": betset.get("mean_pred"),
        "betset_hit_rate": betset.get("hit_rate"),
        "n_bets": n_bets, "wins": wins,
        "roi_pct": float(roi),
        "pnl": float(pnl),
        "gap_rec": float(np.mean(gaps_rec)) if gaps_rec else None,
        "max_dd_pct": float(max_dd * 100),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="fundamentals")
    ap.add_argument("--start", default="2022-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lams", nargs="+", type=float, default=[0.0, 0.15, 0.3, 0.5])
    ap.add_argument("--calibrator", default="current",
                    choices=["current", "isotonic", "platt", "beta", "ensemble"])
    ap.add_argument("--save", default="data/calibration_phase2_ab.json")
    args = ap.parse_args()

    print("Building feature matrix...")
    bundle = build_moneyline_feature_matrix()

    cells = []
    for monotone in (False, True):
        for lam in args.lams:
            r = run_variant(
                bundle, preset=args.preset, monotone=monotone, lam=lam,
                calibrator=args.calibrator, seed=args.seed,
                start=args.start, end=args.end,
            )
            cells.append(r)
            tag = f"mono={'Y' if monotone else 'N'} lam={lam:.2f}"
            ci = r["betset_ece_ci95"]
            cistr = f"[{ci[0]:.3f},{ci[1]:.3f}]" if ci else "—"
            print(f"  {tag:>16} | global {r['global_ece']:.4f} | "
                  f"betset {str(r['betset_ece'])[:6]:>6} {cistr:>16} n={r['betset_n']:>3} | "
                  f"ROI {r['roi_pct']:>6.2f}% gap {r['gap_rec']:.3f} "
                  f"DD {r['max_dd_pct']:.1f}% nbet {r['n_bets']}")

    baseline = next(c for c in cells if not c["monotone"] and c["lam"] == 0.0)
    print("\n" + "=" * 78)
    print(f"BASELINE (mono=N lam=0): betset ECE {baseline['betset_ece']:.4f} "
          f"{baseline['betset_ece_ci95']}  ROI {baseline['roi_pct']:.2f}%  "
          f"gap {baseline['gap_rec']:.3f}")
    # Best by bet-set ECE among cells that don't regress ROI by >1pp or CLV.
    def ok(c):
        return (c["roi_pct"] >= baseline["roi_pct"] - 1.0
                and (c["gap_rec"] or 0) >= (baseline["gap_rec"] or 0) - 0.005
                and c["betset_n"] >= 20)
    eligible = [c for c in cells if c["betset_ece"] is not None and ok(c)]
    if eligible:
        best = min(eligible, key=lambda c: c["betset_ece"])
        print(f"BEST non-regressing: mono={best['monotone']} lam={best['lam']:.2f} "
              f"-> betset ECE {best['betset_ece']:.4f} {best['betset_ece_ci95']} "
              f"(Δ {best['betset_ece'] - baseline['betset_ece']:+.4f})  "
              f"ROI {best['roi_pct']:.2f}%  gap {best['gap_rec']:.3f}  "
              f"nbet {best['n_bets']}")
        if best["betset_ece_ci95"] and baseline["betset_ece_ci95"]:
            sep = best["betset_ece_ci95"][1] < baseline["betset_ece_ci95"][0]
            verdict = (
                "YES"
                if sep
                else "NO (overlapping — single-seed, treat as directional; "
                     "confirm on 5 seeds)"
            )
            print(f"CI separation from baseline: {verdict}")
    else:
        print("No variant improves bet-set ECE without regressing ROI/CLV.")
    print("=" * 78)

    os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
    with open(args.save, "w") as f:
        json.dump({"baseline": baseline, "cells": cells,
                   "calibrator": args.calibrator, "seed": args.seed}, f, indent=2)
    print(f"\nsaved -> {args.save}")


if __name__ == "__main__":
    main()
