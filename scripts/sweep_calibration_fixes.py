"""Step 2 — Calibration fix sweep.

Runs walk-forward with 4 configurations to isolate what reduces the
size-weighted ECE below the 0.08 gate. The Part 3 report identified
ECE 0.12-0.14 as the load-bearing failure blocking profitable Kelly
sizing; this script tests the prioritised hypotheses.

Configs:
    A. baseline                 — 5-fold OOF, auto-select calibrator
                                  (current production)
    B. n_splits=10              — thinner chronological folds, more
                                  OOF calibration data
    C. 10-fold + ensemble       — replace auto-select with mean of
                                  Platt+Iso+Beta predictions
    D. C + regularized XGB      — shallower trees, higher reg_lambda,
                                  higher min_child_weight

Output: data/calibration_fixes_sweep.json (summaries + per-window).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from dataclasses import asdict

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score

warnings.filterwarnings("ignore")
sys.path.insert(0, ".")

import config
from features.engineer import (
    build_feature_matrix,
    get_feature_columns,
    impute_with_weight_class_averages,
)
from models.train_over_under import _create_model, compute_sample_weights
from models.calibration import (
    BetaCalibrator,
    IsotonicCalibrator,
    PlattCalibrator,
    compute_ece,
    cross_fit_oof_predictions,
    select_best_calibrator,
)
from predict.kelly import american_to_decimal, no_vig_probabilities
from scripts.walk_forward_backtest import (
    LINE_TYPE_MAP,
    WindowResult,
    _bootstrap_roi_ci,
    _fetch_odds_map,
    quarterly_windows,
)


def _xgb_params(profile: str) -> dict:
    if profile == "baseline":
        return {
            "n_estimators": 731, "max_depth": 4, "learning_rate": 0.0195,
            "min_child_weight": 5, "subsample": 0.553, "colsample_bytree": 0.491,
            "reg_alpha": 0.058, "reg_lambda": 0.102, "gamma": 7.481,
            "objective": "binary:logistic", "eval_metric": "logloss",
            "random_state": 42, "verbosity": 0,
        }
    if profile == "regularized":
        return {
            "n_estimators": 500, "max_depth": 3, "learning_rate": 0.025,
            "min_child_weight": 10, "subsample": 0.70, "colsample_bytree": 0.60,
            "reg_alpha": 0.10, "reg_lambda": 1.0, "gamma": 5.0,
            "objective": "binary:logistic", "eval_metric": "logloss",
            "random_state": 42, "verbosity": 0,
        }
    raise ValueError(profile)


class _EnsembleCalibrator:
    """Mean of Platt + Isotonic + Beta predictions.

    Each component fits on the full OOF set; prediction is the arithmetic
    mean of the three calibrated probabilities. Hypothesis: individual
    calibrators have complementary blind spots, so their mean has lower
    worst-case ECE than any single calibrator's best-per-fold pick.
    """
    def __init__(self):
        self.components = [PlattCalibrator(), IsotonicCalibrator(), BetaCalibrator()]

    def fit(self, raw_proba, y_true):
        for c in self.components:
            c.fit(raw_proba, y_true)
        return self

    def predict(self, raw_proba):
        return np.column_stack([c.predict(raw_proba) for c in self.components]).mean(axis=1)


def _fit_calibrator(raw_oof, y_oof, mode):
    if len(np.unique(y_oof)) < 2 or len(y_oof) < 50:
        return None
    if mode == "auto":
        cal, _, _ = select_best_calibrator(raw_oof, y_oof)
        return cal
    if mode == "ensemble_mean":
        return _EnsembleCalibrator().fit(raw_oof, y_oof)
    raise ValueError(mode)


def _fit_branch(model_type, params, X_tr, y_tr, w_tr, train_dates, X_win,
                n_splits, calibrator_mode):
    def _factory():
        return _create_model(model_type, params)

    oof = cross_fit_oof_predictions(
        _factory, X_tr, y_tr, train_dates,
        sample_weights=w_tr, n_splits=n_splits,
    )
    mask = ~np.isnan(oof)
    calibrator = _fit_calibrator(oof[mask], y_tr[mask], calibrator_mode)

    base = _create_model(model_type, params)
    base.fit(X_tr, y_tr, sample_weight=w_tr)
    raw_val = base.predict_proba(X_win)[:, 1]
    return raw_val if calibrator is None else calibrator.predict(raw_val)


def _run_window(train_df, win_df, feature_cols, target, model_type, odds_map,
                n_splits, calibrator_mode, xgb_profile):
    res = WindowResult(
        label="",
        start=str(win_df["event_date"].min()) if len(win_df) else "",
        end=str(win_df["event_date"].max()) if len(win_df) else "",
        n_fights=len(win_df), n_with_odds=0,
    )
    if len(train_df) < 200 or len(win_df) < 5:
        return res

    params = _xgb_params(xgb_profile)
    X_tr = train_df[feature_cols].values
    y_tr = train_df[target].astype(int).values
    w_tr = compute_sample_weights(train_df["event_date"])
    X_win = win_df[feature_cols].values
    y_win = win_df[target].astype(int).values

    p_win = _fit_branch(
        model_type, params, X_tr, y_tr, w_tr, train_df["event_date"], X_win,
        n_splits, calibrator_mode,
    )

    try:
        res.auc = float(roc_auc_score(y_win, p_win)) if len(set(y_win)) > 1 else None
    except Exception:
        res.auc = None
    res.brier = float(brier_score_loss(y_win, p_win))
    res.ece = float(compute_ece(y_win, p_win))
    res.accuracy = float(((p_win >= 0.5).astype(int) == y_win).mean())

    fids = win_df["fight_id"].values
    gaps_all, gaps_rec = [], []
    bets_by_fight = {}
    edge_threshold = config.EDGE_THRESHOLD
    kelly_fraction = config.KELLY_FRACTION
    per_bet_cap = 0.05
    max_lines = getattr(config, "MAX_LINES_PER_FIGHT", 2)

    for i, fid in enumerate(fids):
        if fid not in odds_map:
            continue
        oo, uo = odds_map[fid]
        p_over_nv, p_under_nv = no_vig_probabilities(oo, uo)
        gaps_all.append(p_win[i] - p_over_nv)

        over_edge = p_win[i] - p_over_nv
        under_edge = (1 - p_win[i]) - p_under_nv
        best_side = None
        if over_edge > edge_threshold:
            best_side = ("OVER", over_edge, oo, p_over_nv)
        if under_edge > edge_threshold and under_edge > over_edge:
            best_side = ("UNDER", under_edge, uo, p_under_nv)
        if best_side is None:
            continue
        side, edge, odds, placement_nv = best_side
        bets_by_fight.setdefault(fid, []).append(
            (edge, {"i": i, "side": side, "odds": odds, "placement_nv": placement_nv})
        )

    recommended = []
    for fid, items in bets_by_fight.items():
        items.sort(key=lambda x: x[0], reverse=True)
        for edge, b in items[:max_lines]:
            recommended.append({"fight_id": fid, **b})
    res.n_with_odds = sum(1 for f in fids if f in odds_map)

    bankroll = 10_000.0
    start_bankroll = bankroll
    for b in recommended:
        side, odds, idx = b["side"], b["odds"], b["i"]
        p = p_win[idx] if side == "OVER" else 1 - p_win[idx]
        dec = american_to_decimal(odds)
        b_profit = dec - 1.0
        f_kelly = max(0.0, (p * b_profit - (1 - p)) / b_profit) if b_profit > 0 else 0.0
        wager = min(bankroll * kelly_fraction * f_kelly, bankroll * per_bet_cap)
        if wager < 1.0:
            continue
        actual = y_win[idx]
        win = (actual == 1 and side == "OVER") or (actual == 0 and side == "UNDER")
        res.n_bets += 1
        res.wagered += wager
        if win:
            bankroll += wager * b_profit
            res.wins += 1
            res.bet_returns.append(b_profit)
        else:
            bankroll -= wager
            res.bet_returns.append(-1.0)
        p_over_nv, p_under_nv = no_vig_probabilities(*odds_map[b["fight_id"]])
        rec_gap = p_win[idx] - p_over_nv if side == "OVER" else (1 - p_win[idx]) - p_under_nv
        gaps_rec.append(rec_gap)

    res.pnl = bankroll - start_bankroll
    if gaps_all:
        res.gap_all = float(np.mean(gaps_all))
    if gaps_rec:
        res.gap_rec = float(np.mean(gaps_rec))
    return res


def _summarize(results):
    total_bets = total_wagered = total_pnl = 0.0
    total_bets = int(total_bets)
    all_returns, briers, eces, gaps_rec = [], [], [], []
    gate_pass = valid = 0
    for r in results:
        total_bets += r.n_bets
        total_wagered += r.wagered
        total_pnl += r.pnl
        all_returns.extend(r.bet_returns)
        if r.brier is not None:
            briers.append((r.n_fights, r.brier))
        if r.ece is not None:
            eces.append((r.n_fights, r.ece))
            valid += 1
            if r.ece <= 0.08:
                gate_pass += 1
        if r.gap_rec is not None:
            gaps_rec.append((r.n_bets, r.gap_rec))

    def wavg(pairs):
        ws = sum(n for n, _ in pairs)
        return sum(n * v for n, v in pairs) / ws if ws else None

    roi = total_pnl / total_wagered * 100 if total_wagered else 0.0
    lo, hi = _bootstrap_roi_ci(np.asarray(all_returns, dtype=float))
    return {
        "roi_pct": roi,
        "roi_ci95_pct": [lo, hi],
        "n_bets": total_bets,
        "wagered": total_wagered,
        "pnl": total_pnl,
        "brier_size_weighted": wavg(briers),
        "ece_size_weighted": wavg(eces),
        "gap_rec_size_weighted": wavg(gaps_rec),
        "ece_gate_pass": gate_pass,
        "ece_gate_total": valid,
    }


def _run_config(name, df, feature_cols, odds_map, target, model_type, windows,
                n_splits, calibrator_mode, xgb_profile):
    print(f"\n=== {name} (splits={n_splits}, cal={calibrator_mode}, xgb={xgb_profile}) ===",
          flush=True)
    t0 = time.time()
    results = []
    for label, w_start, w_end in windows:
        train_df = df[df["event_date"] < w_start]
        win_df = df[(df["event_date"] >= w_start) & (df["event_date"] < w_end)]
        res = _run_window(
            train_df, win_df, feature_cols, target, model_type, odds_map,
            n_splits, calibrator_mode, xgb_profile,
        )
        res.label = label
        results.append(res)
        ece_s = f"{res.ece:.4f}" if res.ece is not None else "  nan"
        brier_s = f"{res.brier:.4f}" if res.brier is not None else "  nan"
        elapsed = time.time() - t0
        print(f"  [{label}] ECE={ece_s} Brier={brier_s} bets={res.n_bets} "
              f"pnl={res.pnl:+.0f}  [elapsed {elapsed:.0f}s]", flush=True)

    summary = _summarize(results)
    summary["config"] = name
    summary["n_splits"] = n_splits
    summary["calibrator_mode"] = calibrator_mode
    summary["xgb_profile"] = xgb_profile
    summary["runtime_sec"] = time.time() - t0
    return summary, results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="over_2_5_rounds")
    ap.add_argument("--model", default="xgboost")
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--save", default="data/calibration_fixes_sweep.json")
    ap.add_argument("--configs", default="A,B,C,D")
    args = ap.parse_args()

    from database.db import get_connection

    print("Loading feature matrix...", flush=True)
    df = build_feature_matrix()
    df = impute_with_weight_class_averages(df)
    df = df.dropna(subset=[args.target]).copy()
    df[args.target] = df[args.target].astype(int)
    feature_cols = get_feature_columns(df)

    conn = get_connection()
    odds_map = _fetch_odds_map(conn, LINE_TYPE_MAP[args.target])
    conn.close()

    windows = quarterly_windows(args.start, args.end)
    print(f"Matrix: {len(df)} fights, {len(feature_cols)} cols, "
          f"{len(windows)} windows, {len(odds_map)} odds-rows", flush=True)

    configs = {
        "A": ("baseline (5-fold, auto)", 5, "auto", "baseline"),
        "B": ("n_splits=10 (auto)", 10, "auto", "baseline"),
        "C": ("n_splits=10 + ensemble", 10, "ensemble_mean", "baseline"),
        "D": ("10-fold + ensemble + regXGB", 10, "ensemble_mean", "regularized"),
    }
    requested = [c.strip() for c in args.configs.split(",") if c.strip()]
    summaries = []
    per_config_windows = {}

    def _default(o):
        if hasattr(o, "item"):
            return o.item()
        if hasattr(o, "tolist"):
            return o.tolist()
        raise TypeError(f"not serializable: {type(o).__name__}")

    for key in requested:
        if key not in configs:
            print(f"Unknown config '{key}'; skipping", flush=True)
            continue
        name, n_splits, cal, xgb_profile = configs[key]
        summary, results = _run_config(
            name, df, feature_cols, odds_map, args.target, args.model,
            windows, n_splits, cal, xgb_profile,
        )
        summary["key"] = key
        summaries.append(summary)
        per_config_windows[key] = [
            {k: v for k, v in asdict(r).items()
             if k not in ("bet_returns", "p_aware", "p_blind", "y_win", "fids")}
            for r in results
        ]
        if args.save:
            os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
            with open(args.save, "w") as f:
                json.dump({"summaries": summaries,
                           "per_config_windows": per_config_windows},
                          f, indent=2, default=_default)
            print(f"  saved intermediate → {args.save}", flush=True)

    print("\n=== SUMMARY ===")
    for s in summaries:
        gate = f"{s['ece_gate_pass']}/{s['ece_gate_total']}"
        print(f"  {s['key']} {s['config']:34s} "
              f"ROI={s['roi_pct']:+6.2f}% "
              f"[{s['roi_ci95_pct'][0]:+6.2f},{s['roi_ci95_pct'][1]:+6.2f}]  "
              f"ECE={s['ece_size_weighted']:.4f}  "
              f"Brier={s['brier_size_weighted']:.4f}  gate {gate}  "
              f"({s['runtime_sec']:.0f}s)")


if __name__ == "__main__":
    main()
