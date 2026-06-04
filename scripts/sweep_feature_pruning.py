"""Step 3 — Feature pruning sweep.

Tests whether dropping low-|SHAP| features reduces size-weighted ECE or
improves ROI under Config C (Step 2 winner: n_splits=10 OOF,
Platt+Iso+Beta ensemble calibrator, baseline XGB params).

Hypothesis: 201-feature hypothesis space is too wide for ~5k training
rows per window; the tail of the |SHAP| distribution adds variance
without signal, causing per-window ECE inflation at the probability
tails.

Configs:
    E1. control — all features (equivalent to Config C)
    E2. drop venue + referee (~9 features, 1.8 % of |SHAP|)
    E3. E2 + bottom 10 % by |SHAP| (excluding market which we always keep)
    E4. E2 + bottom 20 % by |SHAP| (excluding market)

Market features are never pruned because they are ranks 1 and 2
by |SHAP| and carry the model's only direct calibration anchor.

Output: data/feature_pruning_sweep.json.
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
from models.train_over_under import _create_model, compute_sample_weights
from models.calibration import (
    BetaCalibrator,
    IsotonicCalibrator,
    PlattCalibrator,
    compute_ece,
    cross_fit_oof_predictions,
)
from predict.kelly import american_to_decimal, no_vig_probabilities
from scripts.walk_forward_backtest import (
    LINE_TYPE_MAP,
    WindowResult,
    _bootstrap_roi_ci,
    _fetch_odds_map,
    quarterly_windows,
)


# ---- Config C kernel (reused) -----------------------------------------------

def _xgb_baseline():
    return {
        "n_estimators": 731, "max_depth": 4, "learning_rate": 0.0195,
        "min_child_weight": 5, "subsample": 0.553, "colsample_bytree": 0.491,
        "reg_alpha": 0.058, "reg_lambda": 0.102, "gamma": 7.481,
        "objective": "binary:logistic", "eval_metric": "logloss",
        "random_state": 42, "verbosity": 0,
    }


class _EnsembleCalibrator:
    def __init__(self):
        self.components = [PlattCalibrator(), IsotonicCalibrator(), BetaCalibrator()]

    def fit(self, raw_proba, y_true):
        for c in self.components:
            c.fit(raw_proba, y_true)
        return self

    def predict(self, raw_proba):
        return np.column_stack([c.predict(raw_proba) for c in self.components]).mean(axis=1)


def _fit_branch(model_type, params, X_tr, y_tr, w_tr, train_dates, X_win, n_splits=10):
    def _factory():
        return _create_model(model_type, params)

    oof = cross_fit_oof_predictions(
        _factory, X_tr, y_tr, train_dates,
        sample_weights=w_tr, n_splits=n_splits,
    )
    mask = ~np.isnan(oof)
    calibrator = None
    if mask.sum() >= 50 and len(np.unique(y_tr[mask])) > 1:
        calibrator = _EnsembleCalibrator().fit(oof[mask], y_tr[mask])

    base = _create_model(model_type, params)
    base.fit(X_tr, y_tr, sample_weight=w_tr)
    raw_val = base.predict_proba(X_win)[:, 1]
    return raw_val if calibrator is None else calibrator.predict(raw_val)


def _run_window(train_df, win_df, feature_cols, target, model_type, odds_map):
    res = WindowResult(
        label="",
        start=str(win_df["event_date"].min()) if len(win_df) else "",
        end=str(win_df["event_date"].max()) if len(win_df) else "",
        n_fights=len(win_df), n_with_odds=0,
    )
    if len(train_df) < 200 or len(win_df) < 5:
        return res

    params = _xgb_baseline()
    X_tr = train_df[feature_cols].values
    y_tr = train_df[target].astype(int).values
    w_tr = compute_sample_weights(train_df["event_date"])
    X_win = win_df[feature_cols].values
    y_win = win_df[target].astype(int).values

    p_win = _fit_branch(
        model_type, params, X_tr, y_tr, w_tr, train_df["event_date"], X_win,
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
        best = None
        if over_edge > edge_threshold:
            best = ("OVER", over_edge, oo, p_over_nv)
        if under_edge > edge_threshold and under_edge > over_edge:
            best = ("UNDER", under_edge, uo, p_under_nv)
        if best is None:
            continue
        side, edge, odds, placement_nv = best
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
        "roi_pct": roi, "roi_ci95_pct": [lo, hi],
        "n_bets": total_bets, "wagered": total_wagered, "pnl": total_pnl,
        "brier_size_weighted": wavg(briers),
        "ece_size_weighted": wavg(eces),
        "gap_rec_size_weighted": wavg(gaps_rec),
        "ece_gate_pass": gate_pass, "ece_gate_total": valid,
    }


# ---- SHAP ranking for pruning lists -----------------------------------------

def _compute_full_shap(df, feature_cols, target):
    import shap
    df = df.sort_values("event_date").reset_index(drop=True)
    # Same recipe as scripts/feature_source_ranking.py: train on 90 %
    # chronological, SHAP on the remaining 10 %.
    split = int(len(df) * 0.9)
    tr, te = df.iloc[:split], df.iloc[split:]
    params = _xgb_baseline()
    model = _create_model("xgboost", params)
    X_tr = tr[feature_cols].values
    y_tr = tr[target].astype(int).values
    w_tr = compute_sample_weights(tr["event_date"])
    model.fit(X_tr, y_tr, sample_weight=w_tr)

    rng = np.random.default_rng(42)
    n = min(1000, len(te))
    idx = rng.choice(len(te), size=n, replace=False)
    X_eval = te.iloc[idx][feature_cols].values

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_eval)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    mean_abs = np.abs(shap_values).mean(axis=0)
    return pd.DataFrame({"feature": feature_cols, "mean_abs_shap": mean_abs})\
        .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def _venue_referee_cols(cols):
    drops = []
    for c in cols:
        lc = c.lower()
        if lc.startswith("venue_") or lc.startswith("commission_") or lc == "is_international_card":
            drops.append(c)
        elif lc.startswith("referee_"):
            drops.append(c)
    return drops


def _drop_list(feature_cols, shap_df, drop_venue_referee: bool,
               bottom_pct: float) -> list[str]:
    """Compute the list of feature columns to drop."""
    protected = {c for c in feature_cols if c.lower().startswith("market_")
                 or c == "weight_class_encoded"}
    drops = set()
    if drop_venue_referee:
        drops.update(_venue_referee_cols(feature_cols))
    if bottom_pct > 0:
        # Rank non-protected, non-already-dropped features by |SHAP|; pick bottom pct
        ranked = shap_df[~shap_df["feature"].isin(protected | drops)]\
            .sort_values("mean_abs_shap", ascending=True)
        n_drop = int(len(feature_cols) * bottom_pct)
        drops.update(ranked.head(n_drop)["feature"].tolist())
    return [c for c in drops if c not in protected]


def _run_config(name, df, feature_cols, odds_map, target, model_type, windows):
    print(f"\n=== {name} ({len(feature_cols)} features) ===", flush=True)
    t0 = time.time()
    results = []
    for label, w_start, w_end in windows:
        train_df = df[df["event_date"] < w_start]
        win_df = df[(df["event_date"] >= w_start) & (df["event_date"] < w_end)]
        res = _run_window(train_df, win_df, feature_cols, target, model_type, odds_map)
        res.label = label
        results.append(res)
        ece_s = f"{res.ece:.4f}" if res.ece is not None else "  nan"
        print(f"  [{label}] ECE={ece_s} bets={res.n_bets} pnl={res.pnl:+.0f} "
              f"[elapsed {time.time()-t0:.0f}s]", flush=True)
    summary = _summarize(results)
    summary["config"] = name
    summary["n_features"] = len(feature_cols)
    summary["runtime_sec"] = time.time() - t0
    return summary, results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="over_2_5_rounds")
    ap.add_argument("--model", default="xgboost")
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--save", default="data/feature_pruning_sweep.json")
    ap.add_argument("--configs", default="E1,E2,E3,E4")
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

    print("Computing full SHAP ranking for pruning thresholds...", flush=True)
    t0 = time.time()
    shap_df = _compute_full_shap(df, feature_cols, args.target)
    print(f"  done in {time.time()-t0:.0f}s", flush=True)

    vr_cols = _venue_referee_cols(feature_cols)
    print(f"  venue+referee cols: {len(vr_cols)}")

    configs = {
        "E1": ("control (all features)", feature_cols),
        "E2": ("drop venue+referee", [c for c in feature_cols if c not in vr_cols]),
        "E3": ("E2 + bottom 10 %", [c for c in feature_cols
                                     if c not in set(_drop_list(feature_cols, shap_df, True, 0.10))]),
        "E4": ("E2 + bottom 20 %", [c for c in feature_cols
                                     if c not in set(_drop_list(feature_cols, shap_df, True, 0.20))]),
    }
    requested = [c.strip() for c in args.configs.split(",") if c.strip()]
    summaries = []
    per_config_windows = {}
    drop_lists = {}

    def _default(o):
        if hasattr(o, "item"):
            return o.item()
        if hasattr(o, "tolist"):
            return o.tolist()
        raise TypeError(f"not serializable: {type(o).__name__}")

    for key in requested:
        if key not in configs:
            print(f"Unknown config '{key}'; skipping")
            continue
        name, cols = configs[key]
        dropped = [c for c in feature_cols if c not in set(cols)]
        drop_lists[key] = dropped
        print(f"\n{key} {name}: keep={len(cols)}, drop={len(dropped)}", flush=True)
        summary, results = _run_config(
            name, df, cols, odds_map, args.target, args.model, windows,
        )
        summary["key"] = key
        summary["dropped_features"] = dropped
        summaries.append(summary)
        per_config_windows[key] = [
            {k: v for k, v in asdict(r).items()
             if k not in ("bet_returns", "p_aware", "p_blind", "y_win", "fids")}
            for r in results
        ]
        if args.save:
            os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
            with open(args.save, "w") as f:
                json.dump({
                    "summaries": summaries,
                    "per_config_windows": per_config_windows,
                    "drop_lists": drop_lists,
                    "shap_ranking": shap_df.to_dict(orient="records"),
                }, f, indent=2, default=_default)
            print(f"  saved → {args.save}", flush=True)

    print("\n=== SUMMARY ===")
    for s in summaries:
        gate = f"{s['ece_gate_pass']}/{s['ece_gate_total']}"
        print(f"  {s['key']} {s['config']:30s} feats={s['n_features']:3d} "
              f"ROI={s['roi_pct']:+6.2f}% "
              f"[{s['roi_ci95_pct'][0]:+6.2f},{s['roi_ci95_pct'][1]:+6.2f}]  "
              f"ECE={s['ece_size_weighted']:.4f}  "
              f"Brier={s['brier_size_weighted']:.4f}  gate {gate}  "
              f"bets={s['n_bets']}")


if __name__ == "__main__":
    main()
