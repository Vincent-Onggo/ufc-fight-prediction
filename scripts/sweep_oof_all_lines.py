"""Walk-forward: baseline (val-split cal) vs OOF cal, for every O/U line.

Compares aggregate ROI/PnL per line so we know OOF calibration helps
broadly — not just on 2.5.
"""
import sys, warnings, re
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss

import config
from features.engineer import (
    build_feature_matrix, get_feature_columns,
    impute_with_weight_class_averages,
)
from models.train_over_under import (
    _create_model, _default_params, CalibratedModel,
)
from models.calibration import (
    select_best_calibrator, compute_ece, cross_fit_oof_predictions,
)
from database.db import get_connection, get_odds_map

LINES = [("over_1_5_rounds", "over_under_1.5"),
         ("over_2_5_rounds", "over_under_2.5"),
         ("over_3_5_rounds", "over_under_3.5"),
         ("over_4_5_rounds", "over_under_4.5")]
EDGE = config.EDGE_THRESHOLD
KELLY = config.KELLY_FRACTION
BANKROLL0 = 10000.0


def recency_w(dates):
    hl = config.SAMPLE_WEIGHT_HALF_LIFE_YEARS
    d = pd.to_datetime(dates)
    years_ago = (d.max() - d).dt.total_seconds() / (365.25 * 86400)
    return np.exp(-np.log(2) / hl * years_ago).values


def backtest(y, p, imp):
    bk = BANKROLL0; bets = wins = 0; wag = 0.0
    for i in range(len(y)):
        b = imp[i]
        if b is None or np.isnan(b): continue
        oe = p[i] - b; ue = (1 - p[i]) - (1 - b)
        if oe > EDGE:
            dec = 1 / b if b > 0 else 2.0
            k = KELLY * max(0, oe / (dec - 1)) if dec > 1 else 0
            w = bk * min(k, 0.10)
            if w < 1: continue
            bets += 1; wag += w
            if y[i] == 1: bk += w * (dec - 1); wins += 1
            else: bk -= w
        elif ue > EDGE:
            ub = 1 - b; dec = 1 / ub if ub > 0 else 2.0
            k = KELLY * max(0, ue / (dec - 1)) if dec > 1 else 0
            w = bk * min(k, 0.10)
            if w < 1: continue
            bets += 1; wag += w
            if y[i] == 0: bk += w * (dec - 1); wins += 1
            else: bk -= w
    return dict(bets=bets, wins=wins, wagered=wag, pnl=bk - BANKROLL0)


def run(target, odds_map, df, feats, variant):
    rows = []
    for fold in config.CV_FOLDS:
        tr = df[df["event_date"] < fold["train_end"]]
        va = df[(df["event_date"] >= fold["train_end"]) & (df["event_date"] < fold["val_end"])]
        if len(tr) < 50 or len(va) < 10: continue

        X_tr, y_tr = tr[feats].values, tr[target].values
        X_va, y_va = va[feats].values, va[target].values
        w_tr = recency_w(tr["event_date"])

        if variant == "baseline":
            # 80/20 calibration within train set
            cutoff = tr["event_date"].sort_values().iloc[int(len(tr) * 0.8)]
            fm = tr["event_date"] < cutoff
            cm = tr["event_date"] >= cutoff
            base = _create_model("xgboost", _default_params("xgboost"))
            base.fit(X_tr[fm], y_tr[fm], sample_weight=w_tr[fm])
            raw_cal = base.predict_proba(X_tr[cm])[:, 1]
            cal, _, _ = select_best_calibrator(raw_cal, y_tr[cm])
            raw_va = base.predict_proba(X_va)[:, 1]
            p_va = cal.predict(raw_va) if cal else raw_va
        else:  # oof
            def _f():
                return _create_model("xgboost", _default_params("xgboost"))
            oof = cross_fit_oof_predictions(_f, X_tr, y_tr, tr["event_date"],
                                            sample_weights=w_tr, n_splits=5)
            mask = ~np.isnan(oof)
            cal, _, _ = select_best_calibrator(oof[mask], y_tr[mask])
            base = _create_model("xgboost", _default_params("xgboost"))
            base.fit(X_tr, y_tr, sample_weight=w_tr)
            raw_va = base.predict_proba(X_va)[:, 1]
            p_va = cal.predict(raw_va) if cal else raw_va

        imp = np.array([odds_map[fid]["over_implied"] if fid in odds_map else np.nan
                        for fid in va["fight_id"].values])
        bt = backtest(y_va, p_va, imp)
        rows.append(dict(
            auc=roc_auc_score(y_va, p_va) if len(set(y_va)) > 1 else np.nan,
            brier=brier_score_loss(y_va, p_va),
            ece=compute_ece(y_va, p_va),
            **bt,
        ))
    return rows


def main():
    print("Loading features...")
    df = build_feature_matrix()
    df = impute_with_weight_class_averages(df)
    feats = get_feature_columns(df)
    conn = get_connection()

    results = []
    for target, lt in LINES:
        sub = df.dropna(subset=[target]).copy()
        sub[target] = sub[target].astype(int)
        odds = get_odds_map(conn, lt)
        if not odds:
            print(f"\n[{target}] no odds — skipping"); continue
        print(f"\n=== {target}  (odds rows: {len(odds)}) ===")
        for v in ["baseline", "oof"]:
            rs = run(target, odds, sub, feats, v)
            bets = sum(r["bets"] for r in rs)
            wins = sum(r["wins"] for r in rs)
            wag = sum(r["wagered"] for r in rs)
            pnl = sum(r["pnl"] for r in rs)
            roi = pnl / wag * 100 if wag else 0
            wr = wins / bets * 100 if bets else 0
            auc = np.nanmean([r["auc"] for r in rs])
            br = np.mean([r["brier"] for r in rs])
            ece = np.mean([r["ece"] for r in rs])
            print(f"  {v:8s}  bets={bets:4d}  wr={wr:5.1f}%  ROI={roi:+6.2f}%  "
                  f"PnL=${pnl:+,.0f}  AUC={auc:.3f}  Brier={br:.4f}  ECE={ece:.4f}")
            results.append(dict(line=target, variant=v, bets=bets, wr=wr,
                                roi=roi, pnl=pnl, auc=auc, brier=br, ece=ece))
    conn.close()

    print("\n=== FINAL ===")
    out = pd.DataFrame(results)
    print(out.round({"wr": 1, "roi": 2, "pnl": 0, "auc": 3, "brier": 4, "ece": 4}).to_string(index=False))

    print("\nDelta (oof − baseline) per line:")
    for target, _ in LINES:
        b = next((r for r in results if r["line"] == target and r["variant"] == "baseline"), None)
        o = next((r for r in results if r["line"] == target and r["variant"] == "oof"), None)
        if b and o:
            print(f"  {target:18s}  ΔROI={o['roi'] - b['roi']:+6.2f}pp   "
                  f"ΔPnL=${o['pnl'] - b['pnl']:+,.0f}   Δbets={o['bets'] - b['bets']:+d}")


if __name__ == "__main__":
    main()
