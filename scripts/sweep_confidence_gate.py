"""Does confidence gating improve PnL on top of OOF calibration?

Same OOF pipeline, but only place a bet when the model's probability is
at least `gate` away from 0.5 (model has a real opinion, not a coin flip).
Tested across all O/U lines and multiple gate thresholds.
"""
import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import config
from features.engineer import (
    build_feature_matrix, get_feature_columns,
    impute_with_weight_class_averages,
)
from models.train_over_under import _create_model, _default_params
from models.calibration import select_best_calibrator, cross_fit_oof_predictions
from database.db import get_connection, get_odds_map

LINES = [("over_1_5_rounds", "over_under_1.5"),
         ("over_2_5_rounds", "over_under_2.5"),
         ("over_3_5_rounds", "over_under_3.5"),
         ("over_4_5_rounds", "over_under_4.5")]
GATES = [0.00, 0.05, 0.10, 0.15, 0.20]
EDGE = config.EDGE_THRESHOLD
KELLY = config.KELLY_FRACTION
BANKROLL0 = 10000.0


def recency_w(dates):
    hl = config.SAMPLE_WEIGHT_HALF_LIFE_YEARS
    d = pd.to_datetime(dates)
    years_ago = (d.max() - d).dt.total_seconds() / (365.25 * 86400)
    return np.exp(-np.log(2) / hl * years_ago).values


def backtest(y, p, imp, gate):
    bk = BANKROLL0; bets = wins = 0; wag = 0.0
    for i in range(len(y)):
        b = imp[i]
        if b is None or np.isnan(b): continue
        if abs(p[i] - 0.5) < gate: continue  # confidence gate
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


def oof_preds(target, sub, feats):
    per_fold = []
    for fold in config.CV_FOLDS:
        tr = sub[sub["event_date"] < fold["train_end"]]
        va = sub[(sub["event_date"] >= fold["train_end"]) & (sub["event_date"] < fold["val_end"])]
        if len(tr) < 50 or len(va) < 10: continue
        X_tr, y_tr = tr[feats].values, tr[target].values
        X_va, y_va = va[feats].values, va[target].values
        w_tr = recency_w(tr["event_date"])
        def _f(): return _create_model("xgboost", _default_params("xgboost"))
        oof = cross_fit_oof_predictions(_f, X_tr, y_tr, tr["event_date"],
                                        sample_weights=w_tr, n_splits=5)
        mask = ~np.isnan(oof)
        cal, _, _ = select_best_calibrator(oof[mask], y_tr[mask])
        base = _create_model("xgboost", _default_params("xgboost"))
        base.fit(X_tr, y_tr, sample_weight=w_tr)
        raw_va = base.predict_proba(X_va)[:, 1]
        p_va = cal.predict(raw_va) if cal else raw_va
        per_fold.append((va["fight_id"].values, y_va, p_va))
    return per_fold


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
        if not odds: continue
        print(f"\n=== {target} ===")
        folds = oof_preds(target, sub, feats)
        for gate in GATES:
            tot = dict(bets=0, wins=0, wagered=0.0, pnl=0.0)
            for fids, y, p in folds:
                imp = np.array([odds[fid]["over_implied"] if fid in odds else np.nan for fid in fids])
                bt = backtest(y, p, imp, gate)
                for k in tot: tot[k] += bt[k]
            roi = tot["pnl"] / tot["wagered"] * 100 if tot["wagered"] else 0
            wr = tot["wins"] / tot["bets"] * 100 if tot["bets"] else 0
            print(f"  gate={gate:.2f}  bets={tot['bets']:4d}  wr={wr:5.1f}%  "
                  f"ROI={roi:+6.2f}%  PnL=${tot['pnl']:+,.0f}")
            results.append(dict(line=target, gate=gate, bets=tot["bets"],
                                wr=wr, roi=roi, pnl=tot["pnl"]))
    conn.close()

    # Best gate per line
    print("\n=== BEST GATE PER LINE (by PnL) ===")
    dfres = pd.DataFrame(results)
    for target, _ in LINES:
        rows = dfres[dfres["line"] == target]
        if rows.empty: continue
        best = rows.loc[rows["pnl"].idxmax()]
        zero = rows[rows["gate"] == 0.0].iloc[0]
        print(f"  {target:18s}  gate=0: PnL=${zero['pnl']:+,.0f}  →  "
              f"best gate={best['gate']:.2f}: PnL=${best['pnl']:+,.0f}  "
              f"(ΔPnL=${best['pnl'] - zero['pnl']:+,.0f}, bets {int(zero['bets'])}→{int(best['bets'])})")


if __name__ == "__main__":
    main()
