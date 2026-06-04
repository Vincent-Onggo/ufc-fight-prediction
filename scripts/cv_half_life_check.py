"""Walk-forward CV sanity check: compare hl=5 vs hl=10 on each fold.

For each fold, trains xgboost O/U 2.5 with given half-life, reports
AUC/Brier/ECE + real-odds ROI at edge=0.05.
"""
import sys, warnings, re
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

import config
from features.engineer import (
    build_feature_matrix, get_feature_columns,
    impute_with_weight_class_averages,
)
from models.train_over_under import (
    compute_sample_weights, _create_model, _default_params, CalibratedModel,
)
from models.calibration import select_best_calibrator, compute_ece
from database.db import get_connection, get_odds_map

TARGET = "over_2_5_rounds"
MODEL_TYPE = "xgboost"
HALF_LIVES = [5.0, 10.0]
EDGE = 0.05
KELLY = config.KELLY_FRACTION
BANKROLL0 = 10000.0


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
    roi = (bk - BANKROLL0) / wag * 100 if wag > 0 else 0.0
    wr = wins / bets * 100 if bets else 0.0
    return dict(bets=bets, wr=wr, roi=roi, pnl=bk - BANKROLL0, wagered=wag)


def run_fold(df, feats, fold, hl, odds_map):
    train_end, val_end = fold["train_end"], fold["val_end"]
    tr = df[df["event_date"] < train_end]
    va = df[(df["event_date"] >= train_end) & (df["event_date"] < val_end)]
    if len(tr) < 50 or len(va) < 10: return None

    # Split train into fit (80%) + cal (20%) by date
    sorted_dates = tr["event_date"].sort_values()
    cal_cut = sorted_dates.iloc[int(len(sorted_dates) * 0.8)]
    fit = tr[tr["event_date"] < cal_cut]
    cal = tr[tr["event_date"] >= cal_cut]

    X_fit, y_fit = fit[feats].values, fit[TARGET].values
    X_cal, y_cal = cal[feats].values, cal[TARGET].values
    X_va, y_va = va[feats].values, va[TARGET].values

    dates = pd.to_datetime(fit["event_date"])
    ref = dates.max()
    years_ago = (ref - dates).dt.total_seconds() / (365.25 * 86400)
    w = np.exp(-np.log(2) / hl * years_ago).values

    base = _create_model(MODEL_TYPE, _default_params(MODEL_TYPE))
    base.fit(X_fit, y_fit, sample_weight=w)

    raw_cal = base.predict_proba(X_cal)[:, 1]
    calib, _, _ = select_best_calibrator(raw_cal, y_cal)
    mdl = CalibratedModel(base, calib) if calib is not None else base
    p_va = mdl.predict_proba(X_va)[:, 1]

    imp = np.array([odds_map[fid]["over_implied"] if fid in odds_map else np.nan
                    for fid in va["fight_id"].values])
    bt = backtest(y_va, p_va, imp)
    cov = int(np.sum(~np.isnan(imp)))

    return dict(
        fold=f"{train_end}→{val_end}", n=len(va), coverage=cov,
        auc=roc_auc_score(y_va, p_va) if len(set(y_va)) > 1 else np.nan,
        brier=brier_score_loss(y_va, p_va),
        ece=compute_ece(y_va, p_va),
        **bt,
    )


def main():
    print("Loading features...")
    df = build_feature_matrix()
    df = impute_with_weight_class_averages(df)
    df = df.dropna(subset=[TARGET])
    df[TARGET] = df[TARGET].astype(int)
    feats = get_feature_columns(df)

    conn = get_connection()
    odds_map = get_odds_map(conn, "over_under_2.5")
    conn.close()

    for hl in HALF_LIVES:
        print(f"\n===== half-life = {hl}y =====")
        rows = []
        for fold in config.CV_FOLDS:
            r = run_fold(df, feats, fold, hl, odds_map)
            if r is None: continue
            rows.append(r)
            print(f"  {r['fold']}  n={r['n']:4d}  odds={r['coverage']:4d}  "
                  f"AUC={r['auc']:.3f}  Brier={r['brier']:.4f}  ECE={r['ece']:.4f}  "
                  f"bets={r['bets']:3d}  wr={r['wr']:5.1f}%  ROI={r['roi']:+6.2f}%  "
                  f"PnL=${r['pnl']:+,.0f}")
        if rows:
            total_bets = sum(r["bets"] for r in rows)
            total_wins = sum(int(round(r["wr"] / 100 * r["bets"])) for r in rows)
            total_wag = sum(r["wagered"] for r in rows)
            total_pnl = sum(r["pnl"] for r in rows)
            agg_roi = total_pnl / total_wag * 100 if total_wag > 0 else 0
            agg_wr = total_wins / total_bets * 100 if total_bets else 0
            avg_auc = np.nanmean([r["auc"] for r in rows])
            avg_br = np.mean([r["brier"] for r in rows])
            print(f"  AGG: bets={total_bets}  wr={agg_wr:.1f}%  ROI={agg_roi:+.2f}%  "
                  f"PnL=${total_pnl:+,.0f}  avgAUC={avg_auc:.3f}  avgBrier={avg_br:.4f}")


if __name__ == "__main__":
    main()
