"""Walk-forward comparison of calibration + ensembling variants.

Variants tested on O/U 2.5 at edge=0.05:
  baseline  : xgb only, per-fold 80/20 calibrator (current production path)
  ens_avg   : mean of xgb+lgbm+logistic, per-fold 80/20 calibrator
  beta_cal  : xgb only, beta calibration fit on 80/20
  oof_cal   : xgb only, cross-fitted OOF calibrator (uses full train set)
  combo     : ensemble + OOF calibrator (best-of)

Each variant runs on the 5 walk-forward folds in config.CV_FOLDS.
"""
import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss

import config
from features.engineer import (
    build_feature_matrix, get_feature_columns,
    impute_with_weight_class_averages,
)
from models.train_over_under import (
    compute_sample_weights, _create_model, _default_params, CalibratedModel,
)
from models.calibration import (
    IsotonicCalibrator, PlattCalibrator, TemperatureScaler,
    select_best_calibrator, compute_ece,
)
from database.db import get_connection, get_odds_map

TARGET = "over_2_5_rounds"
EDGE = 0.05
KELLY = config.KELLY_FRACTION
BANKROLL0 = 10000.0
OOF_FOLDS = 5  # cross-fit splits inside train set


class BetaCalibrator:
    """Beta calibration: cal_p = sigmoid(a*log(p) + b*log(1-p) + c)."""
    def fit(self, p, y):
        p = np.clip(p, 1e-7, 1 - 1e-7)
        X = np.column_stack([np.log(p), np.log(1 - p)])
        self.lr = LogisticRegression(C=1e10, max_iter=1000).fit(X, y)
        return self
    def predict(self, p):
        p = np.clip(p, 1e-7, 1 - 1e-7)
        X = np.column_stack([np.log(p), np.log(1 - p)])
        return self.lr.predict_proba(X)[:, 1]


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
    return dict(bets=bets, wr=wr, roi=roi, pnl=bk - BANKROLL0, wagered=wag, wins=wins)


def recency_weights(dates):
    hl = config.SAMPLE_WEIGHT_HALF_LIFE_YEARS
    d = pd.to_datetime(dates)
    years_ago = (d.max() - d).dt.total_seconds() / (365.25 * 86400)
    return np.exp(-np.log(2) / hl * years_ago).values


def fit_single(model_type, X, y, w):
    m = _create_model(model_type, _default_params(model_type))
    if model_type == "logistic":
        m.fit(X, y, sample_weight=w)
    else:
        m.fit(X, y, sample_weight=w)
    return m


def oof_predict(model_type, X, y, dates, n_splits=OOF_FOLDS):
    """Time-based OOF predictions — earliest chunk has no OOF pred (skipped)."""
    order = np.argsort(dates.values)
    X_s, y_s = X[order], y[order]
    w_s = recency_weights(dates.iloc[order])
    splits = np.array_split(np.arange(len(order)), n_splits)
    oof = np.full(len(order), np.nan)
    for i in range(1, n_splits):
        tr_idx = np.concatenate(splits[:i])
        va_idx = splits[i]
        m = fit_single(model_type, X_s[tr_idx], y_s[tr_idx], w_s[tr_idx])
        oof[va_idx] = m.predict_proba(X_s[va_idx])[:, 1]
    # undo sort
    out = np.full(len(order), np.nan)
    out[order] = oof
    return out


def run_variant(variant, df, feats, fold, odds_map):
    train_end, val_end = fold["train_end"], fold["val_end"]
    tr = df[df["event_date"] < train_end].copy()
    va = df[(df["event_date"] >= train_end) & (df["event_date"] < val_end)].copy()

    X_tr, y_tr = tr[feats].values, tr[TARGET].values
    X_va, y_va = va[feats].values, va[TARGET].values
    w_tr = recency_weights(tr["event_date"])

    # 80/20 split for per-fold calibration
    cutoff = tr["event_date"].sort_values().iloc[int(len(tr) * 0.8)]
    fit_m = tr["event_date"] < cutoff
    cal_m = tr["event_date"] >= cutoff
    X_fit, y_fit, w_fit = X_tr[fit_m], y_tr[fit_m], w_tr[fit_m]
    X_cal, y_cal = X_tr[cal_m], y_tr[cal_m]

    def base_preds_80(model_type):
        m = fit_single(model_type, X_fit, y_fit, w_fit)
        return m, m.predict_proba(X_cal)[:, 1], m.predict_proba(X_va)[:, 1]

    if variant == "baseline":
        m, raw_cal, raw_va = base_preds_80("xgboost")
        calib, _, _ = select_best_calibrator(raw_cal, y_cal)
        p_va = calib.predict(raw_va) if calib else raw_va

    elif variant == "ens_avg":
        preds_cal, preds_va = [], []
        for mt in ["xgboost", "lightgbm", "logistic"]:
            _, rc, rv = base_preds_80(mt)
            preds_cal.append(rc); preds_va.append(rv)
        raw_cal = np.mean(preds_cal, axis=0)
        raw_va = np.mean(preds_va, axis=0)
        calib, _, _ = select_best_calibrator(raw_cal, y_cal)
        p_va = calib.predict(raw_va) if calib else raw_va

    elif variant == "beta_cal":
        m, raw_cal, raw_va = base_preds_80("xgboost")
        calib = BetaCalibrator().fit(raw_cal, y_cal)
        p_va = calib.predict(raw_va)

    elif variant == "oof_cal":
        # Generate OOF preds on full train set, fit calibrator on OOF → more cal data
        oof = oof_predict("xgboost", X_tr, y_tr, tr["event_date"])
        mask = ~np.isnan(oof)
        # Pick best calibrator via ECE on OOF
        candidates = {
            "isotonic": IsotonicCalibrator(),
            "platt": PlattCalibrator(),
            "temperature": TemperatureScaler(),
            "beta": BetaCalibrator(),
        }
        best_c, best_e, best_name = None, compute_ece(y_tr[mask], oof[mask]), "none"
        for name, c in candidates.items():
            c.fit(oof[mask], y_tr[mask])
            e = compute_ece(y_tr[mask], c.predict(oof[mask]))
            if e < best_e:
                best_c, best_e, best_name = c, e, name
        # Refit xgb on full train
        m = fit_single("xgboost", X_tr, y_tr, w_tr)
        raw_va = m.predict_proba(X_va)[:, 1]
        p_va = best_c.predict(raw_va) if best_c else raw_va

    elif variant == "combo":
        # Ensemble + OOF calibrator
        oofs = []
        for mt in ["xgboost", "lightgbm", "logistic"]:
            oofs.append(oof_predict(mt, X_tr, y_tr, tr["event_date"]))
        oof_ens = np.mean(oofs, axis=0)
        mask = ~np.isnan(oof_ens)
        candidates = {
            "isotonic": IsotonicCalibrator(),
            "platt": PlattCalibrator(),
            "temperature": TemperatureScaler(),
            "beta": BetaCalibrator(),
        }
        best_c, best_e = None, compute_ece(y_tr[mask], oof_ens[mask])
        for name, c in candidates.items():
            c.fit(oof_ens[mask], y_tr[mask])
            e = compute_ece(y_tr[mask], c.predict(oof_ens[mask]))
            if e < best_e:
                best_c, best_e = c, e
        raw_vas = []
        for mt in ["xgboost", "lightgbm", "logistic"]:
            m = fit_single(mt, X_tr, y_tr, w_tr)
            raw_vas.append(m.predict_proba(X_va)[:, 1])
        raw_va = np.mean(raw_vas, axis=0)
        p_va = best_c.predict(raw_va) if best_c else raw_va
    else:
        raise ValueError(variant)

    imp = np.array([odds_map[fid]["over_implied"] if fid in odds_map else np.nan
                    for fid in va["fight_id"].values])
    bt = backtest(y_va, p_va, imp)
    return dict(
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

    variants = ["baseline", "ens_avg", "beta_cal", "oof_cal", "combo"]
    summary = {}

    for v in variants:
        print(f"\n===== {v} =====")
        rows = []
        for fold in config.CV_FOLDS:
            r = run_variant(v, df, feats, fold, odds_map)
            rows.append(r)
            print(f"  {fold['train_end']}→{fold['val_end']}  "
                  f"AUC={r['auc']:.3f}  Brier={r['brier']:.4f}  ECE={r['ece']:.4f}  "
                  f"bets={r['bets']:3d}  wr={r['wr']:5.1f}%  ROI={r['roi']:+6.2f}%  "
                  f"PnL=${r['pnl']:+,.0f}")
        tot_bets = sum(r["bets"] for r in rows)
        tot_wins = sum(r["wins"] for r in rows)
        tot_wag = sum(r["wagered"] for r in rows)
        tot_pnl = sum(r["pnl"] for r in rows)
        summary[v] = dict(
            bets=tot_bets, wins=tot_wins,
            wr=tot_wins / tot_bets * 100 if tot_bets else 0,
            roi=tot_pnl / tot_wag * 100 if tot_wag else 0,
            pnl=tot_pnl,
            auc=np.nanmean([r["auc"] for r in rows]),
            brier=np.mean([r["brier"] for r in rows]),
            ece=np.mean([r["ece"] for r in rows]),
        )
        s = summary[v]
        print(f"  AGG: bets={s['bets']}  wr={s['wr']:.1f}%  ROI={s['roi']:+.2f}%  "
              f"PnL=${s['pnl']:+,.0f}  AUC={s['auc']:.3f}  Brier={s['brier']:.4f}  ECE={s['ece']:.4f}")

    print("\n=== FINAL COMPARISON (aggregated over all folds) ===")
    df_s = pd.DataFrame(summary).T[["bets", "wr", "roi", "pnl", "auc", "brier", "ece"]]
    df_s = df_s.round({"wr": 1, "roi": 2, "pnl": 0, "auc": 3, "brier": 4, "ece": 4})
    print(df_s.to_string())
    base_roi = summary["baseline"]["roi"]
    print(f"\nBaseline ROI = {base_roi:+.2f}%")
    for v in variants[1:]:
        delta = summary[v]["roi"] - base_roi
        print(f"  {v:10s}  ROI={summary[v]['roi']:+.2f}%  (Δ vs baseline: {delta:+.2f}pp)")


if __name__ == "__main__":
    main()
