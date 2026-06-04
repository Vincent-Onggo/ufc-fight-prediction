"""Sweep SAMPLE_WEIGHT_HALF_LIFE_YEARS and pick the most profitable value.

For each half-life, retrain the O/U 2.5 xgboost model and backtest on the
test split using real sportsbook odds at edge_threshold=0.05 (6th-Kelly).
"""
import sys
import re
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, ".")

import config
from features.engineer import (
    build_feature_matrix,
    get_feature_columns,
    impute_with_weight_class_averages,
    split_by_date,
)
from models.train_over_under import (
    compute_sample_weights,
    _create_model,
    _default_params,
    CalibratedModel,
)
from models.calibration import select_best_calibrator
from database.db import get_connection, get_odds_map


TARGET = "over_2_5_rounds"
MODEL_TYPE = "xgboost"
HALF_LIVES = [1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 25.0]
EDGE_THRESHOLDS = [0.03, 0.05, 0.08]
KELLY = config.KELLY_FRACTION
BANKROLL0 = 10000.0


def backtest(y_true, y_proba, imp, edge):
    bankroll = BANKROLL0
    bets = wins = 0
    wagered = 0.0
    for i in range(len(y_true)):
        p = y_proba[i]
        b = imp[i]
        if b is None or np.isnan(b):
            continue
        over_edge = p - b
        under_edge = (1 - p) - (1 - b)
        if over_edge > edge:
            dec = 1.0 / b if b > 0 else 2.0
            k = KELLY * max(0, over_edge / (dec - 1)) if dec > 1 else 0
            wager = bankroll * min(k, 0.10)
            if wager < 1.0:
                continue
            bets += 1
            wagered += wager
            if y_true[i] == 1:
                bankroll += wager * (dec - 1); wins += 1
            else:
                bankroll -= wager
        elif under_edge > edge:
            ub = 1 - b
            dec = 1.0 / ub if ub > 0 else 2.0
            k = KELLY * max(0, under_edge / (dec - 1)) if dec > 1 else 0
            wager = bankroll * min(k, 0.10)
            if wager < 1.0:
                continue
            bets += 1
            wagered += wager
            if y_true[i] == 0:
                bankroll += wager * (dec - 1); wins += 1
            else:
                bankroll -= wager
    roi = (bankroll - BANKROLL0) / wagered * 100 if wagered > 0 else 0.0
    wr = wins / bets * 100 if bets else 0.0
    return dict(bets=bets, wr=wr, roi=roi, profit=bankroll - BANKROLL0)


def main():
    print("Loading feature matrix...")
    df = build_feature_matrix()
    df = impute_with_weight_class_averages(df)
    df = df.dropna(subset=[TARGET])
    df[TARGET] = df[TARGET].astype(int)
    train_df, val_df, test_df = split_by_date(df)
    feats = get_feature_columns(df)
    X_tr, y_tr = train_df[feats].values, train_df[TARGET].values
    X_va, y_va = val_df[feats].values, val_df[TARGET].values
    X_te, y_te = test_df[feats].values, test_df[TARGET].values

    # Load real odds
    m = re.search(r"over_(\d+)_(\d+)_rounds", TARGET)
    line_type = f"over_under_{m.group(1)}.{m.group(2)}"
    conn = get_connection()
    odds_map = get_odds_map(conn, line_type)
    conn.close()
    imp = np.array(
        [odds_map[fid]["over_implied"] if fid in odds_map else np.nan
         for fid in test_df["fight_id"].values]
    )
    cov = np.sum(~np.isnan(imp))
    print(f"Odds coverage on test: {cov}/{len(imp)} ({cov/len(imp)*100:.0f}%)\n")

    params = _default_params(MODEL_TYPE)
    rows = []
    for hl in HALF_LIVES:
        dates = pd.to_datetime(train_df["event_date"])
        ref = dates.max()
        years_ago = (ref - dates).dt.total_seconds() / (365.25 * 86400)
        w = np.exp(-np.log(2) / hl * years_ago)

        base = _create_model(MODEL_TYPE, params)
        base.fit(X_tr, y_tr, sample_weight=w.values)

        raw_val = base.predict_proba(X_va)[:, 1]
        cal, _, _ = select_best_calibrator(raw_val, y_va)
        mdl = CalibratedModel(base, cal) if cal is not None else base
        p_te = mdl.predict_proba(X_te)[:, 1]

        from sklearn.metrics import roc_auc_score, brier_score_loss
        auc = roc_auc_score(y_te, p_te)
        br = brier_score_loss(y_te, p_te)

        row = {"half_life": hl, "auc": auc, "brier": br}
        for e in EDGE_THRESHOLDS:
            r = backtest(y_te, p_te, imp, e)
            row[f"bets@{e}"] = r["bets"]
            row[f"wr@{e}"] = r["wr"]
            row[f"roi@{e}"] = r["roi"]
            row[f"pnl@{e}"] = r["profit"]
        rows.append(row)
        print(f"hl={hl:>4.1f}  AUC={auc:.3f}  Brier={br:.4f}  " + "  ".join(
            f"e={e}: {row[f'bets@{e}']:3d} bets, wr={row[f'wr@{e}']:.1f}%, "
            f"ROI={row[f'roi@{e}']:+.2f}%, PnL=${row[f'pnl@{e}']:+,.0f}"
            for e in EDGE_THRESHOLDS
        ))

    out = pd.DataFrame(rows)
    print("\n=== SUMMARY ===")
    print(out.to_string(index=False))

    best_e = EDGE_THRESHOLDS[1]  # 0.05 (the production threshold)
    best_row = out.loc[out[f"roi@{best_e}"].idxmax()]
    print(f"\nMost profitable half-life at edge={best_e}: "
          f"{best_row['half_life']}y  "
          f"(ROI={best_row[f'roi@{best_e}']:+.2f}%, "
          f"PnL=${best_row[f'pnl@{best_e}']:+,.0f}, "
          f"bets={int(best_row[f'bets@{best_e}'])})")


if __name__ == "__main__":
    main()
