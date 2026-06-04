"""Ad-hoc eval: test-set metrics for every saved model."""
import sys, pickle, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '.')
import numpy as np, pandas as pd
from sklearn.metrics import (accuracy_score, roc_auc_score, brier_score_loss,
                              log_loss, mean_absolute_error, r2_score, mean_squared_error,
                              confusion_matrix)
from features.engineer import build_feature_matrix, impute_with_weight_class_averages, split_by_date
from models.train_decision import CalibratedModel
# decision_xgboost.pkl was pickled from __main__ scope
import __main__
__main__.CalibratedModel = CalibratedModel

df = build_feature_matrix()
df = impute_with_weight_class_averages(df)
train_df, val_df, test_df = split_by_date(df)


def load(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def cls_metrics(y, p):
    y = np.asarray(y); p = np.asarray(p)
    pred = (p >= 0.5).astype(int)
    return dict(n=len(y), base=float(y.mean()),
                acc=accuracy_score(y, pred), auc=roc_auc_score(y, p),
                brier=brier_score_loss(y, p), ll=log_loss(y, p, labels=[0, 1]))


def run_split(name, split_df):
    print(f'\n===================== {name.upper()} (n={len(split_df)}) =====================')

    print('\n[DURATION] (regression, seconds)')
    for mt in ['duration_xgboost', 'duration_lightgbm', 'duration_ridge']:
        saved = load(f'models/saved/{mt}.pkl')
        mdl, cols = saved['model'], saved['feature_cols']
        y = split_df['total_time_seconds'].values
        mask = ~pd.isna(y)
        X = split_df.loc[mask, cols].values
        y = y[mask]
        pred = mdl.predict(X)
        mae = mean_absolute_error(y, pred)
        print(f'  {mt:22s} n={len(y):4d}  MAE={mae:6.1f}s ({mae/60:.2f}min)  '
              f'RMSE={np.sqrt(mean_squared_error(y,pred)):6.1f}s  R2={r2_score(y,pred):+.3f}')

    print('\n[DECISION] (binary: goes_to_decision)')
    saved = load('models/saved/decision_xgboost.pkl')
    mdl, cols = saved['model'], saved['feature_cols']
    y = split_df['goes_to_decision'].values
    mask = ~pd.isna(y)
    X = split_df.loc[mask, cols].values
    y = y[mask].astype(int)
    if hasattr(mdl, 'predict_calibrated'):
        p = mdl.predict_calibrated(X)
    else:
        p = mdl.predict_proba(X)[:, 1]
    m = cls_metrics(y, p)
    print(f"  decision_xgboost       n={m['n']:4d}  acc={m['acc']:.3f}  "
          f"AUC={m['auc']:.3f}  Brier={m['brier']:.4f}  base={m['base']:.3f}")

    print('\n[ROUND] (6-class: R1..R5, Decision)')
    saved = load('models/saved/round_xgboost.pkl')
    mdl, cols, classes = saved['model'], saved['feature_cols'], saved['classes']
    fr = split_df['finish_round'].values
    gd = split_df['goes_to_decision'].values
    keep, labels = [], []
    for i in range(len(split_df)):
        if pd.notna(gd[i]) and gd[i] == 1:
            keep.append(i); labels.append('Decision')
        elif pd.notna(fr[i]):
            keep.append(i); labels.append(f'R{int(fr[i])}')
    keep = np.array(keep)
    X = split_df.iloc[keep][cols].values
    y = np.array([classes.index(lab) for lab in labels])
    pred = mdl.predict(X)
    print(f'  round_xgboost          n={len(y):4d}  acc={accuracy_score(y,pred):.3f}')
    cm = confusion_matrix(y, pred, labels=list(range(len(classes))))
    for i, cls in enumerate(classes):
        support = cm[i].sum(); correct = cm[i, i]
        rate = correct / support if support else 0
        print(f'    {cls:9s}: {correct:3d}/{support:3d} ({rate:.2f})')

    print('\n[OVER/UNDER] (binary per line)')
    ou = [
        ('over_under_over_1_5_rounds_xgboost.pkl', 'over_1_5_rounds', 'O/U 1.5  (xgb)'),
        ('over_under_over_2_5_rounds_xgboost.pkl', 'over_2_5_rounds', 'O/U 2.5  (xgb)'),
        ('over_under_over_2_5_rounds_lightgbm.pkl', 'over_2_5_rounds', 'O/U 2.5  (lgbm)'),
        ('over_under_over_2_5_rounds_logistic.pkl', 'over_2_5_rounds', 'O/U 2.5  (logistic)'),
        ('over_under_over_3_5_rounds_xgboost.pkl', 'over_3_5_rounds', 'O/U 3.5  (xgb)'),
        ('over_under_over_4_5_rounds_xgboost.pkl', 'over_4_5_rounds', 'O/U 4.5  (xgb)'),
    ]
    for fname, target, label in ou:
        saved = load(f'models/saved/{fname}')
        mdl, cols = saved['model'], saved['feature_cols']
        y = split_df[target].values
        mask = ~pd.isna(y)
        X = split_df.loc[mask, cols].values
        y = y[mask].astype(int)
        if hasattr(mdl, 'predict_calibrated'):
            p = mdl.predict_calibrated(X)
        elif hasattr(mdl, 'predict_proba'):
            p = mdl.predict_proba(X)[:, 1]
        else:
            p = mdl.predict(X)
        m = cls_metrics(y, p)
        print(f"  {label:22s} n={m['n']:4d}  acc={m['acc']:.3f}  "
              f"AUC={m['auc']:.3f}  Brier={m['brier']:.4f}  base={m['base']:.3f}")


run_split('val', val_df)
run_split('test', test_df)
