"""Phase 0 diagnostics for the moneyline-model improvement plan.

Two checks, both runnable against existing data:

  0a. Bagging diversity audit. moneyline.ensemble.BaggedLightGBM varies
      only random_state across members and relies on `subsample=0.8` for
      row diversity -- but LightGBM ignores `subsample` unless
      `subsample_freq > 0`. So the bag is far less diverse than intended.
      We measure the per-row ensemble std on one WF window with the
      current spec vs. a fixed spec (subsample_freq=1).

  0b. Paired significance test: does the `fundamentals` preset actually
      beat `market`-only on walk-forward Brier? We pair per-quarter
      Brier and run a weighted paired t-test + a sign test, so the
      "fundamentals beat the market" claim gets an explicit z / p.

Usage: python -m scripts.phase0_diagnostics
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy import stats
from sklearn.metrics import brier_score_loss

from moneyline.features.builder import build_moneyline_feature_matrix
from moneyline.walk_forward import run_walk_forward, quarterly_windows


def _lgbm(seed: int, subsample_freq: int = 0) -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=400, max_depth=4, learning_rate=0.03, num_leaves=15,
        min_child_samples=30, subsample=0.8, subsample_freq=subsample_freq,
        colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=1.0,
        objective="binary", metric="binary_logloss",
        random_state=seed, verbose=-1,
    )


def check_0a_bagging(bundle) -> None:
    print("=" * 70)
    print("0a. BAGGING DIVERSITY AUDIT")
    print("=" * 70)
    df = bundle.df.copy()
    df["event_date"] = df["event_date"].astype(str)
    df = df.dropna(subset=["favorite_won"]).copy()
    df["favorite_won"] = df["favorite_won"].astype(int)
    cols = bundle.cols["fundamentals"]

    # One representative window: train pre-2025, predict 2025-Q1.
    tr = df[df["event_date"] < "2025-01-01"]
    va = df[(df["event_date"] >= "2025-01-01") & (df["event_date"] < "2025-04-01")]
    X_tr = tr[cols].to_numpy(float)
    y_tr = tr["favorite_won"].to_numpy(int)
    X_va = va[cols].to_numpy(float)
    print(f"train n={len(tr)}  val n={len(va)}  features={len(cols)}")

    for label, freq in (("current spec (subsample_freq=0)", 0),
                         ("fixed (subsample_freq=1)", 1)):
        members = []
        for i in range(30):
            m = _lgbm(1000 + i, subsample_freq=freq)
            m.fit(X_tr, y_tr)
            members.append(m.predict_proba(X_va)[:, 1])
        stack = np.stack(members, axis=0)          # (30, n_val)
        std_per_row = stack.std(axis=0)
        print(f"\n  {label}")
        print(f"    per-row ensemble std: mean={std_per_row.mean():.4f}  "
              f"max={std_per_row.max():.4f}  "
              f"p95={np.quantile(std_per_row, 0.95):.4f}")
        print(f"    rows with std>0.05: {(std_per_row > 0.05).sum()}/{len(std_per_row)}")
    print("\n  -> If 'current spec' max std < 0.05, the selective-prediction")
    print("     thresholds in ab_bagged_ensemble.py can never fire (n_skipped=0),")
    print("     which is exactly what data/moneyline_ab_bagged.json shows.")


def check_0b_significance(bundle) -> None:
    print("\n" + "=" * 70)
    print("0b. PAIRED SIGNIFICANCE: fundamentals vs market-only (WF Brier)")
    print("=" * 70)
    rows_mkt = run_walk_forward(bundle.df, bundle.cols["market"], start="2022-01-01")
    rows_fun = run_walk_forward(bundle.df, bundle.cols["fundamentals"], start="2022-01-01")

    by_label_mkt = {r.label: r for r in rows_mkt}
    by_label_fun = {r.label: r for r in rows_fun}
    common = [lbl for lbl in by_label_mkt if lbl in by_label_fun]

    print(f"\n  {'quarter':9s}  {'n_val':>6s}  {'mkt Brier':>10s}  "
          f"{'fund Brier':>11s}  {'delta':>9s}")
    deltas, weights = [], []
    for lbl in sorted(common):
        m, f = by_label_mkt[lbl], by_label_fun[lbl]
        d = m.brier - f.brier          # positive = fundamentals better
        deltas.append(d)
        weights.append(f.n_val)
        print(f"  {lbl:9s}  {f.n_val:>6d}  {m.brier:>10.4f}  "
              f"{f.brier:>11.4f}  {d:>+9.4f}")

    deltas = np.array(deltas)
    weights = np.array(weights, float)
    n = len(deltas)
    wmean = float(np.average(deltas, weights=weights))
    # Unweighted paired t-test across quarters.
    t_stat, t_p = stats.ttest_1samp(deltas, 0.0)
    # Sign test: how many quarters did fundamentals win.
    n_win = int((deltas > 0).sum())
    sign_p = stats.binomtest(n_win, n, 0.5).pvalue

    print(f"\n  quarters compared:        {n}")
    print(f"  fundamentals won:         {n_win}/{n} quarters")
    print(f"  weighted mean dBrier:     {wmean:+.5f}  (positive = fund better)")
    print(f"  unweighted mean dBrier:   {deltas.mean():+.5f}")
    print(f"  paired t-test:            t={t_stat:+.3f}  p={t_p:.4f}")
    print(f"  sign test:                p={sign_p:.4f}")
    verdict = ("FUNDAMENTALS BEAT MARKET (significant)" if t_p < 0.05 and wmean > 0
               else "NOT SIGNIFICANT -- fundamentals add no measurable edge "
                    "over the closing line")
    print(f"\n  VERDICT: {verdict}")


def main() -> None:
    print("Building moneyline feature matrix ...")
    bundle = build_moneyline_feature_matrix()
    print(f"feature frame n={len(bundle.df)}\n")
    check_0a_bagging(bundle)
    check_0b_significance(bundle)


if __name__ == "__main__":
    main()
