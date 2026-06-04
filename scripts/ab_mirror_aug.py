"""A/B: training with mirror-orientation augmentation.

For every training row (favorite vs underdog, fav_won), also include the
swapped-orientation row (underdog vs favorite, 1-fav_won). Doubles
effective training data; symmetric features (diffs) auto-negate.

Production preset features and how they swap:
    p_fav_no_vig                 → 1 − p_fav_no_vig
    age_diff                     → −age_diff
    age_above_inflection_diff    → −age_above_inflection_diff
    recent_ko_loss_flag_fav      ↔ recent_ko_loss_flag_dog
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from moneyline.features.builder import build_moneyline_feature_matrix
from moneyline.walk_forward import quarterly_windows, _default_lightgbm_factory
from models.calibration import compute_ece, select_best_calibrator
from moneyline.segments import weight_class_group
from predict.kelly import american_to_decimal


SWAP_PAIRS = [
    ("recent_ko_loss_flag_fav", "recent_ko_loss_flag_dog"),
]
NEGATE_COLS = ["age_diff", "age_above_inflection_diff"]


def mirror_augment(train_df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Return train_df concatenated with its mirror-orientation twin.

    The mirror row has flipped target, flipped market prob, negated diff
    features, and swapped fav/dog side-specific features.
    """
    mirror = train_df.copy()
    mirror["favorite_won"] = 1 - mirror["favorite_won"]
    if "p_fav_no_vig" in feature_cols:
        mirror["p_fav_no_vig"] = 1 - mirror["p_fav_no_vig"]
    for c in NEGATE_COLS:
        if c in feature_cols and c in mirror.columns:
            mirror[c] = -mirror[c]
    for a, b in SWAP_PAIRS:
        if a in feature_cols and b in feature_cols and a in mirror.columns and b in mirror.columns:
            mirror[a], mirror[b] = mirror[b].copy(), mirror[a].copy()
    return pd.concat([train_df, mirror], ignore_index=True)


def _bootstrap_ci(returns: np.ndarray, n: int = 5000) -> tuple[float, float]:
    if len(returns) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(returns), size=(n, len(returns)))
    means = returns[idx].mean(axis=1) * 100
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def run_backtest_mirror(bundle, *, mirror=False, edge_threshold=0.10,
                       edge_cap=0.80, min_priors=3,
                       excluded_groups=("heavy", "womens"),
                       seed=42):
    df = bundle.df.copy()
    df["event_date"] = df["event_date"].astype(str)
    df = df.dropna(subset=["favorite_won"]).copy()
    df["favorite_won"] = df["favorite_won"].astype(int)
    feature_cols = bundle.cols["fundamentals"]

    factory = _default_lightgbm_factory()
    if seed != 42:
        from lightgbm import LGBMClassifier
        def factory():
            return LGBMClassifier(
                n_estimators=400, max_depth=4, learning_rate=0.03,
                num_leaves=15, min_child_samples=30, subsample=0.8,
                colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=1.0,
                objective="binary", metric="binary_logloss",
                random_state=int(seed), verbose=-1,
            )

    bankroll = 10_000.0
    peak = bankroll
    max_dd = 0.0
    n_bets = wins = 0
    wagered = pnl = 0.0
    all_returns = []
    pairs_brier = []
    pairs_gap_rec = []

    for label, w_start, w_end in quarterly_windows("2022-01-01"):
        train_df = df[df["event_date"] < w_start].copy()
        val_df = df[(df["event_date"] >= w_start) & (df["event_date"] < w_end)]
        if len(train_df) < 200 or len(val_df) < 5:
            continue

        if mirror:
            train_df = mirror_augment(train_df, feature_cols)

        X_tr = train_df[feature_cols].to_numpy(dtype=float)
        y_tr = train_df["favorite_won"].to_numpy(dtype=int)
        X_va = val_df[feature_cols].to_numpy(dtype=float)
        y_va = val_df["favorite_won"].to_numpy(dtype=int)
        p_close = val_df["p_fav_no_vig"].to_numpy(dtype=float)

        # Simple split-cal (mirror complicates OOF order)
        n_tr = len(train_df)
        cut = int(0.8 * n_tr)
        m = factory()
        m.fit(X_tr[:cut], y_tr[:cut])
        cal_proba = m.predict_proba(X_tr[cut:])[:, 1]
        cal, _, _ = select_best_calibrator(cal_proba, y_tr[cut:])
        m_full = factory()
        m_full.fit(X_tr, y_tr)
        p_va = m_full.predict_proba(X_va)[:, 1]
        if cal is not None:
            p_va = cal.predict(p_va)
        p_va = np.clip(p_va, 1e-6, 1 - 1e-6)

        pairs_brier.append((len(y_va), float(brier_score_loss(y_va, p_va))))
        gaps_rec = []
        bets_in_window = 0

        for i in range(len(y_va)):
            row = val_df.iloc[i]
            if weight_class_group(row.get("weight_class")) in excluded_groups:
                continue
            if min_priors > 0:
                fc_fav = row.get("fights_count_fav")
                fc_dog = row.get("fights_count_dog")
                if (
                    pd.isna(fc_fav) or pd.isna(fc_dog)
                    or int(fc_fav) < min_priors or int(fc_dog) < min_priors
                ):
                    continue

            p_model_fav = float(p_va[i])
            p_close_fav = float(p_close[i])
            edge_fav = p_model_fav - p_close_fav
            edge_dog = (1 - p_model_fav) - (1 - p_close_fav)
            side = None
            if edge_fav > edge_threshold and edge_fav >= edge_dog:
                side = "FAV"; p_side = p_model_fav
                close_p = p_close_fav; odds = int(row["favorite_odds"])
            elif edge_dog > edge_threshold and edge_dog > edge_fav:
                side = "DOG"; p_side = 1 - p_model_fav
                close_p = 1 - p_close_fav; odds = int(row["underdog_odds"])
            if side is None or p_side > edge_cap:
                continue

            dec = american_to_decimal(odds)
            b_profit = dec - 1.0
            f_kelly = max(0.0, (p_side * b_profit - (1 - p_side)) / b_profit) if b_profit > 0 else 0.0
            wager = min(bankroll * (1/6) * f_kelly, bankroll * 0.05)
            if wager < 1.0:
                continue
            won = (y_va[i] == 1 and side == "FAV") or (y_va[i] == 0 and side == "DOG")
            n_bets += 1
            bets_in_window += 1
            wagered += wager
            if won:
                payoff = wager * b_profit
                bankroll += payoff
                wins += 1
                all_returns.append(b_profit)
                pnl += payoff
            else:
                bankroll -= wager
                all_returns.append(-1.0)
                pnl += -wager
            peak = max(peak, bankroll)
            max_dd = max(max_dd, (peak - bankroll) / peak)
            gaps_rec.append(p_side - close_p)
        if gaps_rec:
            pairs_gap_rec.append((bets_in_window, float(np.mean(gaps_rec))))

    arr = np.asarray(all_returns)
    lo, hi = _bootstrap_ci(arr)

    def wavg(p):
        ws = sum(n for n, _ in p)
        return sum(n * v for n, v in p) / ws if ws else None

    return {
        "mirror": bool(mirror),
        "seed": seed,
        "n_bets": int(n_bets),
        "wins": int(wins),
        "wagered": float(wagered),
        "pnl": float(pnl),
        "roi_pct": float((pnl / wagered * 100) if wagered else 0),
        "roi_ci95_pct": [lo, hi],
        "max_drawdown_pct": float(max_dd * 100),
        "brier": wavg(pairs_brier),
        "gap_rec_mean": wavg(pairs_gap_rec),
    }


def main():
    bundle = build_moneyline_feature_matrix()
    print(f"\n--- Mirror augmentation A/B (seed sweep) ---")
    print(f"{'config':>10s}  {'seed':>5s}  {'n':>4s}  {'ROI%':>7s}  {'PnL':>9s}  "
          f"{'Brier':>6s}  {'gap_rec':>7s}  {'CI lo':>7s}  {'CI hi':>7s}  {'maxDD':>5s}")
    print("-" * 100)
    results = []
    for mirror in (False, True):
        for seed in (17, 42, 101, 314, 2718):
            r = run_backtest_mirror(bundle, mirror=mirror, seed=seed)
            results.append(r)
            print(f"{'MIRROR' if mirror else 'plain':>10s}  {seed:>5d}  "
                  f"{r['n_bets']:>4d}  {r['roi_pct']:+6.2f}%  ${r['pnl']:>+8.0f}  "
                  f"{r['brier']:.4f}  {r['gap_rec_mean']:+.4f}  "
                  f"{r['roi_ci95_pct'][0]:+6.2f}  {r['roi_ci95_pct'][1]:+6.2f}  "
                  f"{r['max_drawdown_pct']:5.1f}")
    with open("data/moneyline_ab_mirror.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print("\nsaved → data/moneyline_ab_mirror.json")
    # Aggregate
    plain = [r for r in results if not r["mirror"]]
    mirr = [r for r in results if r["mirror"]]
    import numpy as np
    print(f"\nplain  mean ROI: {np.mean([r['roi_pct'] for r in plain]):+.2f}%, "
          f"PnL ${np.mean([r['pnl'] for r in plain]):+,.0f}, "
          f"pos {sum(1 for r in plain if r['roi_pct']>0)}/5")
    print(f"mirror mean ROI: {np.mean([r['roi_pct'] for r in mirr]):+.2f}%, "
          f"PnL ${np.mean([r['pnl'] for r in mirr]):+,.0f}, "
          f"pos {sum(1 for r in mirr if r['roi_pct']>0)}/5")


if __name__ == "__main__":
    main()
