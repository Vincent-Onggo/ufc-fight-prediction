"""Go/no-go test: can a moneyline-style totals model beat the totals market?

This is the over/under analog of the moneyline Phase 0b diagnostic
(`data/model_improvement_plan.md`). Before committing to a full rebuild of
the over/under head in the `moneyline/` pipeline style, answer one question:

    Does a walk-forward, market-anchored, OOF-calibrated fundamentals model
    beat the closing totals line (market_p_over_2_5) on PAIRED per-quarter
    Brier, robustly across seeds?

Method (mirrors moneyline Phase 0b exactly):
  * Restrict to fights that have a closing over/under 2.5 no-vig prob, so the
    model and the market-only baseline are judged on identical fights.
  * Model: LightGBM on the full leakage-free feature set (which already
    INCLUDES the market over-probs as anchors, just like the moneyline model
    includes p_fav_no_vig), walk-forward quarterly, OOF cross-fit calibrated.
    Reuses `moneyline.walk_forward.run_walk_forward` unchanged.
  * Baseline: market_p_over_2_5 verbatim, scored on the exact same val rows
    each window (aligned by fight_id from the WindowResult).
  * Paired per-quarter Brier (market - model); positive => model better.
    Weighted mean delta, paired t-test, sign test. Repeated over 5 seeds.

Decision gate (same discipline as every prior A/B):
  GREEN  -> model significantly beats the close (paired t p<0.05 AND >=4/5
            seeds positive mean delta) -> full rebuild is warranted.
  RED    -> within noise (mirrors the moneyline outcome t=1.76 p=0.099) ->
            no edge against the closing line; a rebuild would need opening
            totals lines first.

Usage:
    .venv/bin/python -m scripts.totals_go_nogo
    .venv/bin/python -m scripts.totals_go_nogo --line 2.5 --save data/totals_go_nogo.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import brier_score_loss

from features.engineer import FEATURE_CACHE_PATH, get_feature_columns
from moneyline.walk_forward import run_walk_forward

SEEDS = [42, 17, 101, 314, 2718]
EDGE_GATE = 0.08  # for the secondary betting sketch only


def _factory_for_seed(seed: int):
    """LightGBM factory matching the moneyline default, seeded."""
    from lightgbm import LGBMClassifier

    def factory():
        return LGBMClassifier(
            n_estimators=400,
            max_depth=4,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=30,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=0.1,
            reg_lambda=1.0,
            objective="binary",
            metric="binary_logloss",
            random_state=seed,
            verbose=-1,
        )

    return factory


def build_totals_frame(line: str) -> tuple[pd.DataFrame, str, str, list[str]]:
    """Load the feature matrix restricted to fights with a closing total.

    Returns (df, target_col, market_col, feature_cols). The frame is filtered
    so model and market are judged on identical fights (both train and val).
    """
    tag = line.replace(".", "_")  # 2.5 -> 2_5
    target_col = f"over_{tag}_rounds"
    market_col = f"market_p_over_{tag}"

    df = pd.read_parquet(FEATURE_CACHE_PATH)
    if market_col not in df.columns or target_col not in df.columns:
        raise SystemExit(f"missing {market_col!r} or {target_col!r} in feature matrix")

    feature_cols = get_feature_columns(df)
    # scheduled_rounds is known pre-fight and is the key 3R-vs-5R signal the
    # over/under head leans on; include it if get_feature_columns omitted it.
    if "scheduled_rounds" in df.columns and "scheduled_rounds" not in feature_cols:
        feature_cols = feature_cols + ["scheduled_rounds"]
    # The market anchor must be present in the feature set (it is, via
    # get_feature_columns); assert so the test can't silently become a
    # fundamentals-only run.
    assert market_col in feature_cols, f"{market_col} should be a model feature (the anchor)"

    df = df[df[market_col].notna() & df[target_col].notna()].copy()
    df["event_date"] = df["event_date"].astype(str)
    return df, target_col, market_col, feature_cols


@dataclass
class SeedResult:
    seed: int
    n_quarters: int
    n_val_total: int
    model_brier: float       # size-weighted
    market_brier: float      # size-weighted
    mean_delta: float        # market - model, quarter-size-weighted
    t_stat: float
    p_value: float           # paired t, two-sided
    sign_wins: int           # quarters where model beat market
    sign_p: float            # two-sided binomial
    # secondary betting sketch at the 0.08 edge gate
    n_bets: int
    bet_hit_rate: float
    market_hit_rate_on_bets: float


def run_one_seed(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    market_col: str,
    seed: int,
) -> SeedResult:
    results = run_walk_forward(
        df,
        feature_cols,
        factory=_factory_for_seed(seed),
        target_col=target_col,
        date_col="event_date",
        start="2021-01-01",
    )

    market_by_id = df.set_index("fight_id")[market_col]

    q_model_brier: list[tuple[int, float]] = []
    q_market_brier: list[tuple[int, float]] = []
    deltas: list[float] = []     # per-quarter (market - model) brier
    weights: list[int] = []
    # accumulators for the betting sketch
    bet_hits = bet_n = 0
    bet_market_hits = 0

    for r in results:
        y = np.asarray(r.y_true, dtype=int)
        p_model = np.clip(np.asarray(r.p_pred, dtype=float), 1e-6, 1 - 1e-6)
        p_mkt = np.clip(
            market_by_id.reindex(r.fight_ids).to_numpy(dtype=float), 1e-6, 1 - 1e-6
        )
        if np.isnan(p_mkt).any():  # alignment guard
            keep = ~np.isnan(p_mkt)
            y, p_model, p_mkt = y[keep], p_model[keep], p_mkt[keep]
        if len(y) < 5:
            continue

        bm = brier_score_loss(y, p_model)
        bk = brier_score_loss(y, p_mkt)
        q_model_brier.append((len(y), bm))
        q_market_brier.append((len(y), bk))
        deltas.append(bk - bm)
        weights.append(len(y))

        # betting sketch: bet the side where the model disagrees with the
        # market by > gate. y=1 means "over" hit.
        edge_over = p_model - p_mkt
        for i in range(len(y)):
            if abs(edge_over[i]) > EDGE_GATE:
                bet_n += 1
                bet_on_over = edge_over[i] > 0
                hit = (y[i] == 1) if bet_on_over else (y[i] == 0)
                bet_hits += int(hit)
                # what the market-side pick would have hit
                mkt_over = p_mkt[i] >= 0.5
                bet_market_hits += int((y[i] == 1) if mkt_over else (y[i] == 0))

    deltas_arr = np.asarray(deltas, dtype=float)
    weights_arr = np.asarray(weights, dtype=float)

    def wavg(pairs):
        ws = sum(n for n, _ in pairs)
        return sum(n * v for n, v in pairs) / ws if ws else float("nan")

    mean_delta = float(np.average(deltas_arr, weights=weights_arr)) if len(deltas_arr) else float("nan")
    if len(deltas_arr) > 1 and deltas_arr.std() > 0:
        t_stat, p_value = stats.ttest_1samp(deltas_arr, 0.0)
    else:
        t_stat, p_value = float("nan"), float("nan")
    sign_wins = int((deltas_arr > 0).sum())
    n_q = len(deltas_arr)
    sign_p = float(stats.binomtest(sign_wins, n_q, 0.5).pvalue) if n_q else float("nan")

    return SeedResult(
        seed=seed,
        n_quarters=n_q,
        n_val_total=int(weights_arr.sum()),
        model_brier=wavg(q_model_brier),
        market_brier=wavg(q_market_brier),
        mean_delta=mean_delta,
        t_stat=float(t_stat),
        p_value=float(p_value),
        sign_wins=sign_wins,
        sign_p=sign_p,
        n_bets=bet_n,
        bet_hit_rate=(bet_hits / bet_n) if bet_n else float("nan"),
        market_hit_rate_on_bets=(bet_market_hits / bet_n) if bet_n else float("nan"),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--line", default="2.5", help="over/under line (default 2.5)")
    ap.add_argument("--save", default="data/totals_go_nogo.json")
    args = ap.parse_args()

    df, target_col, market_col, feature_cols = build_totals_frame(args.line)
    print(f"Totals go/no-go  |  line={args.line}  target={target_col}  anchor={market_col}")
    print(f"fights with closing total: {len(df)}   features: {len(feature_cols)} (incl. market anchors)")
    print(f"base over-rate: {df[target_col].mean():.3f}\n")

    seed_results = [run_one_seed(df, feature_cols, target_col, market_col, s) for s in SEEDS]

    print(f"{'seed':>5} {'quarters':>8} {'n_val':>6} {'mkt_brier':>10} {'mdl_brier':>10} "
          f"{'Δbrier':>9} {'t':>6} {'p':>7} {'sign':>6} {'bets':>5} {'hit%':>6} {'mkt%':>6}")
    for r in seed_results:
        print(f"{r.seed:>5} {r.n_quarters:>8} {r.n_val_total:>6} {r.market_brier:>10.4f} "
              f"{r.model_brier:>10.4f} {r.mean_delta:>+9.4f} {r.t_stat:>6.2f} {r.p_value:>7.3f} "
              f"{r.sign_wins:>3}/{r.n_quarters:<2} {r.n_bets:>5} "
              f"{100*r.bet_hit_rate:>5.1f} {100*r.market_hit_rate_on_bets:>5.1f}")

    deltas = np.array([r.mean_delta for r in seed_results])
    pvals = np.array([r.p_value for r in seed_results])
    seeds_positive = int((deltas > 0).sum())
    seeds_sig = int(((deltas > 0) & (pvals < 0.05)).sum())
    median_p = float(np.nanmedian(pvals))

    print(f"\nAcross {len(SEEDS)} seeds: {seeds_positive}/{len(SEEDS)} positive ΔBrier, "
          f"{seeds_sig}/{len(SEEDS)} positive & p<0.05, median p={median_p:.3f}, "
          f"mean ΔBrier={deltas.mean():+.4f}")

    green = seeds_positive >= 4 and seeds_sig >= 3
    verdict = "GREEN - model beats the close; full rebuild warranted" if green else (
        "RED - within noise vs the close; needs opening totals lines before a rebuild")
    print(f"\nVERDICT: {verdict}")

    out = {
        "line": args.line,
        "target_col": target_col,
        "market_col": market_col,
        "n_fights": int(len(df)),
        "base_over_rate": float(df[target_col].mean()),
        "edge_gate_for_sketch": EDGE_GATE,
        "seeds": [r.__dict__ for r in seed_results],
        "summary": {
            "seeds_positive_delta": seeds_positive,
            "seeds_positive_and_significant": seeds_sig,
            "median_p_value": median_p,
            "mean_delta_brier": float(deltas.mean()),
            "green": green,
            "verdict": verdict,
        },
    }
    with open(args.save, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {args.save}")


if __name__ == "__main__":
    main()
