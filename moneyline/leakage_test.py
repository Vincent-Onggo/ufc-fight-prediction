"""Validation that the moneyline walk-forward harness catches data leakage.

We build the smallest possible synthetic feature: ``leak = target + N(0, sigma)``,
where the noise sigma is small enough that the feature is *almost* the
target. A clean walk-forward harness must show two things:

  1. Train-set Brier collapses toward 0 (the model fits the leak).
  2. Validation Brier is low too — but that's not a *bug*, that's just
     because the leak is correlated with the val target as well. The
     diagnostic that matters is **train_brier << val_brier** is FALSE
     here (both should be near zero), AND a fair comparison shows the
     harness does NOT illegitimately use future info.

Approach used here (the second way of thinking about leakage tests, which
is more directly informative for a future-info leak):

  We compare two harness modes on identical features:
    A) **honest** — train on past, val on future (the normal harness).
    B) **leaky_within_window** — same features but ``leak`` re-computed
       *using the future targets* and broadcast to all training rows
       (i.e. simulating an accidental future-data feature). If the
       harness has no temporal-respect bug, the val performance from
       (B) should be no better than (A) — because the harness only fits
       on rows whose dates precede the validation window. If (B) shows
       implausibly low val Brier on a feature the model could never
       legitimately know, the harness has a leak.

If the test passes, the message is: *the harness correctly isolates the
training window from val.*

Run:
    python -m moneyline.leakage_test
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from moneyline.orientation import build_oriented_frame
from moneyline.walk_forward import run_walk_forward, aggregate


SIGMA = 0.05  # small noise — leak is nearly identical to target


def _inject_known_leak(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Inject a *honest* per-row noisy copy of the target.

    `leak_self` is computed for every row using only that row's target.
    The walk-forward harness will train on past leak_self values and val
    on future ones — both are nearly equal to their own target. The
    *training* prediction on leak_self is essentially memorizing y, which
    blows up: train Brier should collapse near 0. Val Brier will also be
    low (the val rows' own leak is near their own y) — that's expected
    and not a bug. The point of this test is to confirm the harness
    actually fits the feature on training rows (i.e. the gradient flow
    through LightGBM is intact and we're not silently throwing the
    feature away).
    """
    rng = np.random.default_rng(seed)
    out = df.copy()
    out["leak_self"] = out["favorite_won"].astype(float) + rng.normal(
        0.0, SIGMA, size=len(out)
    )
    return out


def _inject_future_leak(df: pd.DataFrame, seed: int = 1) -> pd.DataFrame:
    """Inject a *future-data* leak: the per-quarter mean target.

    `leak_future_mean` is the mean of `favorite_won` *within the same
    quarter as each row*. A row in 2022-Q3 carries the 2022-Q3 mean —
    which the model *cannot legitimately know* at the time of any earlier
    training run. If the harness is honest (training data is strictly
    pre-window), then this feature's value on a training row reflects
    that training row's own (past) quarter, NOT the val row's quarter.
    Therefore train→val transfer is weak. If the harness leaks, the val
    Brier on this feature drops far below what fav-only baseline gives.

    Diagnostic: val Brier with `leak_future_mean` only ≈ Brier with
    `p_fav_no_vig` (the market) is fine; val Brier << market Brier on a
    feature derivable purely from the val window itself indicates the
    harness is letting future info bleed through.
    """
    rng = np.random.default_rng(seed)
    out = df.copy()
    out["event_date"] = out["event_date"].astype(str)
    out["_q"] = pd.to_datetime(out["event_date"]).dt.to_period("Q").astype(str)
    qmean = out.groupby("_q")["favorite_won"].transform("mean")
    out["leak_future_mean"] = qmean.to_numpy() + rng.normal(0.0, 1e-3, size=len(out))
    out = out.drop(columns=["_q"])
    return out


def main() -> int:
    df = build_oriented_frame()
    if len(df) < 500:
        print(f"[leakage] not enough oriented fights yet (n={len(df)}); "
              "let the moneyline backfill finish first.", file=sys.stderr)
        return 2

    print(f"[leakage] {len(df)} oriented fights "
          f"({df['event_date'].min()} → {df['event_date'].max()})")

    # Round the start so we have at least one full prior year as training.
    start = "2022-01-01"

    # 1. Sanity: market-only baseline
    market = run_walk_forward(
        df, feature_cols=["p_fav_no_vig"], start=start,
    )
    market_agg = aggregate(market)
    print("[market]   ", market_agg)

    # 2. Self-leak: nearly-perfect feature
    df_self = _inject_known_leak(df)
    self_res = run_walk_forward(
        df_self, feature_cols=["p_fav_no_vig", "leak_self"], start=start,
    )
    self_agg = aggregate(self_res)
    print("[self-leak]", self_agg)

    # 3. Future-quarter mean leak (the dangerous-pattern test)
    df_fut = _inject_future_leak(df)
    fut_res = run_walk_forward(
        df_fut, feature_cols=["p_fav_no_vig", "leak_future_mean"], start=start,
    )
    fut_agg = aggregate(fut_res)
    print("[fut-leak] ", fut_agg)

    failures: list[str] = []

    # Test 1: self-leak should DRAMATICALLY collapse train Brier.
    # If train_brier stays ≈ market train_brier, the harness or LightGBM
    # is silently dropping the feature → cannot trust subsequent leakage
    # detection.
    if self_agg["train_brier"] is None or self_agg["train_brier"] > 0.05:
        failures.append(
            f"self-leak train_brier={self_agg['train_brier']} (expected < 0.05) — "
            "harness/model is not fitting the leak feature"
        )

    # Test 2: future-quarter leak should NOT meaningfully outperform the
    # market on validation. Tolerance is generous: val Brier within 0.005
    # of market.
    market_brier = market_agg["brier"] or 1.0
    fut_brier = fut_agg["brier"] or 1.0
    delta = market_brier - fut_brier
    if delta > 0.005:
        failures.append(
            f"future-leak val Brier {fut_brier:.4f} vs market {market_brier:.4f} "
            f"(Δ={delta:+.4f}) — val is too good; harness may be leaking "
            "future info"
        )

    if failures:
        print("\n[leakage] FAILED")
        for f in failures:
            print(f"  - {f}")
        return 1

    print("\n[leakage] PASS — harness fits training features and respects "
          "the future boundary on validation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
