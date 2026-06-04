"""Walk-forward backtest for the moneyline model.

For each quarterly window:
    * Train calibrated model on every fight strictly before the window.
    * Predict every fight in the window; compute model_p_fav.
    * Pick a side per fight: bet favorite if (model_p_fav − no_vig_p_fav) > edge,
      else bet underdog if (model_p_dog − no_vig_p_dog) > edge.
    * Apply edge cap (refuse if model_p_side > EDGE_CAP, default 0.80) and
      1/6 Kelly sizing on a notional bankroll.
    * Track per-window n_bets, wins, ROI, model-vs-close gap (CLV proxy),
      and max drawdown. Bootstrap 95% CI on per-bet ROI.

CLV proxy used here (the same one the totals harness reports):
    gap_rec = mean over recommended bets of (model_p_side − close_no_vig_p_side)
A positive gap means our chosen side sat above where the closing line
priced it. Real CLV requires placement-time prices we don't have, so
this is the best available proxy on historical data.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, field, asdict
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

import config
from models.calibration import (
    compute_ece, cross_fit_oof_predictions, select_best_calibrator,
)
from moneyline.features.builder import build_moneyline_feature_matrix
from moneyline.walk_forward import (
    quarterly_windows, _default_lightgbm_factory, _fit_calibrated,
    _maybe_recency_weights,
)
from predict.kelly import american_to_decimal


def _no_vig_from_p(p_over: float) -> float:
    return float(np.clip(p_over, 1e-6, 1 - 1e-6))


@dataclass
class WindowBetResult:
    label: str
    start: str
    end: str
    n_train: int
    n_val: int
    base_rate: float | None = None
    brier: float | None = None
    ece: float | None = None
    n_bets: int = 0
    wins: int = 0
    wagered: float = 0.0
    pnl: float = 0.0
    bet_returns: list[float] = field(default_factory=list)
    gap_all: float | None = None  # model_p_fav − close_p_fav, full window
    gap_rec: float | None = None  # model_p_side − close_p_side, on bets only
    bets: list[dict] = field(default_factory=list)


def _fit_side_aware_calibrated(
    factory,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    train_dates,
    X_va: np.ndarray,
    *,
    split: float = 0.5,
    n_splits: int = 5,
) -> np.ndarray:
    """Fit two isotonic calibrators on disjoint raw-prob regions.

    Splits OOF raw predictions at `split` (default 0.5). Region <= split is
    where the model leans dog; region > split is where it leans fav. The
    global isotonic averages bias across both regions, which the cold
    stretch showed is masking dog-side overconfidence.
    """
    sample_weights = _maybe_recency_weights(train_dates)
    oof = cross_fit_oof_predictions(
        factory, X_tr, y_tr, train_dates,
        sample_weights=sample_weights, n_splits=n_splits,
    )
    mask = ~np.isnan(oof)
    oof_v = oof[mask]
    y_v = y_tr[mask]

    base = factory()
    if sample_weights is not None:
        base.fit(X_tr, y_tr, sample_weight=sample_weights)
    else:
        base.fit(X_tr, y_tr)
    raw_va = base.predict_proba(X_va)[:, 1]

    lo_mask = oof_v <= split
    hi_mask = ~lo_mask
    cal_lo = cal_hi = None
    if lo_mask.sum() >= 50 and len(np.unique(y_v[lo_mask])) > 1:
        cal_lo, _, _ = select_best_calibrator(oof_v[lo_mask], y_v[lo_mask])
    if hi_mask.sum() >= 50 and len(np.unique(y_v[hi_mask])) > 1:
        cal_hi, _, _ = select_best_calibrator(oof_v[hi_mask], y_v[hi_mask])

    out = raw_va.copy()
    lo_va = raw_va <= split
    hi_va = ~lo_va
    if cal_lo is not None and lo_va.any():
        out[lo_va] = cal_lo.predict(raw_va[lo_va])
    if cal_hi is not None and hi_va.any():
        out[hi_va] = cal_hi.predict(raw_va[hi_va])
    return out


def _bootstrap_ci(returns: np.ndarray, n: int = 5000) -> tuple[float, float]:
    if len(returns) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(returns), size=(n, len(returns)))
    means = returns[idx].mean(axis=1) * 100
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def run_backtest(
    bundle,
    *,
    preset: str = "fundamentals",
    start: str = "2022-01-01",
    end: str | None = None,
    edge_threshold: float = 0.10,  # Moneyline-tuned (see config.MONEYLINE_EDGE_THRESHOLD)
    edge_threshold_dog: float | None = None,  # None → use edge_threshold (no side-aware gate)
    kelly_fraction: float = 1 / 6,
    edge_cap: float = 0.80,
    min_priors: int | None = None,  # None → read config.MONEYLINE_MIN_PRIORS
    excluded_weight_groups: tuple[str, ...] | None = None,
    pickem_band: float | None = None,  # None → read config.MONEYLINE_PICKEM_BAND (parity with live)
    side_aware_cal: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the WF backtest for one feature preset and return aggregates."""
    df = bundle.df.copy()
    df["event_date"] = df["event_date"].astype(str)
    df = df.dropna(subset=["favorite_won"]).copy()
    df["favorite_won"] = df["favorite_won"].astype(int)

    feature_cols = bundle.cols[preset]
    if min_priors is None:
        min_priors = getattr(config, "MONEYLINE_MIN_PRIORS", 0)
    if excluded_weight_groups is None:
        excluded_weight_groups = tuple(
            getattr(config, "MONEYLINE_EXCLUDED_WEIGHT_GROUPS", ())
        )
    if pickem_band is None:
        pickem_band = getattr(config, "MONEYLINE_PICKEM_BAND", 0.0)
    if edge_threshold_dog is None:
        edge_threshold_dog = edge_threshold
    disable_dog = bool(getattr(config, "MONEYLINE_DISABLE_DOG_BETS", False))

    from moneyline.segments import weight_class_group

    factory = _default_lightgbm_factory()
    if seed != 42:
        # Re-bind the factory closure with a different seed so seed-robustness
        # checks can run.
        from lightgbm import LGBMClassifier

        def factory():
            return LGBMClassifier(
                n_estimators=400, max_depth=4, learning_rate=0.03,
                num_leaves=15, min_child_samples=30, subsample=0.8,
                colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=1.0,
                objective="binary", metric="binary_logloss",
                random_state=int(seed), verbose=-1,
            )

    results: list[WindowBetResult] = []
    bankroll_curve: list[float] = []
    bankroll = 10_000.0
    start_bankroll = bankroll
    peak = bankroll
    max_dd_pct = 0.0

    for label, w_start, w_end in quarterly_windows(start, end):
        train_df = df[df["event_date"] < w_start]
        val_df = df[(df["event_date"] >= w_start) & (df["event_date"] < w_end)]
        if len(train_df) < 200 or len(val_df) < 5:
            continue

        X_tr = train_df[feature_cols].to_numpy(dtype=float)
        y_tr = train_df["favorite_won"].to_numpy(dtype=int)
        X_va = val_df[feature_cols].to_numpy(dtype=float)
        y_va = val_df["favorite_won"].to_numpy(dtype=int)
        p_fav_close = val_df["p_fav_no_vig"].to_numpy(dtype=float)

        if side_aware_cal:
            p_va = _fit_side_aware_calibrated(
                factory, X_tr, y_tr, train_df["event_date"], X_va,
            )
        else:
            p_va, _p_tr = _fit_calibrated(
                factory, X_tr, y_tr, train_df["event_date"], X_va,
            )
        p_va = np.clip(p_va, 1e-6, 1 - 1e-6)

        win_res = WindowBetResult(
            label=label, start=w_start, end=w_end,
            n_train=len(train_df), n_val=len(val_df),
            base_rate=float(y_va.mean()),
            brier=float(brier_score_loss(y_va, p_va)),
            ece=float(compute_ece(y_va, p_va)),
        )

        # Iterate val rows in chronological order so bankroll evolves
        # like real betting.
        order = np.argsort(val_df["event_date"].to_numpy(kind="stable") if False else val_df["event_date"].values)
        gaps_all: list[float] = []
        gaps_rec: list[float] = []
        for i in order:
            p_model_fav = float(p_va[i])
            p_close_fav = float(p_fav_close[i])
            p_model_dog = 1 - p_model_fav
            p_close_dog = 1 - p_close_fav

            gaps_all.append(p_model_fav - p_close_fav)

            edge_fav = p_model_fav - p_close_fav
            edge_dog = p_model_dog - p_close_dog

            # Pickem gate: match the live scorer. Near-coinflip lines have
            # unstable fav/dog orientation and inflate dog miscalibration.
            if pickem_band > 0 and abs(p_close_fav - 0.5) < pickem_band:
                continue

            side = None
            if edge_fav > edge_threshold and edge_fav >= edge_dog:
                side = "FAV"
                p_side = p_model_fav
                close_p_side = p_close_fav
                odds = int(val_df.iloc[i]["favorite_odds"])
            elif (not disable_dog
                  and edge_dog > edge_threshold_dog
                  and edge_dog > edge_fav):
                side = "DOG"
                p_side = p_model_dog
                close_p_side = p_close_dog
                odds = int(val_df.iloc[i]["underdog_odds"])
            if side is None:
                continue

            # Weight-class guard: skip fight whose weight class lives in
            # an excluded segment. Default exclusion list:
            # heavy + women's (5-seed analysis showed both lose).
            if excluded_weight_groups:
                wc = val_df.iloc[i].get("weight_class")
                if weight_class_group(wc) in excluded_weight_groups:
                    continue

            # Low-prior guard: abstain if either side has too few priors.
            # Uses fights_count_fav / fights_count_dog from the
            # track_record join (see moneyline.features.track_record).
            if min_priors > 0:
                fc_fav = val_df.iloc[i].get("fights_count_fav")
                fc_dog = val_df.iloc[i].get("fights_count_dog")
                if (
                    fc_fav is None or fc_dog is None
                    or pd.isna(fc_fav) or pd.isna(fc_dog)
                    or int(fc_fav) < min_priors or int(fc_dog) < min_priors
                ):
                    continue

            # Edge cap: refuse heavy-confidence bets where the model is
            # systematically overconfident vs. the closing line.
            if p_side > edge_cap:
                continue

            dec = american_to_decimal(odds)
            b_profit = dec - 1.0
            f_kelly = max(0.0, (p_side * b_profit - (1 - p_side)) / b_profit) if b_profit > 0 else 0.0
            wager = min(bankroll * kelly_fraction * f_kelly, bankroll * 0.05)
            if wager < 1.0:
                continue

            actual_fav_won = int(y_va[i])
            won = (actual_fav_won == 1 and side == "FAV") or (actual_fav_won == 0 and side == "DOG")

            win_res.n_bets += 1
            win_res.wagered += wager
            if won:
                payoff = wager * b_profit
                bankroll += payoff
                win_res.wins += 1
                win_res.bet_returns.append(b_profit)
                win_res.pnl += payoff
            else:
                bankroll -= wager
                win_res.bet_returns.append(-1.0)
                win_res.pnl += -wager

            peak = max(peak, bankroll)
            max_dd_pct = max(max_dd_pct, (peak - bankroll) / peak)

            gap = p_side - close_p_side
            gaps_rec.append(gap)
            win_res.bets.append({
                "fight_id": str(val_df.iloc[i]["fight_id"]),
                "side": side,
                "model_p": float(p_side),
                "close_p": float(close_p_side),
                "edge": float(p_side - close_p_side),
                "odds": int(odds),
                "stake": float(wager),
                "won": int(won),
                "pnl": float(payoff if won else -wager),
            })

        if gaps_all:
            win_res.gap_all = float(np.mean(gaps_all))
        if gaps_rec:
            win_res.gap_rec = float(np.mean(gaps_rec))

        results.append(win_res)
        bankroll_curve.append(bankroll)

    total_bets = sum(r.n_bets for r in results)
    total_wager = sum(r.wagered for r in results)
    total_pnl = sum(r.pnl for r in results)
    all_returns = np.array(
        [r for w in results for r in w.bet_returns], dtype=float
    )
    roi = (total_pnl / total_wager * 100) if total_wager else 0.0
    lo, hi = _bootstrap_ci(all_returns)

    # Aggregate gap (CLV proxy on bets) — size-weighted by n_bets per window.
    gaps_rec_w = [(r.n_bets, r.gap_rec) for r in results if r.gap_rec is not None]
    gaps_all_w = [(r.n_val, r.gap_all) for r in results if r.gap_all is not None]
    def wavg(pairs):
        ws = sum(n for n, _ in pairs)
        return sum(n * v for n, v in pairs) / ws if ws else None

    return {
        "preset": preset,
        "seed": seed,
        "start": start,
        "end": end,
        "n_windows": len(results),
        "n_bets": total_bets,
        "wins": sum(r.wins for r in results),
        "wagered": float(total_wager),
        "pnl": float(total_pnl),
        "roi_pct": float(roi),
        "roi_ci95_pct": [lo, hi],
        "gap_rec_mean": wavg(gaps_rec_w),
        "gap_all_mean": wavg(gaps_all_w),
        "max_drawdown_pct": float(max_dd_pct * 100),
        "windows": [asdict(r) for r in results],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preset", default="fundamentals",
                    choices=("market", "fundamentals", "full", "kitchen_sink"))
    ap.add_argument("--start", default="2022-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--edge", type=float, default=0.10,
                    help="Edge threshold for favorite bets (default 0.10).")
    ap.add_argument("--edge-dog", type=float, default=None,
                    help="Separate edge threshold for underdog bets. "
                    "Defaults to --edge.")
    ap.add_argument("--pickem-band", type=float, default=None,
                    help="Skip when |market_p_fav - 0.5| < band. "
                    "Default reads config.MONEYLINE_PICKEM_BAND; pass 0 to disable.")
    ap.add_argument("--side-aware-cal", action="store_true",
                    help="Fit separate isotonic calibrators for dog-leaning "
                    "vs fav-leaning raw predictions.")
    ap.add_argument("--min-priors", type=int, default=None,
                    help="Skip bets where either fighter has fewer priors. "
                    "Default reads config.MONEYLINE_MIN_PRIORS (=3); pass 0 to disable.")
    ap.add_argument("--kelly", type=float, default=1 / 6)
    ap.add_argument("--cap", type=float, default=0.80)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save", default=None,
                    help="Write results JSON to this path.")
    ap.add_argument("--compare", action="store_true",
                    help="Run market / fundamentals / full all three.")
    args = ap.parse_args()

    bundle = build_moneyline_feature_matrix()

    presets = ("market", "fundamentals", "full") if args.compare else (args.preset,)
    out: dict[str, Any] = {"runs": {}}
    for p in presets:
        res = run_backtest(
            bundle, preset=p, start=args.start, end=args.end,
            edge_threshold=args.edge, edge_threshold_dog=args.edge_dog,
            pickem_band=args.pickem_band, side_aware_cal=args.side_aware_cal,
            kelly_fraction=args.kelly, edge_cap=args.cap,
            min_priors=args.min_priors, seed=args.seed,
        )
        # Trim per-window bet detail before printing summary
        summary = {k: v for k, v in res.items() if k != "windows"}
        print(f"\n=== {p} ===")
        for k, v in summary.items():
            print(f"  {k}: {v}")
        out["runs"][p] = res

    if args.save:
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        with open(args.save, "w") as f:
            json.dump(out, f, indent=2, default=str)
        print(f"\nsaved → {args.save}")


if __name__ == "__main__":
    main()
