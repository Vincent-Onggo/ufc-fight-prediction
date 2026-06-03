"""Phase 0 of data/calibration_plan.md — measure calibration honestly.

Per-window ECE (n_val ~= 90) is upward-biased and binning-sensitive, so the
~0.10 figure in moneyline/RESULTS.md may overstate real miscalibration. This
script replays the walk-forward loop, POOLS the validation predictions across
all 16 quarters into one held-out set (n ~= 1500), and reports:

  * Global pooled ECE under several binning schemes + a bootstrap 95% CI.
  * Reliability-curve data (binned mean-pred vs actual) -> optional PNG.
  * Betting-region ECE: ECE on the probability of the side actually bet,
    over the fights that clear the production gate/caps/guards. This is the
    number that governs Kelly safety; global ECE includes regions we never bet.
  * A calibrator bake-off (raw / current select-best / ensemble / beta /
    isotonic / platt) on the pooled set, scored by region-band ECE.

Decision gate (see plan): is there > 0.02 of *real* (CI-excluded) miscalibration
in the betting region?
  * No  -> the 1/6-Kelly throttle is over-conservative; bump Kelly with no model
           change (Phase 3 directly).
  * Yes -> proceed to Phases 1-2 (better calibrator / fix the base model).

Usage:
    python -m scripts.calibration_diagnostics --save data/calibration_diagnostics.json
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

import numpy as np
import pandas as pd

import config
from models.calibration import (
    BetaCalibrator, EnsembleCalibrator, IsotonicCalibrator, PlattCalibrator,
    compute_ece, cross_fit_oof_predictions, select_best_calibrator,
)
from moneyline.features.builder import build_moneyline_feature_matrix
from moneyline.segments import weight_class_group
from moneyline.walk_forward import (
    _default_lightgbm_factory, _maybe_recency_weights, quarterly_windows,
)

# Betting region: the calibrated favorite-side probabilities we actually act
# on sit between the pickem band (~0.53) and the edge cap (0.80). We report
# ECE both on this market-independent band and on the realized bet set.
REGION_LO = 0.52
REGION_HI = 0.80


def _collect_pooled(
    bundle, *, preset: str, start: str, end: str | None, seed: int,
) -> dict[str, np.ndarray]:
    """Replay the WF loop; return pooled per-fight arrays across all windows.

    Captures, for every validation fight:
        raw       : uncalibrated base model P(fav win)
        p_current : production calibrator (select_best on window OOF) P(fav win)
        y         : favorite_won (0/1)
        p_market  : closing no-vig P(fav win)
        fav_odds, dog_odds, wc_group, fc_fav, fc_dog  (for bet selection)

    Alternative calibrators are refit per window on that window's OOF and
    applied to raw_va, so the bake-off pools like-for-like.
    """
    df = bundle.df.copy()
    df["event_date"] = df["event_date"].astype(str)
    df = df.dropna(subset=["favorite_won"]).copy()
    df["favorite_won"] = df["favorite_won"].astype(int)
    feature_cols = bundle.cols[preset]

    factory = _default_lightgbm_factory()

    alt_calibrators = {
        "ensemble": EnsembleCalibrator,
        "beta": BetaCalibrator,
        "isotonic": IsotonicCalibrator,
        "platt": PlattCalibrator,
    }

    pooled: dict[str, list] = {
        k: [] for k in (
            "raw", "p_current", "y", "p_market",
            "fav_odds", "dog_odds", "wc_group", "fc_fav", "fc_dog",
        )
    }
    pooled.update({f"p_{name}": [] for name in alt_calibrators})

    for label, w_start, w_end in quarterly_windows(start, end):
        train_df = df[df["event_date"] < w_start]
        val_df = df[(df["event_date"] >= w_start) & (df["event_date"] < w_end)]
        if len(train_df) < 200 or len(val_df) < 5:
            continue

        X_tr = train_df[feature_cols].to_numpy(dtype=float)
        y_tr = train_df["favorite_won"].to_numpy(dtype=int)
        X_va = val_df[feature_cols].to_numpy(dtype=float)
        y_va = val_df["favorite_won"].to_numpy(dtype=int)

        sw = _maybe_recency_weights(train_df["event_date"])
        oof = cross_fit_oof_predictions(
            factory, X_tr, y_tr, train_df["event_date"],
            sample_weights=sw, n_splits=5,
        )
        mask = ~np.isnan(oof)
        if mask.sum() < 50 or len(np.unique(y_tr[mask])) < 2:
            continue
        oof_m, y_oof = oof[mask], y_tr[mask]

        base = factory()
        if sw is not None:
            base.fit(X_tr, y_tr, sample_weight=sw)
        else:
            base.fit(X_tr, y_tr)
        raw_va = np.clip(base.predict_proba(X_va)[:, 1], 1e-6, 1 - 1e-6)

        # Production calibrator: select-best on this window's OOF (matches
        # moneyline.walk_forward._fit_calibrated).
        cal_cur, _, _ = select_best_calibrator(oof_m, y_oof)
        p_cur = cal_cur.predict(raw_va) if cal_cur is not None else raw_va

        pooled["raw"].extend(raw_va.tolist())
        pooled["p_current"].extend(np.clip(p_cur, 1e-6, 1 - 1e-6).tolist())
        pooled["y"].extend(y_va.tolist())
        pooled["p_market"].extend(val_df["p_fav_no_vig"].to_numpy(float).tolist())
        pooled["fav_odds"].extend(val_df["favorite_odds"].to_numpy().tolist())
        pooled["dog_odds"].extend(val_df["underdog_odds"].to_numpy().tolist())
        pooled["wc_group"].extend(
            [weight_class_group(w) for w in val_df.get("weight_class", pd.Series([None] * len(val_df)))]
        )
        pooled["fc_fav"].extend(val_df.get("fights_count_fav", pd.Series([np.nan] * len(val_df))).tolist())
        pooled["fc_dog"].extend(val_df.get("fights_count_dog", pd.Series([np.nan] * len(val_df))).tolist())

        for name, cls in alt_calibrators.items():
            cal = cls().fit(oof_m, y_oof)
            pooled[f"p_{name}"].extend(
                np.clip(cal.predict(raw_va), 1e-6, 1 - 1e-6).tolist()
            )

    out = {}
    for k, v in pooled.items():
        out[k] = np.array(v, dtype=object if k == "wc_group" else float)
    return out


def _ece_variants(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """ECE under several binning schemes (binning-sensitivity check)."""
    return {
        "ece_q10": float(compute_ece(y, p, n_bins=10, strategy="quantile")),
        "ece_q15": float(compute_ece(y, p, n_bins=15, strategy="quantile")),
        "ece_u10": float(compute_ece(y, p, n_bins=10, strategy="uniform")),
    }


def _ece_ci(y: np.ndarray, p: np.ndarray, n_boot: int = 5000) -> list[float]:
    """Bootstrap 95% CI on the 10-quantile-bin ECE."""
    if len(y) < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(42)
    n = len(y)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        stats[b] = compute_ece(y[idx], p[idx], n_bins=10, strategy="quantile")
    return [float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))]


def _reliability_curve(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> list[dict]:
    """Equal-count reliability bins: (mean_pred, frac_positive, count)."""
    edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = 0.0, 1.0 + 1e-9
    curve = []
    for i in range(n_bins):
        m = (p >= edges[i]) & (p < edges[i + 1])
        if m.sum() == 0:
            continue
        curve.append({
            "mean_pred": float(p[m].mean()),
            "frac_pos": float(y[m].mean()),
            "count": int(m.sum()),
            "gap": float(p[m].mean() - y[m].mean()),
        })
    return curve


def _bet_set_mask(d: dict[str, np.ndarray], p_fav: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Replicate the production bet selection on calibrated fav probs.

    Returns (bet_mask, p_side, side_won) aligned to the pooled arrays.
    p_side is the model prob on the bet side; side_won is whether that side
    actually won. Fights with no bet have p_side=nan, side_won=nan.
    """
    edge_thr = getattr(config, "MONEYLINE_EDGE_THRESHOLD", 0.08)
    cap = getattr(config, "EDGE_CAP_MAX_MODEL_P", 0.80)
    min_priors = getattr(config, "MONEYLINE_MIN_PRIORS", 3)
    excluded = tuple(getattr(config, "MONEYLINE_EXCLUDED_WEIGHT_GROUPS", ()))
    pickem = getattr(config, "MONEYLINE_PICKEM_BAND", 0.03)
    disable_dog = bool(getattr(config, "MONEYLINE_DISABLE_DOG_BETS", False))

    n = len(p_fav)
    p_market = d["p_market"]
    y = d["y"]
    bet = np.zeros(n, dtype=bool)
    p_side = np.full(n, np.nan)
    side_won = np.full(n, np.nan)

    for i in range(n):
        pf, pm = p_fav[i], p_market[i]
        edge_fav = pf - pm
        edge_dog = (1 - pf) - (1 - pm)
        if pickem > 0 and abs(pm - 0.5) < pickem:
            continue
        if edge_fav > edge_thr and edge_fav >= edge_dog:
            ps, sw = pf, int(y[i] == 1)
        elif (not disable_dog) and edge_dog > edge_thr and edge_dog > edge_fav:
            ps, sw = 1 - pf, int(y[i] == 0)
        else:
            continue
        if excluded and d["wc_group"][i] in excluded:
            continue
        if min_priors > 0:
            fcf, fcd = d["fc_fav"][i], d["fc_dog"][i]
            if np.isnan(fcf) or np.isnan(fcd) or fcf < min_priors or fcd < min_priors:
                continue
        if ps > cap:
            continue
        bet[i] = True
        p_side[i] = ps
        side_won[i] = sw
    return bet, p_side, side_won


def _evaluate(name: str, y: np.ndarray, p_fav: np.ndarray, d: dict) -> dict[str, Any]:
    """Full metric block for one set of calibrated favorite probabilities."""
    # Global
    glob = _ece_variants(y, p_fav)
    glob["ece_ci95"] = _ece_ci(y, p_fav)
    # Probability-band region (market-independent)
    band = (p_fav >= REGION_LO) & (p_fav <= REGION_HI)
    band_block = _ece_variants(y[band], p_fav[band]) if band.sum() > 20 else {}
    if band.sum() > 20:
        band_block["ece_ci95"] = _ece_ci(y[band], p_fav[band])
        band_block["n"] = int(band.sum())
    # Realized bet-set region
    bet, p_side, side_won = _bet_set_mask(d, p_fav)
    bet_block: dict[str, Any] = {"n": int(bet.sum())}
    if bet.sum() > 20:
        bet_block.update(_ece_variants(side_won[bet], p_side[bet]))
        bet_block["ece_ci95"] = _ece_ci(side_won[bet], p_side[bet])
        bet_block["mean_pred"] = float(p_side[bet].mean())
        bet_block["hit_rate"] = float(side_won[bet].mean())
    return {
        "name": name,
        "global": glob,
        "region_band": band_block,
        "region_betset": bet_block,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="fundamentals")
    ap.add_argument("--start", default="2022-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save", default="data/calibration_diagnostics.json")
    ap.add_argument("--plot", default=None, help="Optional reliability PNG path.")
    args = ap.parse_args()

    print("Building moneyline feature matrix + replaying WF loop...")
    bundle = build_moneyline_feature_matrix()
    d = _collect_pooled(
        bundle, preset=args.preset, start=args.start, end=args.end, seed=args.seed,
    )
    y = d["y"]
    n = len(y)
    print(f"Pooled {n} validation fights across all WF quarters.\n")

    # Evaluate the production calibrator + the bake-off alternatives.
    candidates = ["raw", "current", "ensemble", "beta", "isotonic", "platt"]
    results = []
    for name in candidates:
        key = "raw" if name == "raw" else (
            "p_current" if name == "current" else f"p_{name}")
        results.append(_evaluate(name, y, d[key], d))

    reliability = _reliability_curve(y, d["p_current"])

    # ---- Report ----
    print(f"{'calibrator':>10} | {'global q10':>10} {'global CI95':>18} | "
          f"{'betset ECE':>10} {'betset CI95':>18} {'n_bet':>6}")
    print("-" * 92)
    for r in results:
        g = r["global"]
        bs = r["region_betset"]
        gci = f"[{g['ece_ci95'][0]:.3f},{g['ece_ci95'][1]:.3f}]"
        bsece = f"{bs.get('ece_q10', float('nan')):.4f}"
        bsci = (f"[{bs['ece_ci95'][0]:.3f},{bs['ece_ci95'][1]:.3f}]"
                if "ece_ci95" in bs else "—")
        print(f"{r['name']:>10} | {g['ece_q10']:>10.4f} {gci:>18} | "
              f"{bsece:>10} {bsci:>18} {bs.get('n', 0):>6}")

    print("\nReliability curve (production calibrator, equal-count bins):")
    print(f"  {'mean_pred':>10} {'actual':>10} {'gap':>8} {'n':>5}")
    for b in reliability:
        print(f"  {b['mean_pred']:>10.3f} {b['frac_pos']:>10.3f} "
              f"{b['gap']:>+8.3f} {b['count']:>5}")

    # ---- Decision ----
    prod = next(r for r in results if r["name"] == "current")
    bs = prod["region_betset"]
    print("\n" + "=" * 70)
    print(f"Production betting-region ECE: {bs.get('ece_q10', float('nan')):.4f}  "
          f"CI95 {bs.get('ece_ci95', ['nan', 'nan'])}")
    ci_lo = bs.get("ece_ci95", [float("nan")])[0]
    if not np.isnan(ci_lo):
        if ci_lo <= 0.05:
            print("DECISION: betting-region miscalibration is NOT robustly above")
            print("0.05 — the 1/6-Kelly throttle looks over-conservative.")
            print("-> Skip Phases 1-2; go to Phase 3 (calibration-stress Kelly bump).")
        else:
            print("DECISION: real betting-region miscalibration (CI lower bound")
            print(f"{ci_lo:.3f} > 0.05). -> Proceed to Phases 1-2 (better calibrator")
            print("/ fix the base model). Bake-off above ranks the candidates.")
    print("=" * 70)

    payload = {
        "preset": args.preset, "seed": args.seed, "n_pooled": n,
        "region_band": [REGION_LO, REGION_HI],
        "edge_gate": getattr(config, "MONEYLINE_EDGE_THRESHOLD", None),
        "results": results,
        "reliability_current": reliability,
    }
    os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
    with open(args.save, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nsaved -> {args.save}")

    if args.plot:
        _save_plot(reliability, args.plot)


def _save_plot(reliability: list[dict], path: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not available — skipping plot)")
        return
    xs = [b["mean_pred"] for b in reliability]
    ys = [b["frac_pos"] for b in reliability]
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="perfect")
    ax.plot(xs, ys, "o-", label="model (current cal)")
    ax.axvspan(REGION_LO, REGION_HI, alpha=0.1, color="green", label="betting region")
    ax.set_xlabel("mean predicted P(fav win)")
    ax.set_ylabel("observed frequency")
    ax.set_title("Moneyline reliability (pooled WF)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"saved plot -> {path}")


if __name__ == "__main__":
    main()
