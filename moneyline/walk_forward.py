"""Walk-forward training/evaluation for the moneyline model.

Rolls quarterly windows over the moneyline-oriented dataset. For each
window:
    * Train on all oriented fights strictly before the window start.
    * Predict every oriented fight inside the window.
    * Calibrate via OOF cross-fit on the training window (mirrors the totals
      production path) and report Brier / log-loss / AUC / ECE — both
      overall and stratified by favorite-side and underdog-side bets.

The harness is feature-agnostic: callers pass in ``feature_cols`` and the
DataFrame to use, so the same code drives the leakage test, market
baselines, and the full feature model.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, asdict
from datetime import date
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

warnings.filterwarnings("ignore")

import config
from models.calibration import (
    compute_ece,
    cross_fit_oof_predictions,
    select_best_calibrator,
)
from models.train_over_under import compute_sample_weights


def _maybe_recency_weights(event_dates: pd.Series) -> np.ndarray | None:
    """Return per-row exponential-decay weights when the moneyline flag
    is on, else None. Centralized so both the WF eval and the
    final-train path stay consistent."""
    if getattr(config, "MONEYLINE_USE_RECENCY_WEIGHTS", False):
        return compute_sample_weights(event_dates)
    return None


def quarterly_windows(
    start: str, end: str | None = None
) -> list[tuple[str, str, str]]:
    """Yield (label, start_date, end_date_exclusive) per calendar quarter."""
    end_date = pd.Timestamp(end) if end else pd.Timestamp(date.today())
    cur = pd.Timestamp(start).to_period("Q").to_timestamp()
    out = []
    while cur < end_date:
        nxt = (cur.to_period("Q") + 1).to_timestamp()
        if nxt > end_date:
            break
        out.append(
            (f"{cur.year}-Q{cur.quarter}",
             cur.strftime("%Y-%m-%d"),
             nxt.strftime("%Y-%m-%d"))
        )
        cur = nxt
    return out


@dataclass
class WindowResult:
    label: str
    start: str
    end: str
    n_train: int
    n_val: int
    base_rate: float | None = None  # favorite-win rate in window
    auc: float | None = None
    brier: float | None = None
    log_loss: float | None = None
    ece: float | None = None
    accuracy: float | None = None
    # Train-set diagnostics (leakage-test signal): if the model drives
    # train Brier near zero while val Brier blows up, we have a leak.
    train_brier: float | None = None
    train_log_loss: float | None = None
    # Stratified by fav vs dog side. ECE/Brier on the favorite side and on
    # the underdog side separately — useful for spotting price-dependent
    # miscalibration.
    brier_fav: float | None = None
    brier_dog: float | None = None
    n_fav: int = 0
    n_dog: int = 0
    # Predictions retained for downstream CLV / betting analysis.
    fight_ids: list[str] = field(default_factory=list)
    p_pred: list[float] = field(default_factory=list)
    y_true: list[int] = field(default_factory=list)
    p_fav_market: list[float] = field(default_factory=list)


ModelFactory = Callable[[], Any]


def _default_lightgbm_factory() -> ModelFactory:
    """LightGBM binary classifier matching the spec's primary choice."""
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
            random_state=42,
            verbose=-1,
        )
    return factory


def _fit_calibrated(
    factory: ModelFactory,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    train_dates: pd.Series,
    X_va: np.ndarray,
    n_splits: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit base model + OOF calibrator, return (val preds, train preds).

    Calibration mirrors the production totals path: chronological OOF cross-
    fit on the training window, fit best calibrator on those, then score
    val and train through the calibrator. Returning train preds too lets
    leakage tests detect train-Brier collapse cheaply.

    When ``config.MONEYLINE_USE_RECENCY_WEIGHTS`` is true, the base fit and
    OOF cross-fit both pass exponential-decay sample weights (5y half-life,
    same as the totals model). This down-weights stale training fights so
    the model tracks the current market regime more closely.
    """
    sample_weights = _maybe_recency_weights(train_dates)

    oof = cross_fit_oof_predictions(
        factory, X_tr, y_tr, train_dates,
        sample_weights=sample_weights, n_splits=n_splits,
    )
    mask = ~np.isnan(oof)

    calibrator = None
    if mask.sum() >= 50 and len(np.unique(y_tr[mask])) > 1:
        calibrator, _, _ = select_best_calibrator(oof[mask], y_tr[mask])

    base = factory()
    if sample_weights is not None:
        base.fit(X_tr, y_tr, sample_weight=sample_weights)
    else:
        base.fit(X_tr, y_tr)
    raw_va = base.predict_proba(X_va)[:, 1]
    raw_tr = base.predict_proba(X_tr)[:, 1]

    if calibrator is not None:
        return calibrator.predict(raw_va), calibrator.predict(raw_tr)
    return raw_va, raw_tr


def _stratified_metrics(
    y: np.ndarray, p: np.ndarray, side_is_fav: np.ndarray
) -> tuple[float | None, float | None, int, int]:
    """Per-side Brier when the predicted side matches each fighter side.

    Side is defined by which way the model leans: p >= 0.5 → predicted
    favorite wins; p < 0.5 → predicted underdog wins. We Brier-score on
    the actual outcome restricted to each side. Useful for spotting cases
    where the model is well-calibrated on heavy favorites but bad on
    pick'em fights, or vice versa.
    """
    fav_mask = side_is_fav
    dog_mask = ~side_is_fav
    bf = float(brier_score_loss(y[fav_mask], p[fav_mask])) if fav_mask.sum() >= 5 else None
    bd = float(brier_score_loss(y[dog_mask], p[dog_mask])) if dog_mask.sum() >= 5 else None
    return bf, bd, int(fav_mask.sum()), int(dog_mask.sum())


def run_walk_forward(
    df: pd.DataFrame,
    feature_cols: list[str],
    *,
    factory: ModelFactory | None = None,
    start: str = "2021-01-01",
    end: str | None = None,
    target_col: str = "favorite_won",
    date_col: str = "event_date",
    min_train_n: int = 200,
    min_val_n: int = 5,
) -> list[WindowResult]:
    """Run quarterly walk-forward training on the supplied frame.

    The frame must include ``date_col``, ``target_col``, and every feature
    in ``feature_cols``. Sort order isn't required — we filter by date.

    Returns a list of WindowResult, one per quarter that had enough data.
    """
    if factory is None:
        factory = _default_lightgbm_factory()

    df = df.copy()
    df[date_col] = df[date_col].astype(str)
    df = df.dropna(subset=[target_col]).copy()
    df[target_col] = df[target_col].astype(int)

    results: list[WindowResult] = []
    for label, w_start, w_end in quarterly_windows(start, end):
        train_df = df[df[date_col] < w_start]
        val_df = df[(df[date_col] >= w_start) & (df[date_col] < w_end)]
        if len(train_df) < min_train_n or len(val_df) < min_val_n:
            continue

        X_tr = train_df[feature_cols].to_numpy(dtype=float)
        y_tr = train_df[target_col].to_numpy(dtype=int)
        X_va = val_df[feature_cols].to_numpy(dtype=float)
        y_va = val_df[target_col].to_numpy(dtype=int)

        p_va, p_tr = _fit_calibrated(
            factory, X_tr, y_tr, train_df[date_col], X_va,
        )
        p_va = np.clip(p_va, 1e-6, 1 - 1e-6)
        p_tr = np.clip(p_tr, 1e-6, 1 - 1e-6)

        side_is_fav = p_va >= 0.5
        bf, bd, nf, nd = _stratified_metrics(y_va, p_va, side_is_fav)

        try:
            auc = float(roc_auc_score(y_va, p_va)) if len(set(y_va)) > 1 else None
        except Exception:
            auc = None

        # Optional market column captured for the per-window record so
        # downstream CLV computation has the closing prob aligned.
        if "p_fav_no_vig" in val_df.columns:
            p_fav_market = val_df["p_fav_no_vig"].to_numpy(dtype=float).tolist()
        else:
            p_fav_market = []

        res = WindowResult(
            label=label,
            start=w_start,
            end=w_end,
            n_train=len(train_df),
            n_val=len(val_df),
            base_rate=float(y_va.mean()),
            auc=auc,
            brier=float(brier_score_loss(y_va, p_va)),
            log_loss=float(log_loss(y_va, p_va)),
            ece=float(compute_ece(y_va, p_va)),
            accuracy=float(((p_va >= 0.5).astype(int) == y_va).mean()),
            train_brier=float(brier_score_loss(y_tr, p_tr)),
            train_log_loss=float(log_loss(y_tr, p_tr)),
            brier_fav=bf,
            brier_dog=bd,
            n_fav=nf,
            n_dog=nd,
            fight_ids=val_df["fight_id"].astype(str).tolist()
                if "fight_id" in val_df.columns else [],
            p_pred=p_va.tolist(),
            y_true=y_va.tolist(),
            p_fav_market=p_fav_market,
        )
        results.append(res)
    return results


def aggregate(results: list[WindowResult]) -> dict[str, Any]:
    """Size-weighted aggregates across a list of WindowResult."""
    def wavg(pairs: list[tuple[int, float]]) -> float | None:
        ws = sum(n for n, _ in pairs)
        if not ws:
            return None
        return sum(n * v for n, v in pairs) / ws

    pairs_brier = [(r.n_val, r.brier) for r in results if r.brier is not None]
    pairs_logloss = [(r.n_val, r.log_loss) for r in results if r.log_loss is not None]
    pairs_ece = [(r.n_val, r.ece) for r in results if r.ece is not None]
    pairs_train_brier = [(r.n_train, r.train_brier) for r in results if r.train_brier is not None]

    n_total = sum(r.n_val for r in results)
    base_rate = (
        sum(r.n_val * r.base_rate for r in results if r.base_rate is not None) / n_total
        if n_total else None
    )
    return {
        "n_windows": len(results),
        "n_val_total": n_total,
        "base_rate": base_rate,
        "brier": wavg(pairs_brier),
        "log_loss": wavg(pairs_logloss),
        "ece": wavg(pairs_ece),
        "train_brier": wavg(pairs_train_brier),
    }
