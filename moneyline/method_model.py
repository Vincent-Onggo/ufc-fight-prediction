"""Method-of-victory routing model.

Trains a 6-class multinomial classifier over

    {fav_KO, fav_SUB, fav_DEC, dog_KO, dog_SUB, dog_DEC}

using market + lean-age + method-propensity features. The aggregated
binary prediction is

    P(fav_wins) = P(fav_KO) + P(fav_SUB) + P(fav_DEC)

The hypothesis (from the spec): the closing moneyline averages over
outcome distributions, so a model that explicitly routes through methods
and then aggregates should find edges in fights where the method mix
deviates from the population average — e.g. a heavy KO-finisher vs. a
glass-chinned opponent should command a higher P(fav) than the closing
line gives.

Calibration: multinomial LightGBM probabilities sum to 1 by
construction. Per-class isotonic would break that constraint, so this
module instead fits a single temperature scalar T on OOF predictions
to soften/sharpen the joint distribution. After temperature scaling,
the per-class probabilities still sum to 1.

NB: unlike the binary moneyline target (which excludes draws/NCs but
*not* fights with unrecognised methods), the multinomial target
requires a clean method classification. Rows with method = None after
``classify_method`` are dropped from training and skipped at predict
time (we fall back to the binary model for those).

NULL RESULT (2026-05-06, data/moneyline_method_seeds.json):
    Method routing fails comprehensively — 5-seed sweep with edge=0.10:
        binary:  ROI mean +7.10%, PnL mean +$13,872, positive 5/5
        method:  ROI mean −27.52%, PnL mean −$9,688, positive 0/5
        blend:   ROI mean  +5.04%, PnL mean +$6,250, positive 4/5
    The multinomial head is over-confident on thin per-class samples
    (~250 train rows / class on a feature set of ~13 cols), and the
    aggregated P(fav) picks confident bets in the wrong places — n_bets
    nearly doubles vs binary (442 vs 234 at seed 42) but win rate
    collapses to 24%. Blending with binary at the WF-Brier-optimal α
    (~0.85-0.90) still under-performs the pure binary model on every
    seed except marginally on Brier itself. Method propensity features
    fed directly into the binary head also fail (Brier 0.2040 vs 0.1992
    production) — the closing line already prices in finishing odds,
    and headline career rates add only overfit. Module is retained for
    diagnostic use and as documentation of the failed approach; not
    used in production.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import brier_score_loss, log_loss

warnings.filterwarnings("ignore")

from database.db import get_connection
from models.calibration import compute_ece
from moneyline.features.method import classify_method
from moneyline.walk_forward import quarterly_windows


# Class layout — order matters for argmax → label decoding.
CLASS_NAMES = ("fav_KO", "fav_SUB", "fav_DEC", "dog_KO", "dog_SUB", "dog_DEC")
FAV_CLASSES = (0, 1, 2)  # indices into CLASS_NAMES that mean "fav wins"


def label_method_class(favorite_won: int, method_cls: str | None) -> int | None:
    """Encode (favorite_won, method_class) → multinomial label index."""
    if method_cls is None:
        return None
    side = "fav" if favorite_won == 1 else "dog"
    name = f"{side}_{method_cls}"
    return CLASS_NAMES.index(name) if name in CLASS_NAMES else None


def attach_method_target(oriented: pd.DataFrame, conn=None) -> pd.DataFrame:
    """Add a `method_class` int label column to an oriented frame.

    Looks up each fight's method via the DB, classifies it, and combines
    with `favorite_won` to produce one of 6 label indices. Fights with
    unrecognised/excluded methods get NaN and should be dropped before
    multinomial training.
    """
    own = False
    if conn is None:
        conn = get_connection()
        own = True
    rows = conn.execute("SELECT fight_id, method FROM fights").fetchall()
    method_map = {r["fight_id"]: r["method"] for r in rows}
    if own:
        conn.close()

    out = oriented.copy()
    out["method_str"] = out["fight_id"].map(method_map)
    out["method_cls"] = out["method_str"].map(classify_method)
    labels = []
    for r in out.itertuples(index=False):
        labels.append(label_method_class(int(r.favorite_won), r.method_cls))
    out["method_class"] = labels
    return out


def _default_lgbm_multiclass(seed: int = 42) -> LGBMClassifier:
    """LightGBM multiclass — slightly smaller than the binary head to
    account for the per-class data thinning."""
    return LGBMClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=40,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_alpha=0.1,
        reg_lambda=1.0,
        objective="multiclass",
        num_class=len(CLASS_NAMES),
        metric="multi_logloss",
        random_state=int(seed),
        verbose=-1,
    )


def _temperature_fit(
    proba: np.ndarray, y: np.ndarray, grid: np.ndarray | None = None
) -> float:
    """Fit a single temperature scalar T that minimizes multinomial NLL.

    Probabilities are renormalized as `p_T[c] = p[c]^(1/T) / Σ p[c]^(1/T)`.
    T > 1 softens the distribution, T < 1 sharpens. Grid search over a
    small range — enough resolution for the modest miscalibration we
    typically see, and avoids pulling in scipy.optimize.
    """
    if grid is None:
        grid = np.concatenate([np.linspace(0.5, 1.5, 21), np.array([2.0, 3.0])])
    eps = 1e-9
    best_T = 1.0
    best_nll = float("inf")
    for T in grid:
        scaled = np.power(proba + eps, 1.0 / T)
        scaled /= scaled.sum(axis=1, keepdims=True)
        nll = -np.log(scaled[np.arange(len(y)), y] + eps).mean()
        if nll < best_nll:
            best_nll = float(nll)
            best_T = float(T)
    return best_T


def _apply_temperature(proba: np.ndarray, T: float) -> np.ndarray:
    eps = 1e-9
    scaled = np.power(proba + eps, 1.0 / T)
    return scaled / scaled.sum(axis=1, keepdims=True)


def _aggregate_p_fav(proba: np.ndarray) -> np.ndarray:
    """Sum the favorite-side classes to give P(fav wins)."""
    return proba[:, list(FAV_CLASSES)].sum(axis=1)


def cross_fit_oof_multiclass(
    factory,
    X: np.ndarray,
    y: np.ndarray,
    event_dates: pd.Series,
    n_splits: int = 5,
) -> np.ndarray:
    """Chronological OOF multinomial probabilities, shape (n, n_classes)."""
    order = np.argsort(pd.to_datetime(event_dates).values)
    X_s, y_s = X[order], y[order]
    splits = np.array_split(np.arange(len(order)), n_splits)
    oof_sorted = np.full((len(order), len(CLASS_NAMES)), np.nan)
    for i in range(1, n_splits):
        tr = np.concatenate(splits[:i])
        va = splits[i]
        m = factory()
        m.fit(X_s[tr], y_s[tr])
        proba = m.predict_proba(X_s[va])
        # If a fold lacks some classes, predict_proba returns fewer cols —
        # remap to the canonical column ordering.
        full = np.full((len(va), len(CLASS_NAMES)), 0.0)
        for k, c in enumerate(m.classes_):
            full[:, int(c)] = proba[:, k]
        # Renormalize in case some columns were 0.
        full = full / np.maximum(full.sum(axis=1, keepdims=True), 1e-9)
        oof_sorted[va] = full
    out = np.full((len(order), len(CLASS_NAMES)), np.nan)
    out[order] = oof_sorted
    return out


def fit_method_model(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    seed: int = 42,
    n_splits_for_temperature: int = 5,
) -> dict[str, Any]:
    """Train multinomial LightGBM + fit temperature on OOF predictions.

    `train_df` must contain `method_class` (int 0-5; NaN rows dropped),
    `event_date`, and every feature in `feature_cols`.
    """
    # Drop rows whose method we couldn't classify.
    df = train_df.dropna(subset=["method_class"]).copy()
    df["method_class"] = df["method_class"].astype(int)

    X = df[feature_cols].to_numpy(dtype=float)
    y = df["method_class"].to_numpy(dtype=int)

    def factory():
        return _default_lgbm_multiclass(seed=seed)

    oof = cross_fit_oof_multiclass(factory, X, y, df["event_date"], n_splits=n_splits_for_temperature)
    mask = ~np.isnan(oof[:, 0])
    if mask.sum() >= 100:
        T = _temperature_fit(oof[mask], y[mask])
    else:
        T = 1.0

    base = factory()
    base.fit(X, y)
    return {"model": base, "temperature": float(T), "feature_cols": feature_cols}


def predict_method_model(bundle: dict[str, Any], X: np.ndarray) -> np.ndarray:
    """Apply trained model + temperature to raw features. Returns a
    (n, 6) probability matrix that sums to 1 per row."""
    raw = bundle["model"].predict_proba(X)
    full = np.full((len(X), len(CLASS_NAMES)), 0.0)
    for k, c in enumerate(bundle["model"].classes_):
        full[:, int(c)] = raw[:, k]
    full = full / np.maximum(full.sum(axis=1, keepdims=True), 1e-9)
    return _apply_temperature(full, bundle["temperature"])


@dataclass
class MethodWFWindow:
    label: str
    n_train: int
    n_val: int
    p_fav_method: list[float] = field(default_factory=list)  # aggregated to binary
    p_fav_market: list[float] = field(default_factory=list)
    fav_odds: list[int] = field(default_factory=list)
    dog_odds: list[int] = field(default_factory=list)
    fight_ids: list[str] = field(default_factory=list)
    y_true_method: list[int] = field(default_factory=list)  # 6-class
    y_true_binary: list[int] = field(default_factory=list)  # favorite_won
    brier_method_binary: float | None = None
    multi_log_loss: float | None = None
    temperature: float | None = None


def run_walk_forward_method(
    df: pd.DataFrame,
    feature_cols: list[str],
    *,
    start: str = "2022-01-01",
    end: str | None = None,
    seed: int = 42,
) -> list[MethodWFWindow]:
    """WF eval of the method-routing model. Returns one window result
    per quarter that has enough data, with aggregated binary prediction
    for downstream Brier / betting comparisons."""
    df = df.copy()
    df["event_date"] = df["event_date"].astype(str)

    out: list[MethodWFWindow] = []
    for label, w_start, w_end in quarterly_windows(start, end):
        train_df = df[df["event_date"] < w_start]
        val_df = df[(df["event_date"] >= w_start) & (df["event_date"] < w_end)]
        train_clean = train_df.dropna(subset=["method_class"])
        if len(train_clean) < 200 or len(val_df) < 5:
            continue

        bundle = fit_method_model(
            train_clean[["event_date", "method_class", *feature_cols]],
            feature_cols, seed=seed,
        )

        X_va = val_df[feature_cols].to_numpy(dtype=float)
        proba = predict_method_model(bundle, X_va)
        p_fav = _aggregate_p_fav(proba)
        p_fav = np.clip(p_fav, 1e-6, 1 - 1e-6)

        win = MethodWFWindow(
            label=label,
            n_train=len(train_clean),
            n_val=len(val_df),
            p_fav_method=p_fav.tolist(),
            p_fav_market=val_df["p_fav_no_vig"].astype(float).tolist(),
            fav_odds=val_df["favorite_odds"].astype(int).tolist(),
            dog_odds=val_df["underdog_odds"].astype(int).tolist(),
            fight_ids=val_df["fight_id"].astype(str).tolist(),
            y_true_method=[
                int(v) if not pd.isna(v) else -1
                for v in val_df["method_class"]
            ],
            y_true_binary=val_df["favorite_won"].astype(int).tolist(),
            temperature=bundle["temperature"],
        )

        y_bin = np.asarray(win.y_true_binary, dtype=int)
        win.brier_method_binary = float(brier_score_loss(y_bin, p_fav))
        # multinomial log-loss only on rows with valid method_class
        valid_method = np.asarray(win.y_true_method) >= 0
        if valid_method.sum() >= 5:
            y_m = np.asarray(win.y_true_method)[valid_method]
            p_m = proba[valid_method]
            try:
                win.multi_log_loss = float(log_loss(
                    y_m, p_m, labels=list(range(len(CLASS_NAMES)))
                ))
            except ValueError:
                win.multi_log_loss = None
        out.append(win)
    return out


def aggregate_method_wf(windows: list[MethodWFWindow]) -> dict[str, Any]:
    pairs_brier = [(w.n_val, w.brier_method_binary) for w in windows
                   if w.brier_method_binary is not None]
    pairs_multill = [(w.n_val, w.multi_log_loss) for w in windows
                     if w.multi_log_loss is not None]
    def wavg(p):
        ws = sum(n for n, _ in p)
        return sum(n * v for n, v in p) / ws if ws else None
    return {
        "n_windows": len(windows),
        "n_val_total": sum(w.n_val for w in windows),
        "brier_method_binary": wavg(pairs_brier),
        "multi_log_loss": wavg(pairs_multill),
        "temperature_mean": float(np.mean([w.temperature for w in windows
                                           if w.temperature is not None])),
    }
