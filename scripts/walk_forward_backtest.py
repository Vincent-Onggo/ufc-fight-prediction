"""Walk-forward backtest harness — primary evaluation for the O/U model.

Rolls quarterly windows across the odds-labeled era. For each window:
    * Train on all fights strictly before the window start.
    * Predict the fights inside the window.
    * Apply the betting logic (edge gate, 1/6 Kelly, 5% per-bet cap,
      MAX_LINES_PER_FIGHT) against de-vigged ``odds_rounds`` snapshots.
    * Emit per-window ROI, Brier, ECE, hit rate, and two CLV proxies:
        - ``gap_all``: mean of (model_prob − closing_no_vig_prob) across
          all fights in the window that have odds, regardless of whether
          they were bet.
        - ``gap_rec``: same mean restricted to recommended bets (on the
          bet's side).
      Delta (gap_rec − gap_all) should be meaningfully positive if the
      edge filter is selecting real model edges. The harness prints
      ``EDGE FILTER NOT DISCRIMINATING`` when the delta < 0.01.

Bootstrap 95% CIs are reported on per-bet ROI. If the lower CI < 0, the
summary prints ``NOT STATISTICALLY PROFITABLE``.

Usage:
    python -m scripts.walk_forward_backtest
    python -m scripts.walk_forward_backtest --target over_2_5_rounds
    python -m scripts.walk_forward_backtest --start 2021-01-01 --save data/wf_baseline.json
"""

import argparse
import json
import os
import sys
import warnings
from dataclasses import dataclass, field, asdict
from datetime import date
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

warnings.filterwarnings("ignore")
sys.path.insert(0, ".")

import config
from features.engineer import (
    build_feature_matrix,
    get_feature_columns,
    impute_with_weight_class_averages,
)
from features.market_features import get_market_feature_columns
from models.train_over_under import (
    _create_model, _default_params, compute_sample_weights,
)
from models.calibration import (
    compute_ece,
    cross_fit_oof_predictions,
    select_best_calibrator,
)
from predict.kelly import american_to_decimal, no_vig_probabilities


def _fit_calibrated_branch(
    model_type: str,
    params: dict,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    train_dates,
    X_win: np.ndarray,
    n_splits: int = 5,
) -> np.ndarray:
    """Fit base model + OOF-fitted calibrator; return calibrated val probs.

    Mirrors the production calibration path (``USE_OOF_CALIBRATION=True``):
    generate chronological OOF predictions on the training window, fit the
    best calibrator on those, refit the base model on the full window,
    then map raw val probs through the calibrator. Without this step the
    WF script measures the uncalibrated head, which is *not* the model
    the production code ships.
    """
    def _factory():
        return _create_model(model_type, params)

    oof = cross_fit_oof_predictions(
        _factory, X_tr, y_tr, train_dates,
        sample_weights=w_tr, n_splits=n_splits,
    )
    mask = ~np.isnan(oof)

    calibrator = None
    if mask.sum() >= 50 and len(np.unique(y_tr[mask])) > 1:
        calibrator, _, _ = select_best_calibrator(oof[mask], y_tr[mask])

    base_model = _create_model(model_type, params)
    base_model.fit(X_tr, y_tr, sample_weight=w_tr)
    raw_val = base_model.predict_proba(X_win)[:, 1]

    if calibrator is not None:
        return calibrator.predict(raw_val)
    return raw_val

LINE_TYPE_MAP = {
    "over_1_5_rounds": "over_under_1.5",
    "over_2_5_rounds": "over_under_2.5",
    "over_3_5_rounds": "over_under_3.5",
    "over_4_5_rounds": "over_under_4.5",
}


def quarterly_windows(
    start: str, end: str | None = None
) -> list[tuple[str, str, str]]:
    """Return list of (label, start_date, end_date_exclusive) quarters."""
    end_date = pd.Timestamp(end) if end else pd.Timestamp(date.today())
    cur = pd.Timestamp(start).to_period("Q").to_timestamp()
    out = []
    while cur < end_date:
        nxt = (cur.to_period("Q") + 1).to_timestamp()
        if nxt > end_date:
            break
        label = f"{cur.year}-Q{cur.quarter}"
        out.append((label, cur.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")))
        cur = nxt
    return out


@dataclass
class WindowResult:
    label: str
    start: str
    end: str
    n_fights: int
    n_with_odds: int
    # Calibration / classification metrics (over all fights in window)
    auc: float | None = None
    brier: float | None = None
    ece: float | None = None
    accuracy: float | None = None
    # Betting metrics
    n_bets: int = 0
    wins: int = 0
    wagered: float = 0.0
    pnl: float = 0.0
    bet_returns: list[float] = field(default_factory=list)
    # CLV proxies
    gap_all: float | None = None  # mean (model_prob - close_nv_p_over) across all odds-having fights
    gap_rec: float | None = None  # same, but over bet fights (on bet side)
    # Tail diagnostic: ECE over the actually-placed bets (y=won, p=stake prob).
    tail_ece: float | None = None
    # Ensemble-tuning: per-window aware/blind probabilities and labels.
    # Populated only when blend mode is active; stripped before JSON save.
    p_aware: Any = None
    p_blind: Any = None
    y_win: Any = None
    fids: Any = None
    # Per-bet records — list of dicts with fight_id, side, model_p, market_p,
    # edge, kelly_frac, stake, american_odds, won (0/1), pnl. Stripped from
    # JSON unless retain_per_bet_records=True is passed to run_walk_forward.
    bets: list[dict] = field(default_factory=list)


def _fetch_odds_map(conn, line_type: str) -> dict[str, tuple[int, int]]:
    """Map fight_id -> (over_odds, under_odds) for the given line_type."""
    rows = conn.execute(
        "SELECT fight_id, over_odds, under_odds FROM odds_rounds WHERE line_type = ?",
        (line_type,),
    ).fetchall()
    out = {}
    for r in rows:
        r = dict(r)
        if r["over_odds"] is None or r["under_odds"] is None:
            continue
        out[r["fight_id"]] = (r["over_odds"], r["under_odds"])
    return out


def _run_window(
    train_df: pd.DataFrame,
    win_df: pd.DataFrame,
    feature_cols: list[str],
    target: str,
    model_type: str,
    odds_map: dict[str, tuple[int, int]],
    edge_threshold: float,
    kelly_fraction: float,
    per_bet_cap: float,
    max_lines_per_fight: int,
    blind_feature_cols: list[str] | None = None,
    blend_alpha: float | None = None,
) -> WindowResult:
    label_start = win_df["event_date"].min() if len(win_df) else ""
    label_end = win_df["event_date"].max() if len(win_df) else ""
    res = WindowResult(
        label="",
        start=str(label_start),
        end=str(label_end),
        n_fights=len(win_df),
        n_with_odds=0,
    )
    if len(train_df) < 200 or len(win_df) < 5:
        return res

    params = _default_params(model_type)

    X_tr = train_df[feature_cols].values
    y_tr = train_df[target].astype(int).values
    w_tr = compute_sample_weights(train_df["event_date"])
    train_dates = train_df["event_date"]

    X_win = win_df[feature_cols].values
    y_win = win_df[target].astype(int).values

    # Calibrated market-aware branch.
    p_aware = _fit_calibrated_branch(
        model_type, params, X_tr, y_tr, w_tr, train_dates, X_win,
    )

    # Optional market-blind branch for blending (P2.3). Calibrated
    # independently so the blend combines two well-calibrated heads.
    if blind_feature_cols is not None and blend_alpha is not None:
        X_tr_blind = train_df[blind_feature_cols].values
        X_win_blind = win_df[blind_feature_cols].values
        p_blind = _fit_calibrated_branch(
            model_type, params, X_tr_blind, y_tr, w_tr, train_dates, X_win_blind,
        )
        p_win = blend_alpha * p_aware + (1 - blend_alpha) * p_blind
        res.p_aware = p_aware
        res.p_blind = p_blind
    else:
        p_win = p_aware
        res.p_aware = p_aware
        res.p_blind = None

    # Classification metrics on full window
    try:
        res.auc = float(roc_auc_score(y_win, p_win)) if len(set(y_win)) > 1 else None
    except Exception:
        res.auc = None
    res.brier = float(brier_score_loss(y_win, p_win))
    res.ece = float(compute_ece(y_win, p_win))
    res.accuracy = float(((p_win >= 0.5).astype(int) == y_win).mean())

    # CLV proxies + betting loop
    fids = win_df["fight_id"].values
    gaps_all: list[float] = []
    gaps_rec: list[float] = []
    bets_by_fight: dict[str, list[tuple[float, dict]]] = {}

    for i, fid in enumerate(fids):
        if fid not in odds_map:
            continue
        oo, uo = odds_map[fid]
        p_over_nv, p_under_nv = no_vig_probabilities(oo, uo)
        gap = p_win[i] - p_over_nv
        gaps_all.append(gap)

        over_edge = p_win[i] - p_over_nv
        under_edge = (1 - p_win[i]) - p_under_nv
        best_side = None
        if over_edge > edge_threshold:
            best_side = ("OVER", over_edge, oo, p_over_nv)
        if under_edge > edge_threshold and under_edge > over_edge:
            best_side = ("UNDER", under_edge, uo, p_under_nv)
        if best_side is None:
            continue
        side, edge, odds, placement_nv = best_side
        bets_by_fight.setdefault(fid, []).append(
            (edge, {"i": i, "side": side, "odds": odds, "placement_nv": placement_nv})
        )

    # Enforce MAX_LINES_PER_FIGHT (we have one line per fight here, but keep logic faithful)
    recommended: list[dict] = []
    for fid, items in bets_by_fight.items():
        items.sort(key=lambda x: x[0], reverse=True)
        for edge, b in items[: max_lines_per_fight]:
            recommended.append({"fight_id": fid, **b})

    res.n_with_odds = sum(1 for f in fids if f in odds_map)

    bankroll = 10_000.0
    start_bankroll = bankroll
    use_edge_cap = getattr(config, "USE_EDGE_CAP", False)
    # Per-line lookup, with global fallback. See config.EDGE_CAP_MAX_MODEL_P_BY_LINE.
    if hasattr(config, "get_edge_cap_threshold"):
        edge_cap_thr = config.get_edge_cap_threshold(target)
    else:
        edge_cap_thr = getattr(config, "EDGE_CAP_MAX_MODEL_P", 0.80)
    use_kelly_taper = getattr(config, "USE_KELLY_TAPER", False)
    taper_start = getattr(config, "KELLY_TAPER_START_EDGE", 0.10)
    taper_floor = getattr(config, "KELLY_TAPER_FLOOR", 0.0)
    taper_end = 0.30
    # Tail calibration diagnostic on actually-placed bets.
    tail_y: list[int] = []
    tail_p: list[float] = []
    for b in recommended:
        side = b["side"]
        odds = b["odds"]
        idx = b["i"]
        p = p_win[idx] if side == "OVER" else 1 - p_win[idx]
        # Edge cap: refuse heavy-favorite bets where the model is
        # systematically overconfident relative to the implied price.
        # Threshold sourced from data/phase1_edge_cap_search.json.
        if use_edge_cap and p > edge_cap_thr:
            continue
        p = float(np.clip(p, 1e-6, 1 - 1e-6))
        dec = american_to_decimal(odds)
        b_profit = dec - 1.0
        f_kelly = max(0.0, (p * b_profit - (1 - p)) / b_profit) if b_profit > 0 else 0.0

        # Kelly taper: smooth reduction of the Kelly multiplier as the
        # claimed edge grows beyond `taper_start`. Uses the model-vs-market
        # edge on the side bet, computed against the no-vig market prob
        # for that side. Linear from 1.0 at start_edge to floor at 0.30;
        # held at floor above 0.30. When floor=0 the taper smoothly fades
        # extreme-edge bets to zero stake (effectively soft-capping).
        taper_mult = 1.0
        if use_kelly_taper:
            p_over_nv_b, p_under_nv_b = no_vig_probabilities(*odds_map[b["fight_id"]])
            market_p_side = p_over_nv_b if side == "OVER" else p_under_nv_b
            edge_amt = p - market_p_side
            if edge_amt > taper_start:
                if edge_amt >= taper_end:
                    taper_mult = taper_floor
                else:
                    # Linear interp from 1.0 at start to floor at end.
                    frac = (edge_amt - taper_start) / (taper_end - taper_start)
                    taper_mult = 1.0 - frac * (1.0 - taper_floor)
        wager = min(
            bankroll * kelly_fraction * f_kelly * taper_mult,
            bankroll * per_bet_cap,
        )
        if wager < 1.0:
            continue
        actual = y_win[idx]
        win = (actual == 1 and side == "OVER") or (actual == 0 and side == "UNDER")
        res.n_bets += 1
        res.wagered += wager
        if win:
            payoff = wager * b_profit
            bankroll += payoff
            res.wins += 1
            res.bet_returns.append(b_profit)  # per-unit return
            bet_pnl = payoff
        else:
            bankroll -= wager
            res.bet_returns.append(-1.0)
            bet_pnl = -wager

        # Record the rec-side gap for the fight just bet
        p_over_nv, p_under_nv = no_vig_probabilities(*odds_map[b["fight_id"]])
        rec_gap = p_win[idx] - p_over_nv if side == "OVER" else (1 - p_win[idx]) - p_under_nv
        gaps_rec.append(rec_gap)

        # Per-bet record (stripped from JSON unless retain_per_bet_records=True).
        # `market_p` is the no-vig probability on the side actually bet, so
        # `edge = model_p − market_p` is positive by construction (it's what
        # passed the edge gate).
        market_p_side = p_over_nv if side == "OVER" else p_under_nv
        res.bets.append({
            "fight_id": str(b["fight_id"]),
            "side": side,
            "model_p": float(p),
            "market_p": float(market_p_side),
            "edge": float(p - market_p_side),
            "kelly_frac_raw": float(f_kelly),
            "kelly_frac_applied": float(kelly_fraction * f_kelly),
            "stake": float(wager),
            "american_odds": int(odds),
            "won": int(win),
            "pnl": float(bet_pnl),
        })

        tail_y.append(int(win))
        tail_p.append(float(p))

    res.pnl = bankroll - start_bankroll

    if gaps_all:
        res.gap_all = float(np.mean(gaps_all))
    if gaps_rec:
        res.gap_rec = float(np.mean(gaps_rec))

    if len(tail_y) >= 50:
        try:
            res.tail_ece = float(compute_ece(np.asarray(tail_y), np.asarray(tail_p)))
        except Exception:
            res.tail_ece = None

    res.y_win = y_win
    res.fids = fids
    return res


def _bootstrap_roi_ci(
    returns: np.ndarray, n_resamples: int = 5000, alpha: float = 0.05
) -> tuple[float, float]:
    """Bootstrap CI on per-unit ROI. ``returns`` are per-bet net payoffs.

    Note: bets have equal 1-unit stake here; ROI = mean(returns). Actual
    Kelly-sized P/L is reported separately; the CI is on the bet-level
    return distribution.
    """
    if len(returns) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(returns), size=(n_resamples, len(returns)))
    means = returns[idx].mean(axis=1) * 100
    lo = float(np.quantile(means, alpha / 2))
    hi = float(np.quantile(means, 1 - alpha / 2))
    return lo, hi


def run_walk_forward(
    target: str = "over_2_5_rounds",
    model_type: str = "xgboost",
    start: str = "2021-01-01",
    end: str | None = None,
    save_path: str | None = None,
    blend: bool = False,
    retain_per_bet_records: bool = False,
) -> dict[str, Any]:
    from database.db import get_connection

    df = build_feature_matrix()
    df = impute_with_weight_class_averages(df)
    df = df.dropna(subset=[target]).copy()
    df[target] = df[target].astype(int)
    feature_cols = get_feature_columns(df)

    # Logistic needs NaN-free market cols; tree models are fine either way.
    # XGBoost / LightGBM here, so leave NaN.

    conn = get_connection()
    odds_map = _fetch_odds_map(conn, LINE_TYPE_MAP[target])
    conn.close()

    windows = quarterly_windows(start, end)
    results: list[WindowResult] = []

    # For blend mode we first run each window with alpha=1 (market-aware only)
    # while also training a blind sibling, then search alpha ∈ [0,1] on the
    # combined predictions for minimum size-weighted Brier. Finally we rerun
    # the *betting* loop with the blended probabilities at the chosen alpha.
    blind_feature_cols = None
    if blend:
        blind_cols_drop = set(get_market_feature_columns())
        blind_feature_cols = [c for c in feature_cols if c not in blind_cols_drop]

    for label, w_start, w_end in windows:
        train_df = df[df["event_date"] < w_start]
        win_df = df[(df["event_date"] >= w_start) & (df["event_date"] < w_end)]
        res = _run_window(
            train_df=train_df,
            win_df=win_df,
            feature_cols=feature_cols,
            target=target,
            model_type=model_type,
            odds_map=odds_map,
            edge_threshold=config.EDGE_THRESHOLD,
            kelly_fraction=config.KELLY_FRACTION,
            per_bet_cap=0.05,
            max_lines_per_fight=getattr(config, "MAX_LINES_PER_FIGHT", 2),
            blind_feature_cols=blind_feature_cols if blend else None,
            blend_alpha=1.0 if blend else None,  # first pass: aware only
        )
        res.label = label
        results.append(res)

    if blend:
        # Alpha grid search on size-weighted Brier
        alphas = np.linspace(0.0, 1.0, 21)
        best_alpha = 1.0
        best_brier = float("inf")
        for a in alphas:
            n_tot = 0
            brier_sum = 0.0
            for r in results:
                if r.p_blind is None or r.y_win is None:
                    continue
                p_blend = a * r.p_aware + (1 - a) * r.p_blind
                b = float(np.mean((p_blend - r.y_win) ** 2))
                brier_sum += len(r.y_win) * b
                n_tot += len(r.y_win)
            if n_tot == 0:
                continue
            b_avg = brier_sum / n_tot
            if b_avg < best_brier:
                best_brier = float(b_avg)
                best_alpha = float(a)
        print(
            f"[blend] best alpha={best_alpha:.2f}  "
            f"size-weighted Brier={best_brier:.4f}"
        )
        # Re-run windows with chosen alpha for the final betting loop
        results = []
        for label, w_start, w_end in windows:
            train_df = df[df["event_date"] < w_start]
            win_df = df[(df["event_date"] >= w_start) & (df["event_date"] < w_end)]
            res = _run_window(
                train_df=train_df,
                win_df=win_df,
                feature_cols=feature_cols,
                target=target,
                model_type=model_type,
                odds_map=odds_map,
                edge_threshold=config.EDGE_THRESHOLD,
                kelly_fraction=config.KELLY_FRACTION,
                per_bet_cap=0.05,
                max_lines_per_fight=getattr(config, "MAX_LINES_PER_FIGHT", 2),
                blind_feature_cols=blind_feature_cols,
                blend_alpha=best_alpha,
            )
            res.label = label
            results.append(res)

    return _aggregate_and_print(
        results,
        target,
        model_type,
        save_path,
        retain_per_bet_records=retain_per_bet_records,
    )


def _aggregate_and_print(
    results: list[WindowResult],
    target: str,
    model_type: str,
    save_path: str | None,
    retain_per_bet_records: bool = False,
) -> dict[str, Any]:
    from rich.console import Console
    from rich.table import Table

    console = Console()

    # Per-window table
    table = Table(title=f"Walk-forward — {target} / {model_type}")
    for col in ("window", "n", "odds", "AUC", "Brier", "ECE", "bets", "wins", "ROI",
                "gap_all", "gap_rec", "Δ"):
        table.add_column(col, justify="right")

    total_bets = 0
    total_wagered = 0.0
    total_pnl = 0.0
    all_returns: list[float] = []
    all_gaps_all: list[float] = []
    all_gaps_rec: list[float] = []
    all_briers: list[tuple[int, float]] = []  # (n, brier)
    all_eces: list[tuple[int, float]] = []

    for r in results:
        roi = (r.pnl / r.wagered * 100) if r.wagered else 0.0
        total_bets += r.n_bets
        total_wagered += r.wagered
        total_pnl += r.pnl
        all_returns.extend(r.bet_returns)
        if r.gap_all is not None:
            all_gaps_all.append((r.n_with_odds, r.gap_all))
        if r.gap_rec is not None:
            all_gaps_rec.append((r.n_bets, r.gap_rec))
        if r.brier is not None:
            all_briers.append((r.n_fights, r.brier))
        if r.ece is not None:
            all_eces.append((r.n_fights, r.ece))

        delta = (
            f"{(r.gap_rec - r.gap_all):+.3f}"
            if (r.gap_rec is not None and r.gap_all is not None)
            else "—"
        )
        table.add_row(
            r.label,
            str(r.n_fights),
            str(r.n_with_odds),
            f"{r.auc:.3f}" if r.auc is not None else "—",
            f"{r.brier:.4f}" if r.brier is not None else "—",
            f"{r.ece:.4f}" if r.ece is not None else "—",
            str(r.n_bets),
            str(r.wins),
            f"{roi:+.1f}%",
            f"{r.gap_all:+.3f}" if r.gap_all is not None else "—",
            f"{r.gap_rec:+.3f}" if r.gap_rec is not None else "—",
            delta,
        )

    console.print(table)

    # Aggregate
    def wavg(pairs: list[tuple[int, float]]) -> float | None:
        ws = sum(n for n, _ in pairs)
        if ws == 0:
            return None
        return sum(n * v for n, v in pairs) / ws

    agg_brier = wavg(all_briers)
    agg_ece = wavg(all_eces)
    agg_gap_all = wavg(all_gaps_all)
    agg_gap_rec = wavg(all_gaps_rec)

    overall_roi = (total_pnl / total_wagered * 100) if total_wagered else 0.0
    lo, hi = _bootstrap_roi_ci(np.asarray(all_returns, dtype=float))

    console.print("")
    console.print(f"[bold]Aggregate[/] — {target} / {model_type}")
    console.print(f"  windows:        {len(results)}")
    console.print(f"  fights with odds: {sum(r.n_with_odds for r in results)}")
    console.print(f"  bets:           {total_bets} (wins={sum(r.wins for r in results)})")
    console.print(f"  wagered:        ${total_wagered:,.0f}")
    console.print(f"  PnL:            ${total_pnl:+,.0f}  ROI={overall_roi:+.2f}%")
    console.print(
        f"  per-bet ROI 95% CI: [{lo:+.2f}%, {hi:+.2f}%] "
        f"(n={len(all_returns)} bets, 5000 bootstrap resamples)"
    )
    if lo < 0:
        console.print("  [bold red]NOT STATISTICALLY PROFITABLE[/] — CI lower bound < 0")
    else:
        console.print("  [bold green]Statistically profitable at 95%.[/]")

    console.print(
        f"  size-weighted Brier: {agg_brier:.4f}"
        if agg_brier is not None else "  Brier: n/a"
    )
    console.print(
        f"  size-weighted ECE:   {agg_ece:.4f}"
        if agg_ece is not None else "  ECE: n/a"
    )
    if agg_gap_all is not None and agg_gap_rec is not None:
        delta = agg_gap_rec - agg_gap_all
        console.print(
            f"  model-vs-close gap: all={agg_gap_all:+.3f}  "
            f"rec={agg_gap_rec:+.3f}  Δ={delta:+.3f}"
        )
        if delta < 0.01:
            console.print(
                "  [bold yellow]EDGE FILTER NOT DISCRIMINATING[/] — "
                "the edge gate is not finding meaningfully larger model-vs-close "
                "gaps than the unfiltered population. Rec should beat all by ≥0.01."
            )

    out = {
        "target": target,
        "model_type": model_type,
        "windows": [asdict(r) for r in results],
        "aggregate": {
            "n_windows": len(results),
            "n_bets": total_bets,
            "wagered": total_wagered,
            "pnl": total_pnl,
            "roi_pct": overall_roi,
            "roi_ci95_pct": [lo, hi],
            "brier_size_weighted": agg_brier,
            "ece_size_weighted": agg_ece,
            "gap_all_size_weighted": agg_gap_all,
            "gap_rec_size_weighted": agg_gap_rec,
            "gap_delta": (
                (agg_gap_rec - agg_gap_all)
                if (agg_gap_all is not None and agg_gap_rec is not None) else None
            ),
        },
    }
    if save_path:
        # Always strip per-row arrays used only for alpha tuning — these
        # are huge and never needed at analysis time.
        for w in out["windows"]:
            for k in ("p_aware", "p_blind", "y_win", "fids"):
                w.pop(k, None)
            # `bet_returns` is the simple per-unit return list. Keep when
            # retaining per-bet detail (it stays aligned with `bets`); drop
            # otherwise to preserve prior on-disk shape.
            if not retain_per_bet_records:
                w.pop("bet_returns", None)
                w.pop("bets", None)

        total_bets = sum(len(w.get("bets", [])) for w in out["windows"])
        print(
            f"  retained per-bet records: {retain_per_bet_records}, "
            f"N={total_bets}"
        )

        def _default(o):
            if isinstance(o, (np.floating, np.integer)):
                return o.item()
            if isinstance(o, np.ndarray):
                return o.tolist()
            raise TypeError(f"Not JSON-serializable: {type(o).__name__}")

        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(out, f, indent=2, default=_default)
        console.print(f"  saved to {save_path}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", default="over_2_5_rounds")
    ap.add_argument("--model", default="xgboost")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for the base learner.")
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--save", default=None,
                    help="Write per-window results JSON to this path.")
    ap.add_argument("--blend", action="store_true",
                    help="Train a market-blind sibling per window and blend "
                         "(P2.3). Alpha chosen by min size-weighted Brier on WF.")
    args = ap.parse_args()

    if args.seed != 42:
        _ORIG = _default_params

        def _patched_default_params(model_type: str):
            p = _ORIG(model_type)
            p["random_state"] = int(args.seed)
            return p

        globals()["_default_params"] = _patched_default_params

    run_walk_forward(
        target=args.target,
        model_type=args.model,
        start=args.start,
        end=args.end,
        save_path=args.save,
        blend=args.blend,
    )
