"""Per-segment error analysis on the production WF backtest.

Slices the placed-bet records by:
    * year
    * weight class group (light/mid/heavy + women's)
    * 5-round flag (title fights / 5-round main events)
    * favorite price tier (close fav / heavy fav)
    * prior count buckets (3-5, 6-15, 16+)
    * actual finish method (KO/SUB/DEC/other)
    * model_p_side bucket (.55-.65, .65-.75, .75-.80)

For each segment reports n_bets, win rate, ROI, mean gap_rec.
Identifies "danger zones" where the model systematically loses.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

import config
from database.db import get_connection
from moneyline.features.builder import build_moneyline_feature_matrix
from moneyline.backtest import run_backtest
from moneyline.features.method import classify_method


def load_per_bet_records():
    """Run the production backtest and return per-bet records joined with
    fight context (weight class, scheduled_rounds, method, etc)."""
    bundle = build_moneyline_feature_matrix()
    bt = run_backtest(
        bundle, preset="fundamentals", start="2022-01-01",
        edge_threshold=0.10, edge_cap=0.80, min_priors=3, seed=42,
    )

    bets = []
    for w in bt["windows"]:
        for b in w.get("bets", []):
            b["window_label"] = w["label"]
            b["window_brier"] = w.get("brier")
            bets.append(b)

    if not bets:
        raise RuntimeError("No bets in backtest — re-run failed?")

    df = pd.DataFrame(bets)

    # Join on fight_id for context features.
    conn = get_connection()
    rows = conn.execute(
        """SELECT fight_id, event_date, weight_class, scheduled_rounds,
                  is_title_fight, is_main_event, method, winner_id,
                  fighter1_id, fighter2_id
             FROM fights"""
    ).fetchall()
    conn.close()
    fight_ctx = pd.DataFrame([dict(r) for r in rows])
    df = df.merge(fight_ctx, on="fight_id", how="left")

    # Add derived columns.
    df["year"] = df["event_date"].str[:4]
    df["finish_class"] = df["method"].map(classify_method)
    df["wc_group"] = df["weight_class"].map(_wc_group)
    df["is_5_round"] = (df["scheduled_rounds"] == 5).astype(int)
    df["fav_tier"] = df["close_p"].map(_fav_tier)
    df["model_p_bucket"] = df["model_p"].map(_model_p_bucket)
    return df


def _wc_group(wc: str) -> str:
    if wc is None:
        return "unknown"
    s = wc.lower()
    if "women" in s:
        return "womens"
    if any(k in s for k in ("flyweight", "bantamweight", "featherweight")):
        return "light"
    if any(k in s for k in ("lightweight", "welterweight")):
        return "mid"
    return "heavy"


def _fav_tier(close_p: float) -> str:
    if close_p < 0.55:
        return "pickem<0.55"
    if close_p < 0.65:
        return "moderate_fav<0.65"
    if close_p < 0.75:
        return "fav<0.75"
    return "heavy_fav>0.75"


def _model_p_bucket(p: float) -> str:
    if p < 0.55:
        return "low"
    if p < 0.65:
        return "0.55-0.65"
    if p < 0.75:
        return "0.65-0.75"
    return "0.75-0.80"


def _agg(group: pd.DataFrame) -> dict:
    n = len(group)
    wins = int(group["won"].sum())
    wagered = float(group["stake"].sum())
    pnl = float(group["pnl"].sum())
    edge = float(group["edge"].mean())
    return {
        "n_bets": int(n),
        "wins": wins,
        "win_rate": wins / n if n else None,
        "pnl": pnl,
        "wagered": wagered,
        "roi_pct": (pnl / wagered * 100) if wagered else None,
        "mean_edge_at_bet": edge,
        "mean_model_p": float(group["model_p"].mean()),
    }


def slice_report(df: pd.DataFrame, by: str, min_n: int = 5) -> pd.DataFrame:
    rows = []
    for k, g in df.groupby(by, dropna=False):
        if len(g) < min_n:
            continue
        a = _agg(g)
        a[by] = k
        rows.append(a)
    return pd.DataFrame(rows).sort_values("roi_pct")


def print_slice(df: pd.DataFrame, by: str, label: str | None = None) -> None:
    label = label or by
    rep = slice_report(df, by)
    if rep.empty:
        return
    print(f"\n=== Slice by {label} ===")
    cols = [by, "n_bets", "wins", "win_rate", "pnl", "roi_pct",
            "mean_edge_at_bet", "mean_model_p"]
    rep = rep[cols]
    for _, r in rep.iterrows():
        wr_str = f"{r['win_rate']:.1%}" if r['win_rate'] is not None else "-"
        roi_str = f"{r['roi_pct']:+.1f}%" if r['roi_pct'] is not None else "-"
        n_bets = int(r['n_bets']); wins = int(r['wins'])
        print(f"  {str(r[by]):20s}  n={n_bets:3d}  W={wins:3d}  "
              f"WR={wr_str:>6s}  PnL=${r['pnl']:+8.0f}  ROI={roi_str:>8s}  "
              f"edge_avg={r['mean_edge_at_bet']:+.3f}  p_avg={r['mean_model_p']:.3f}")


def main():
    df = load_per_bet_records()
    print(f"\nProduction backtest — {len(df)} placed bets at edge=0.10, "
          f"≥3 priors, 1/6 Kelly, seed 42")
    print(f"Aggregate: PnL ${df['pnl'].sum():+,.0f}  "
          f"ROI {df['pnl'].sum()/df['stake'].sum()*100:+.2f}%  "
          f"WR {df['won'].mean():.1%}")

    print_slice(df, "year")
    print_slice(df, "wc_group", label="weight-class group")
    print_slice(df, "is_5_round", label="5-round indicator")
    print_slice(df, "fav_tier", label="favorite price tier")
    print_slice(df, "model_p_bucket", label="model_p bucket")
    print_slice(df, "side", label="bet side (FAV/DOG)")
    print_slice(df, "finish_class", label="actual finish method")

    # Loss-only sub-analysis: among LOSING bets, where do they cluster?
    losses = df[df["won"] == 0]
    print(f"\n=== Losing bets only (n={len(losses)}) — distribution by segment ===")
    for col in ("year", "wc_group", "fav_tier", "finish_class", "is_5_round", "side"):
        counts = losses[col].value_counts(dropna=False)
        share = counts / len(losses)
        print(f"\n  {col}:")
        for k, v in counts.items():
            print(f"    {str(k):20s}  n={v:3d}  share={share[k]:.1%}")

    # Save full per-bet table
    df.to_csv("data/moneyline_segment_analysis.csv", index=False)
    print(f"\nsaved per-bet table → data/moneyline_segment_analysis.csv")


if __name__ == "__main__":
    main()
