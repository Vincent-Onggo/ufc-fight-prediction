"""Re-score saved backtests by bankroll *growth*, not per-bet ROI.

Motivation
----------
Every tuning decision in this project (edge gate, Kelly fraction, caps) was
picked to maximize *per-bet ROI* or *ROI/drawdown*. Those are the right
metrics if the goal is "profit per dollar staked." They are the WRONG metric
if the goal is "make the bankroll grow as fast as possible."

Growth is the geometric (log-wealth) growth rate. It rewards *frequency* as
well as edge: a looser gate that bets more often at lower per-bet ROI can
compound faster than a strict gate that bets rarely at high ROI, as long as
each bet stays positive-EV and you re-stake the winnings.

This tool replays the exact bet-by-bet outcomes already stored in a backtest
JSON, under sequential compounding, for a grid of (edge gate x Kelly fraction)
settings, and reports for each cell:

    * terminal bankroll  (start 10,000, sequential compounding)
    * total log-growth   = ln(final / start)   <- the growth objective
    * ROI                = pnl / wagered        <- the old objective
    * max drawdown
    * n_bets

It then prints the GROWTH-optimal cell and the ROI-optimal cell side by side.
When they differ, the ROI-optimal setting is leaving growth on the table.

Limitation
----------
This can only *raise* the edge gate above whatever gate the source backtest
already used — it can't recover bets the source run filtered out. To explore
LOOSER gates, first generate a loose-gate candidate pool, e.g.:

    python -m moneyline.backtest --edge 0.05 --seed 42 \
        --save data/moneyline_loose_pool.json

then re-score that file. The tool prints the minimum edge present in the data
so you know how far down you can sweep.

Usage
-----
    # Re-score the shipped 5-year moneyline backtest
    python -m scripts.growth_rescore --files data/backtest_5yr_shipped.json

    # Pool several seeds (averages growth/ROI across them per grid cell)
    python -m scripts.growth_rescore \
        --files data/backtest_5yr_shipped.json data/backtest_3yr_shipped.json

    # Custom grid + save
    python -m scripts.growth_rescore --files data/backtest_5yr_shipped.json \
        --edges 0.10 0.12 0.14 --kelly 0.0833 0.1667 0.25 0.3333 \
        --save data/growth_rescore.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Any

from predict.kelly import american_to_decimal

START_BANKROLL = 10_000.0
PER_BET_CAP = 0.05  # matches moneyline.backtest's bankroll*0.05 stake cap
DEFAULT_CAP = 0.80  # edge cap (model_p ceiling), matches production


def _extract_bets(path: str) -> dict[str, list[dict[str, Any]]]:
    """Return {scenario_name: [bet, ...]} from a backtest JSON.

    A "scenario" is one (file, preset) run; bets are returned in
    chronological order (windows are chronological; bets within a window
    are stored in betting order). Each bet dict carries at least
    model_p, close_p, edge, odds, won.
    """
    with open(path) as f:
        blob = json.load(f)

    runs = blob.get("runs", blob)  # tolerate a bare run dict
    scenarios: dict[str, list[dict[str, Any]]] = {}
    base = os.path.splitext(os.path.basename(path))[0]
    for preset, run in runs.items():
        windows = run.get("windows", []) if isinstance(run, dict) else []
        bets: list[dict[str, Any]] = []
        for w in windows:
            for bet in w.get("bets", []):
                bets.append(bet)
        if bets:
            scenarios[f"{base}:{preset}"] = bets
    return scenarios


def _simulate(
    bets: list[dict[str, Any]],
    *,
    edge_gate: float,
    kelly_frac: float,
    cap: float,
) -> dict[str, float]:
    """Replay bets under sequential compounding for one setting."""
    bankroll = START_BANKROLL
    peak = bankroll
    max_dd = 0.0
    wagered = 0.0
    pnl = 0.0
    n = 0

    for bet in bets:
        edge = float(bet["edge"])
        p = float(bet["model_p"])
        if edge < edge_gate or p > cap:
            continue
        dec = american_to_decimal(int(bet["odds"]))
        b = dec - 1.0
        if b <= 0:
            continue
        f_kelly = max(0.0, (p * b - (1.0 - p)) / b)
        stake = min(bankroll * kelly_frac * f_kelly, bankroll * PER_BET_CAP)
        if stake < 1.0:
            continue

        if int(bet["won"]) == 1:
            bankroll += stake * b
            pnl += stake * b
        else:
            bankroll -= stake
            pnl -= stake
        wagered += stake
        n += 1
        peak = max(peak, bankroll)
        if peak > 0:
            max_dd = max(max_dd, (peak - bankroll) / peak)

    log_growth = math.log(bankroll / START_BANKROLL) if bankroll > 0 else float("-inf")
    return {
        "final_bankroll": bankroll,
        "log_growth": log_growth,
        "growth_per_bet": (log_growth / n) if n else 0.0,
        "roi_pct": (pnl / wagered * 100.0) if wagered else 0.0,
        "max_dd_pct": max_dd * 100.0,
        "n_bets": n,
    }


def rescore(
    scenarios: dict[str, list[dict[str, Any]]],
    edges: list[float],
    kellys: list[float],
    cap: float,
) -> list[dict[str, Any]]:
    """Average each grid cell's metrics across all scenarios (seeds/files)."""
    cells: list[dict[str, Any]] = []
    for g in edges:
        for k in kellys:
            per_scenario = [
                _simulate(bets, edge_gate=g, kelly_frac=k, cap=cap)
                for bets in scenarios.values()
            ]
            # Mean across scenarios. log_growth is the growth objective; we
            # average it (mean terminal log-wealth = the quantity Kelly
            # maximizes in expectation).
            cells.append({
                "edge_gate": g,
                "kelly_frac": k,
                "mean_log_growth": _mean(per_scenario, "log_growth"),
                "mean_growth_per_bet": _mean(per_scenario, "growth_per_bet"),
                "mean_roi_pct": _mean(per_scenario, "roi_pct"),
                "mean_max_dd_pct": _mean(per_scenario, "max_dd_pct"),
                "mean_n_bets": _mean(per_scenario, "n_bets"),
                "mean_final_bankroll": _mean(per_scenario, "final_bankroll"),
            })
    return cells


def _mean(dicts: list[dict[str, float]], key: str) -> float:
    vals = [d[key] for d in dicts]
    return sum(vals) / len(vals) if vals else 0.0


def _min_edge(scenarios: dict[str, list[dict[str, Any]]]) -> float:
    edges = [float(b["edge"]) for bets in scenarios.values() for b in bets]
    return min(edges) if edges else float("nan")


def _print_table(cells: list[dict[str, Any]]) -> None:
    hdr = (
        f"{'edge':>6} {'kelly':>7} {'log_growth':>11} {'final$':>11} "
        f"{'ROI%':>8} {'maxDD%':>8} {'n_bets':>7} {'growth/bet':>11}"
    )
    print(hdr)
    print("-" * len(hdr))
    for c in cells:
        print(
            f"{c['edge_gate']:>6.3f} {c['kelly_frac']:>7.4f} "
            f"{c['mean_log_growth']:>11.4f} {c['mean_final_bankroll']:>11,.0f} "
            f"{c['mean_roi_pct']:>8.2f} {c['mean_max_dd_pct']:>8.1f} "
            f"{c['mean_n_bets']:>7.0f} {c['mean_growth_per_bet']:>11.5f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--files", nargs="+", required=True,
                    help="Backtest JSON(s) with per-bet detail. Multiple "
                         "files/seeds are averaged per grid cell.")
    ap.add_argument("--edges", nargs="+", type=float,
                    default=[0.10, 0.11, 0.12, 0.14, 0.16],
                    help="Edge gates to sweep.")
    ap.add_argument("--kelly", nargs="+", type=float,
                    default=[1/12, 1/6, 1/4, 1/3, 1/2],
                    help="Kelly fractions to sweep.")
    ap.add_argument("--cap", type=float, default=DEFAULT_CAP,
                    help="Edge cap (model_p ceiling). Default 0.80.")
    ap.add_argument("--save", default=None, help="Write full grid JSON here.")
    args = ap.parse_args()

    scenarios: dict[str, list[dict[str, Any]]] = {}
    for path in args.files:
        scenarios.update(_extract_bets(path))
    if not scenarios:
        raise SystemExit("No bets found in the given files.")

    min_edge = _min_edge(scenarios)
    n_total = sum(len(b) for b in scenarios.values())
    print(f"Loaded {len(scenarios)} scenario(s), {n_total} candidate bets total.")
    print(f"Minimum edge present in data: {min_edge:.4f} "
          f"(can only sweep gates >= this; see module docstring to go lower).\n")

    # Don't sweep gates below what the data supports — they'd be identical
    # to the lowest feasible gate and give a false floor.
    feasible = [g for g in args.edges if g >= min_edge - 1e-9]
    dropped = [g for g in args.edges if g < min_edge - 1e-9]
    if dropped:
        print(f"(skipping gates below data floor: {dropped})\n")

    cells = rescore(scenarios, feasible, sorted(args.kelly), args.cap)
    _print_table(cells)

    growth_best = max(cells, key=lambda c: c["mean_log_growth"])
    roi_best = max(cells, key=lambda c: c["mean_roi_pct"])

    print("\n" + "=" * 60)
    print("GROWTH-optimal cell (maximizes ln(final/start)):")
    print(f"  edge={growth_best['edge_gate']:.3f}  kelly={growth_best['kelly_frac']:.4f}"
          f"  ->  log_growth={growth_best['mean_log_growth']:.4f}"
          f"  final=${growth_best['mean_final_bankroll']:,.0f}"
          f"  ROI={growth_best['mean_roi_pct']:.2f}%"
          f"  maxDD={growth_best['mean_max_dd_pct']:.1f}%"
          f"  n={growth_best['mean_n_bets']:.0f}")
    print("ROI-optimal cell (maximizes per-bet ROI — the OLD objective):")
    print(f"  edge={roi_best['edge_gate']:.3f}  kelly={roi_best['kelly_frac']:.4f}"
          f"  ->  log_growth={roi_best['mean_log_growth']:.4f}"
          f"  final=${roi_best['mean_final_bankroll']:,.0f}"
          f"  ROI={roi_best['mean_roi_pct']:.2f}%"
          f"  maxDD={roi_best['mean_max_dd_pct']:.1f}%"
          f"  n={roi_best['mean_n_bets']:.0f}")
    if (growth_best["edge_gate"], growth_best["kelly_frac"]) != (
            roi_best["edge_gate"], roi_best["kelly_frac"]):
        lift = growth_best["mean_final_bankroll"] - roi_best["mean_final_bankroll"]
        print(f"\n  -> They DIFFER. Tuning for ROI leaves ~${lift:,.0f} of terminal")
        print(f"     bankroll on the table vs the growth-optimal setting (on this data).")
    else:
        print("\n  -> They agree on this data.")
    print("=" * 60)

    if args.save:
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        with open(args.save, "w") as f:
            json.dump({
                "files": args.files,
                "cap": args.cap,
                "min_edge_in_data": min_edge,
                "grid": cells,
                "growth_optimal": growth_best,
                "roi_optimal": roi_best,
            }, f, indent=2)
        print(f"\nsaved -> {args.save}")


if __name__ == "__main__":
    main()
