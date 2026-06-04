"""Sweep moneyline edge thresholds across multiple seeds.

Extends the existing single-seed sweep (`data/moneyline_edge_sweep.json` +
`data/moneyline_edge_sweep_high.json`, seed 42 only) to a finer grid +
5-seed average so the optimal gate is robust to LightGBM's seed
variance.

Reports per-threshold:
    * mean ROI across seeds and the worst-seed ROI
    * mean bootstrap-CI lower bound (the "is it positive?" metric)
    * mean n_bets / quarter (sample-size sanity)
    * mean max-drawdown (risk side)
    * a "Sharpe-ish" ratio = ROI / max_drawdown (more is better)
    * gap_rec_mean (the CLV-proxy on actual bets)

Usage:
    python -m scripts.sweep_moneyline_edge
    python -m scripts.sweep_moneyline_edge --start 2022-01-01 --out data/moneyline_edge_full_sweep.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console
from rich.table import Table

from moneyline.backtest import run_backtest
from moneyline.features.builder import build_moneyline_feature_matrix

console = Console()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--edges",
        nargs="+",
        type=float,
        default=[0.04, 0.05, 0.06, 0.07, 0.08, 0.09,
                 0.10, 0.11, 0.12, 0.13, 0.14, 0.15],
    )
    ap.add_argument(
        "--seeds", nargs="+", type=int,
        default=[17, 42, 101, 314, 2718],
    )
    ap.add_argument("--start", default="2022-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--preset", default="fundamentals")
    ap.add_argument("--out", default="data/moneyline_edge_full_sweep.json")
    args = ap.parse_args()

    console.print("[dim]Building feature matrix once (cached for all runs)…[/]")
    bundle = build_moneyline_feature_matrix()
    console.print(
        f"  rows={len(bundle.df)}  preset={args.preset}  "
        f"feature_cols={len(bundle.cols[args.preset])}"
    )

    rows: list[dict[str, Any]] = []
    for edge in args.edges:
        per_seed: list[dict[str, Any]] = []
        for seed in args.seeds:
            res = run_backtest(
                bundle,
                preset=args.preset,
                start=args.start,
                end=args.end,
                edge_threshold=edge,
                seed=seed,
            )
            per_seed.append(res)
            console.print(
                f"  edge={edge:.2f} seed={seed} n_bets={res['n_bets']} "
                f"ROI={res['roi_pct']:+.2f}% CI=[{res['roi_ci95_pct'][0]:+.1f},"
                f"{res['roi_ci95_pct'][1]:+.1f}] dd={res['max_drawdown_pct']:.1f}%"
            )

        rois = [r["roi_pct"] for r in per_seed]
        ci_los = [r["roi_ci95_pct"][0] for r in per_seed]
        n_bets = [r["n_bets"] for r in per_seed]
        dds = [r["max_drawdown_pct"] for r in per_seed]
        gaps = [r["gap_rec_mean"] or 0.0 for r in per_seed]

        agg = {
            "edge": edge,
            "n_seeds": len(per_seed),
            "roi_mean": statistics.mean(rois),
            "roi_min": min(rois),
            "roi_max": max(rois),
            "roi_std": statistics.stdev(rois) if len(rois) > 1 else 0.0,
            "ci_lo_mean": statistics.mean(ci_los),
            "ci_lo_min": min(ci_los),
            "n_bets_mean": statistics.mean(n_bets),
            "max_dd_mean": statistics.mean(dds),
            "gap_rec_mean": statistics.mean(gaps),
            # ROI-per-drawdown — higher is better risk-adjusted growth.
            "roi_over_dd": (
                statistics.mean(rois) / statistics.mean(dds)
                if statistics.mean(dds) > 0 else 0.0
            ),
            # Worst-seed CI lower bound — the conservative "did this clear
            # zero in the worst seed" question.
            "fraction_seeds_ci_above_zero": sum(
                1 for lo in ci_los if lo > 0
            ) / len(ci_los),
            "fraction_seeds_roi_positive": sum(
                1 for r in rois if r > 0
            ) / len(rois),
            "per_seed": [
                {"seed": s["seed"], "n_bets": s["n_bets"],
                 "roi_pct": s["roi_pct"], "ci": s["roi_ci95_pct"],
                 "max_dd": s["max_drawdown_pct"]}
                for s in per_seed
            ],
        }
        rows.append(agg)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, indent=2, default=float))
    console.print(f"\n[dim]Wrote {args.out}[/]")

    # Pretty summary table
    t = Table(title="Moneyline edge sweep — 5-seed averages", show_lines=False)
    for col in (
        "edge", "n_bets", "ROI mean", "ROI min", "ROI std",
        "CI lo mean", "max DD", "ROI/DD", "%seeds CI>0", "gap_rec",
    ):
        t.add_column(col, justify="right")
    for r in rows:
        t.add_row(
            f"{r['edge']:.2f}",
            f"{r['n_bets_mean']:.0f}",
            f"{r['roi_mean']:+.2f}",
            f"{r['roi_min']:+.2f}",
            f"{r['roi_std']:.2f}",
            f"{r['ci_lo_mean']:+.2f}",
            f"{r['max_dd_mean']:.1f}",
            f"{r['roi_over_dd']:.3f}",
            f"{r['fraction_seeds_ci_above_zero']*100:.0f}%",
            f"{r['gap_rec_mean']:+.3f}",
        )
    console.print(t)
    return 0


if __name__ == "__main__":
    sys.exit(main())
