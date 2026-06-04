"""Walk-forward A/B: moneyline `fundamentals` vs `fundamentals + drift`.

Compares the existing fundamentals preset (market + lean age) against
the same preset extended with the line-movement features now exposed by
``moneyline.features.microstructure``:

    open_to_close_drift_fav, t24h_to_close_drift_fav,
    line_movement_magnitude, has_movement_data.

Reports size-weighted Brier / log-loss / ECE, and a paired-window
brier-improvement |z|, so we can decide whether the drift signal earns
its place in the production preset.

Usage:
    python -m scripts.wf_drift_features_ab
    python -m scripts.wf_drift_features_ab --start 2024-01-01
    python -m scripts.wf_drift_features_ab --out data/wf_drift_ab.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console
from rich.table import Table

from moneyline.features.builder import build_moneyline_feature_matrix
from moneyline.walk_forward import (
    aggregate,
    run_walk_forward,
)

console = Console()


def _paired_brier_z(results_a: list, results_b: list) -> dict[str, Any]:
    """Paired-window Brier delta and a rough z-score.

    Walks matched window labels (assumes same start/end across both).
    """
    by_label_a = {r.label: r for r in results_a}
    by_label_b = {r.label: r for r in results_b}
    common = sorted(set(by_label_a) & set(by_label_b))
    diffs: list[float] = []
    for lab in common:
        diffs.append(by_label_b[lab].brier - by_label_a[lab].brier)
    if not diffs:
        return {"n_windows": 0}
    arr = np.array(diffs, dtype=float)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    z = mean / (std / math.sqrt(len(arr))) if std > 0 else None
    return {
        "n_windows": len(arr),
        "mean_brier_delta_b_minus_a": mean,
        "std": std,
        "z": z,
        "n_b_better": int((arr < 0).sum()),
        "n_a_better": int((arr > 0).sum()),
    }


def _print_summary(label: str, agg: dict[str, Any]) -> None:
    console.print(f"\n[bold]{label}[/]")
    console.print(
        f"  windows={agg.get('n_windows')}  n_val={agg.get('n_val_total')}  "
        f"brier={_fmt(agg.get('brier'))}  log_loss={_fmt(agg.get('log_loss'))}  "
        f"ece={_fmt(agg.get('ece'))}"
    )


def _fmt(v: Any) -> str:
    if v is None:
        return "—"
    return f"{v:.4f}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument(
        "--cluster-cutoff", default="2022-01-01",
        help="Style-cluster fit cutoff (per moneyline.features.builder).",
    )
    ap.add_argument("--out", default="data/wf_drift_ab.json")
    args = ap.parse_args()

    console.print(
        "[dim]Building moneyline feature matrix "
        "(this includes the new microstructure features)…[/]"
    )
    bundle = build_moneyline_feature_matrix(
        cluster_fit_cutoff=args.cluster_cutoff
    )
    df = bundle.df

    fundamentals_cols = bundle.cols["fundamentals"]
    full_cols = bundle.cols["full"]
    drift_cols = [c for c in full_cols if c not in fundamentals_cols]
    console.print(
        f"  rows={len(df)}  fundamentals_cols={len(fundamentals_cols)}  "
        f"drift_cols={drift_cols}"
    )

    # Sanity check — at least some rows should have movement data, else
    # the new preset is identical to fundamentals (zeros).
    if "has_movement_data" in df.columns:
        n_with = int(df["has_movement_data"].sum())
        console.print(
            f"  rows with movement data: {n_with}/{len(df)} "
            f"({100 * n_with / max(1, len(df)):.1f}%)"
        )

    console.print("\n[bold]A: fundamentals[/]")
    res_a = run_walk_forward(
        df, fundamentals_cols, start=args.start, end=args.end,
    )
    agg_a = aggregate(res_a)
    _print_summary("A: fundamentals", agg_a)

    console.print("\n[bold]B: fundamentals + drift[/]")
    res_b = run_walk_forward(
        df, full_cols, start=args.start, end=args.end,
    )
    agg_b = aggregate(res_b)
    _print_summary("B: fundamentals + drift", agg_b)

    paired = _paired_brier_z(res_a, res_b)
    console.print("\n[bold]Paired comparison (B − A)[/]")
    console.print(
        f"  windows_matched={paired.get('n_windows')}  "
        f"mean_brier_delta={_fmt(paired.get('mean_brier_delta_b_minus_a'))}  "
        f"z={_fmt(paired.get('z'))}  "
        f"B_better={paired.get('n_b_better')}  "
        f"A_better={paired.get('n_a_better')}"
    )

    out = {
        "start": args.start,
        "end": args.end,
        "drift_cols": drift_cols,
        "n_rows": int(len(df)),
        "n_with_movement_data": int(
            df.get("has_movement_data", []).sum()
        ) if "has_movement_data" in df.columns else 0,
        "fundamentals": agg_a,
        "fundamentals_with_drift": agg_b,
        "paired": paired,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, default=float))
    console.print(f"\n[dim]Wrote {args.out}[/]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
