"""Feature correlation / VIF audit.

Surfaces redundant feature pairs (|ρ| > 0.9) and multicollinearity hot
spots (VIF > 10) in the current feature matrix. Intent: before
adding the market-blind ensemble (P2.3) we need to know which features
are effectively the market rephrased — otherwise the "market-blind"
branch still sees the market.

Usage:
    python -m scripts.feature_audit              # full matrix
    python -m scripts.feature_audit --market-only   # only market_*

Output: printed table + ``data/feature_audit.json`` summary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from features.engineer import build_feature_matrix


EXCLUDE_COLS = {
    "fight_id", "event_date", "fighter1_id", "fighter2_id", "weight_class",
    "total_time_seconds", "finish_round", "method", "scheduled_rounds",
    "goes_to_decision", "over_1_5_rounds", "over_2_5_rounds",
    "over_3_5_rounds", "over_4_5_rounds",
    "f1_has_history", "f2_has_history",
}


def _compute_vif(x: pd.DataFrame) -> pd.Series:
    """Cheap VIF via 1/(1-R^2) with numpy.linalg.lstsq per column."""
    x = x.dropna().astype(float)
    if len(x) < 50:
        return pd.Series(dtype=float)
    cols = list(x.columns)
    vifs: dict[str, float] = {}
    x_np = x.values
    for i, col in enumerate(cols):
        y = x_np[:, i]
        others = np.delete(x_np, i, axis=1)
        # Guard: if std is 0, skip.
        if y.std() == 0:
            vifs[col] = float("nan")
            continue
        # OLS: y = others @ beta. R^2 = 1 - SSE/SST.
        beta, *_ = np.linalg.lstsq(others, y, rcond=None)
        pred = others @ beta
        sse = float(np.sum((y - pred) ** 2))
        sst = float(np.sum((y - y.mean()) ** 2))
        r2 = 1 - sse / sst if sst > 0 else 0.0
        vifs[col] = float(1.0 / (1.0 - r2)) if r2 < 0.9999 else float("inf")
    return pd.Series(vifs).sort_values(ascending=False)


def audit(market_only: bool = False) -> dict:
    df = build_feature_matrix()

    # Only fights with market odds so correlations are meaningful; otherwise
    # market features are NaN for most rows and ρ collapses.
    if "market_has_any_odds" in df.columns:
        df = df[df["market_has_any_odds"] == 1].copy()

    cols = [c for c in df.columns if c not in EXCLUDE_COLS]
    if market_only:
        cols = [c for c in cols if c.startswith("market_")]

    # Numeric only; drop columns that are all-NaN on this subset.
    x = df[cols].select_dtypes(include=[np.number])
    x = x.loc[:, x.notna().sum() > 0]
    x = x.fillna(x.median(numeric_only=True))
    x = x.loc[:, x.std() > 0]

    print(f"[audit] rows={len(x)}  cols={x.shape[1]}  market_only={market_only}")

    # Correlation matrix → upper triangle pairs where |ρ| > 0.9.
    corr = x.corr().abs()
    iu = np.triu_indices_from(corr.values, k=1)
    pairs = []
    for i, j in zip(*iu):
        rho = corr.values[i, j]
        if rho > 0.9:
            pairs.append((corr.index[i], corr.columns[j], float(rho)))
    pairs.sort(key=lambda t: t[2], reverse=True)

    print(f"\nHigh-correlation pairs (|rho| > 0.9):  {len(pairs)}")
    for a, b, rho in pairs[:40]:
        print(f"  {rho:.3f}  {a:<40s}  {b}")
    if len(pairs) > 40:
        print(f"  ... {len(pairs) - 40} more")

    # VIF (only run on the market subset — whole matrix is O(n^3) solves).
    vif_cols = [c for c in x.columns if c.startswith("market_")]
    if not market_only:
        # Also include the big suspects for a wider VIF pass.
        candidates = [c for c in x.columns if any(
            c.startswith(p) for p in ("market_", "diff_recent_", "f1_recent_", "f2_recent_")
        )]
        vif_cols = candidates[:30]  # cap — VIF is O(n^3) in col count
    vifs = _compute_vif(x[vif_cols])
    print("\nVIF hotspots (> 10):")
    high_vif = vifs[vifs > 10].head(30)
    for name, v in high_vif.items():
        print(f"  {v:8.2f}  {name}")
    if high_vif.empty:
        print("  (none)")

    out = {
        "n_rows": int(len(x)),
        "n_cols": int(x.shape[1]),
        "high_corr_pairs": [(a, b, rho) for a, b, rho in pairs],
        "vif": {k: float(v) for k, v in vifs.to_dict().items()},
    }
    Path("data").mkdir(exist_ok=True)
    with open("data/feature_audit.json", "w") as fp:
        json.dump(out, fp, indent=2)
    print("\nSaved → data/feature_audit.json")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--market-only", action="store_true")
    args = p.parse_args()
    audit(market_only=args.market_only)


if __name__ == "__main__":
    main()
