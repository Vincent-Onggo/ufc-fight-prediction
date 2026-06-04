"""Feature-source ranking via TreeSHAP.

Trains a single XGBoost head on the full odds-era data (the same
configuration as the walk-forward inner model), runs TreeSHAP on a
held-out sample, and buckets mean |SHAP| by feature-source category:

    * ``market``  — sportsbook-derived (``market_*``)
    * ``cardio``  — per-round pace / fatigue (``cardio_*``, ``f[12]_cardio_*``,
                    ``diff_cardio_*``)
    * ``venue``   — venue / commission (``venue_*``, ``commission_*``,
                    ``is_international_card``)
    * ``style``   — style vectors + matchup interactions (``*_style_*``,
                    ``style_clash_score``, ``style_distance_advantage``,
                    ``stance_*``)
    * ``recency`` — recency-weighted rates (``*recent*``, ``*last_3*``,
                    ``days_since_last_fight``)
    * ``referee`` — referee aggregates (``referee_*``)
    * ``base``    — base fighter features (everything else)

Prints: total |SHAP| attribution per bucket (% of absolute attribution),
top-10 features per bucket, and the top-20 features overall.

Usage
-----
    python -m scripts.feature_source_ranking
    python -m scripts.feature_source_ranking --save data/feature_source_ranking.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, ".")

from features.engineer import (
    build_feature_matrix,
    get_feature_columns,
    impute_with_weight_class_averages,
)
from models.train_over_under import (
    _create_model,
    _default_params,
    compute_sample_weights,
)


def _bucket(col: str) -> str:
    c = col.lower()
    # Market
    if c.startswith("market_"):
        return "market"
    # Cardio
    if "cardio" in c:
        return "cardio"
    # Venue / commission
    if c.startswith("venue_") or c.startswith("commission_") or c == "is_international_card":
        return "venue"
    # Referee
    if c.startswith("referee_"):
        return "referee"
    # Style
    if "style" in c or c.startswith("stance_"):
        return "style"
    # Recency
    if "recent" in c or "last_3" in c or c == "days_since_last_fight" or c.endswith("_days_since_last_fight"):
        return "recency"
    return "base"


def run_shap_ranking(
    target: str = "over_2_5_rounds",
    model_type: str = "xgboost",
    start: str = "2015-01-01",
    end: str | None = None,
    sample_size: int = 2000,
    save_path: str | None = None,
) -> dict:
    from rich.console import Console
    from rich.table import Table
    import shap

    console = Console()
    console.print(f"[bold]Feature-source ranking — {target}/{model_type}[/]")

    df = build_feature_matrix()
    df = impute_with_weight_class_averages(df)
    df = df.dropna(subset=[target]).copy()
    df[target] = df[target].astype(int)
    feature_cols = get_feature_columns(df)

    # Train on everything before the latest quarter so SHAP reflects the
    # production-side regime rather than peeking at the test tail.
    df = df[df["event_date"] >= start]
    if end:
        df = df[df["event_date"] < end]
    df = df.sort_values("event_date").reset_index(drop=True)
    split = int(len(df) * 0.9)
    tr, te = df.iloc[:split], df.iloc[split:]
    console.print(f"  train={len(tr)} sample_eval={len(te)} features={len(feature_cols)}")

    params = _default_params(model_type)
    model = _create_model(model_type, params)
    X_tr = tr[feature_cols].values
    y_tr = tr[target].astype(int).values
    w_tr = compute_sample_weights(tr["event_date"])
    model.fit(X_tr, y_tr, sample_weight=w_tr)

    # Restrict SHAP to a random sample (TreeSHAP is cheap on XGB but the
    # attribution aggregation is over |SHAP| per row, so sample size just
    # sets variance, not bias).
    rng = np.random.default_rng(42)
    n = min(sample_size, len(te))
    idx = rng.choice(len(te), size=n, replace=False)
    X_eval = te.iloc[idx][feature_cols].values

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_eval)
    if isinstance(shap_values, list):  # some explainer versions return list
        shap_values = shap_values[1]

    mean_abs = np.abs(shap_values).mean(axis=0)
    imp = pd.DataFrame({
        "feature": feature_cols,
        "mean_abs_shap": mean_abs,
        "bucket": [_bucket(c) for c in feature_cols],
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    total = imp["mean_abs_shap"].sum()
    bucket_sum = imp.groupby("bucket", sort=False)["mean_abs_shap"].sum()
    bucket_share = (bucket_sum / total).sort_values(ascending=False)
    bucket_cnt = imp.groupby("bucket", sort=False).size()

    # Bucket table
    btab = Table(title="Feature-source attribution (mean |SHAP|)")
    for col in ("bucket", "n_features", "sum_|SHAP|", "share_pct", "top_feature"):
        btab.add_column(col, justify="right")
    for b, share in bucket_share.items():
        top = imp[imp["bucket"] == b].iloc[0]
        btab.add_row(
            b,
            str(int(bucket_cnt[b])),
            f"{bucket_sum[b]:.4f}",
            f"{share*100:.1f}%",
            f"{top['feature']} ({top['mean_abs_shap']:.4f})",
        )
    console.print(btab)

    # Top-20 overall
    otab = Table(title="Top-20 features overall")
    for col in ("rank", "feature", "bucket", "|SHAP|"):
        otab.add_column(col, justify="right")
    for i, r in imp.head(20).iterrows():
        otab.add_row(str(i + 1), r["feature"], r["bucket"], f"{r['mean_abs_shap']:.4f}")
    console.print(otab)

    out = {
        "target": target,
        "model_type": model_type,
        "n_train": int(len(tr)),
        "n_eval": int(n),
        "buckets": {
            b: {
                "n_features": int(bucket_cnt[b]),
                "sum_abs_shap": float(bucket_sum[b]),
                "share": float(bucket_share[b]),
                "top_5": imp[imp["bucket"] == b].head(5)[
                    ["feature", "mean_abs_shap"]
                ].to_dict(orient="records"),
            }
            for b in bucket_share.index
        },
        "top_overall": imp.head(30).to_dict(orient="records"),
    }

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(out, f, indent=2, default=lambda o: float(o) if isinstance(o, (np.floating, np.float32, np.float64)) else o)
        console.print(f"Saved ranking to {save_path}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", default="over_2_5_rounds")
    ap.add_argument("--model", default="xgboost")
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--sample", type=int, default=2000)
    ap.add_argument("--save", default="data/feature_source_ranking.json")
    args = ap.parse_args()
    run_shap_ranking(
        target=args.target,
        model_type=args.model,
        start=args.start,
        end=args.end,
        sample_size=args.sample,
        save_path=args.save,
    )
