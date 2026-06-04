"""Phase 1 diagnostic for style_clash_score.

Read-only. Computes distribution + decile breakdowns from the cached
feature matrix and pulls example fights from top / bottom deciles for
eyeball checking.
"""

import numpy as np
import pandas as pd

from database.db import get_connection
from features.engineer import build_feature_matrix


def main():
    df = build_feature_matrix()
    print(f"\nMatrix: {len(df)} rows, {len(df.columns)} cols")

    df = df.dropna(subset=["style_clash_score"]).copy()
    print(f"Rows with non-null style_clash_score: {len(df)}")

    s = df["style_clash_score"].astype(float)
    print(f"\nDistribution:")
    print(f"  mean   = {s.mean():+.4f}")
    print(f"  std    = {s.std():.4f}")
    print(f"  min    = {s.min():+.4f}")
    print(f"  max    = {s.max():+.4f}")
    for q in (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99):
        print(f"  q{int(100*q):>3d}    = {s.quantile(q):+.4f}")

    # Pos/neg ratio
    pos = (s > 0).sum()
    neg = (s < 0).sum()
    zero = (s == 0).sum()
    print(f"\n  positive (formula says striker-vs-striker): "
          f"{pos} ({100*pos/len(s):.1f}%)")
    print(f"  negative (formula says grappler-vs-grappler): "
          f"{neg} ({100*neg/len(s):.1f}%)")
    print(f"  exactly zero:                                  "
          f"{zero} ({100*zero/len(s):.1f}%)")

    # ASCII histogram
    counts, edges = np.histogram(s, bins=30)
    print(f"\nHistogram (30 bins, max bar {max(counts)}):")
    max_c = max(counts) or 1
    for c, lo, hi in zip(counts, edges[:-1], edges[1:]):
        bar = "#" * int(60 * c / max_c)
        marker = "  <-- 0" if lo <= 0 <= hi else ""
        print(f"  [{lo:+8.2f}, {hi:+8.2f})  {c:5d}  {bar}{marker}")

    # ------------------------------------------------------------------
    # Decile breakdown — average grappling and striking inputs across
    # both fighters in each decile.
    # ------------------------------------------------------------------
    df["decile"] = pd.qcut(s, 10, labels=False, duplicates="drop")
    cols = [
        "td_rate", "ground_pct", "distance_pct", "sub_rate",
        "striking_rate", "ctrl_per_fight",
    ]
    style_cols = []
    for c in cols:
        for prefix in ("f1_style_", "f2_style_"):
            if (prefix + c) in df.columns:
                style_cols.append(prefix + c)

    print(f"\nDecile breakdown (avg of f1 and f2 style inputs per decile):")
    print(f"{'decile':>6s} {'n':>6s} {'clash_mean':>11s} "
          f"{'avg_td_rate':>11s} {'avg_ground%':>11s} "
          f"{'avg_dist%':>10s} {'avg_sub_rt':>11s} "
          f"{'avg_strk_rt':>12s} {'avg_ctrl':>9s}")
    for dec in range(10):
        sub = df[df["decile"] == dec]
        if len(sub) == 0:
            continue
        clash_mean = sub["style_clash_score"].mean()
        # avg across f1 and f2 of each style dim
        def both_avg(c):
            cols_ = [f"f1_style_{c}", f"f2_style_{c}"]
            cols_ = [x for x in cols_ if x in sub.columns]
            return sub[cols_].mean(axis=1).mean() if cols_ else float("nan")
        print(f"{dec:>6d} {len(sub):>6d} {clash_mean:>+11.3f} "
              f"{both_avg('td_rate'):>11.3f} "
              f"{both_avg('ground_pct'):>11.3f} "
              f"{both_avg('distance_pct'):>10.3f} "
              f"{both_avg('sub_rate'):>11.3f} "
              f"{both_avg('striking_rate'):>12.3f} "
              f"{both_avg('ctrl_per_fight'):>9.1f}")

    # ------------------------------------------------------------------
    # Example fights from top/bottom deciles, with names.
    # ------------------------------------------------------------------
    conn = get_connection()
    name = lambda fid: (conn.execute(
        "SELECT name FROM fighters WHERE fighter_id = ?", (fid,)
    ).fetchone() or {"name": fid})["name"]

    def show_examples(label, sub, n=10):
        print(f"\n{label}")
        # Pull `n` randomly to avoid date/weight-class clustering, but
        # seed for reproducibility.
        sample = sub.sample(min(n, len(sub)), random_state=42)
        cols = [
            "event_date", "fighter1_id", "fighter2_id", "weight_class",
            "style_clash_score", "f1_style_td_rate", "f2_style_td_rate",
            "f1_style_ground_pct", "f2_style_ground_pct",
            "f1_style_distance_pct", "f2_style_distance_pct",
            "f1_style_sub_rate", "f2_style_sub_rate",
        ]
        cols = [c for c in cols if c in sample.columns]
        rows = sample[cols].to_dict("records")
        for r in rows:
            f1_name = name(r["fighter1_id"])
            f2_name = name(r["fighter2_id"])
            cs = r["style_clash_score"]
            print(
                f"  {r['event_date']}  {r.get('weight_class','')[:18]:18s}  "
                f"clash={cs:+7.3f}  "
                f"td=({r['f1_style_td_rate']:.1f}/{r['f2_style_td_rate']:.1f})  "
                f"grnd%=({r['f1_style_ground_pct']:.2f}/"
                f"{r['f2_style_ground_pct']:.2f})  "
                f"dist%=({r['f1_style_distance_pct']:.2f}/"
                f"{r['f2_style_distance_pct']:.2f})"
            )
            print(f"    {f1_name}  vs  {f2_name}")

    top = df[df["decile"] == 9]
    bot = df[df["decile"] == 0]
    show_examples(
        f"TOP DECILE (clash > q90={s.quantile(0.9):+.3f}, n={len(top)}) — "
        f"formula says STRIKER-vs-STRIKER:",
        top, 10,
    )
    show_examples(
        f"BOTTOM DECILE (clash < q10={s.quantile(0.1):+.3f}, n={len(bot)}) — "
        f"formula says GRAPPLER-vs-GRAPPLER:",
        bot, 10,
    )

    # ------------------------------------------------------------------
    # Specific failure: how many fights have BOTH fighters with td_rate
    # >= 4 (clearly wrestling-heavy) but a POSITIVE clash score (model
    # reads as striker-fight)?
    # ------------------------------------------------------------------
    both_grapplers = (
        (df["f1_style_td_rate"] >= 4) & (df["f2_style_td_rate"] >= 4)
    )
    bg = df[both_grapplers]
    print(f"\nFailure-mode probe:")
    print(f"  Fights with both fighters' td_rate >= 4: {len(bg)} "
          f"({100*len(bg)/len(df):.1f}% of matrix)")
    if len(bg):
        miscoded = bg[bg["style_clash_score"] > 0]
        print(f"  Of those, fights with POSITIVE clash score "
              f"(formula calls them striker fights): "
              f"{len(miscoded)} ({100*len(miscoded)/len(bg):.1f}%)")
        print(f"  Sample 5:")
        for _, r in miscoded.sample(min(5, len(miscoded)),
                                     random_state=42).iterrows():
            f1n, f2n = name(r["fighter1_id"]), name(r["fighter2_id"])
            print(
                f"    {r['event_date']}  clash={r['style_clash_score']:+.3f}  "
                f"td=({r['f1_style_td_rate']:.1f}/{r['f2_style_td_rate']:.1f})  "
                f"{f1n} vs {f2n}"
            )

    # Also: fights with both td_rate < 1 (clearly pure strikers) and
    # NEGATIVE clash score (formula calls them grappler fights).
    both_strikers = (
        (df["f1_style_td_rate"] < 1.0) & (df["f2_style_td_rate"] < 1.0)
    )
    bs = df[both_strikers]
    print(f"\n  Fights with both fighters' td_rate < 1.0: {len(bs)} "
          f"({100*len(bs)/len(df):.1f}% of matrix)")
    if len(bs):
        miscoded = bs[bs["style_clash_score"] < 0]
        print(f"  Of those, fights with NEGATIVE clash score "
              f"(formula calls them grappler fights): "
              f"{len(miscoded)} ({100*len(miscoded)/len(bs):.1f}%)")


if __name__ == "__main__":
    main()
