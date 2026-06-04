"""Phase 1: counterfactual edge-cap search on baseline bets.

For thresholds {0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90}, drop bets
where the model's probability on the side bet exceeds the threshold
(symmetric for over/under). Report what would have happened.
"""

import json
from pathlib import Path

import numpy as np


def block_bootstrap_roi_ci(bets, n_resamples=2000, alpha=0.05, seed=42):
    """Block-bootstrap by window. Returns ROI 95% CI."""
    if not bets:
        return float("nan"), float("nan")
    by_window = {}
    for b in bets:
        by_window.setdefault(b["window"], []).append(b)
    windows = list(by_window.keys())
    rng = np.random.default_rng(seed)
    rois = []
    for _ in range(n_resamples):
        idx = rng.integers(0, len(windows), size=len(windows))
        sample = []
        for i in idx:
            sample.extend(by_window[windows[i]])
        wagered = sum(b["stake"] for b in sample)
        pnl = sum(b["pnl"] for b in sample)
        rois.append((pnl / wagered * 100) if wagered else 0.0)
    rois = np.array(rois)
    return float(np.quantile(rois, alpha / 2)), float(np.quantile(rois, 1 - alpha / 2))


def main():
    src = Path("data/wf_elo_ab_with_bets.json")
    d = json.loads(src.read_text())
    bets = []
    for w in d["baseline"]["windows"]:
        for b in w.get("bets", []):
            b = dict(b)
            b["window"] = w["label"]
            bets.append(b)
    print(f"Total baseline bets: {len(bets)}")

    # The bet's `model_p` is already the model's probability on the SIDE BET
    # (i.e. for an under bet, it's 1 - p_over). So `model_p > threshold`
    # symmetrically captures both extreme over-favorites and extreme
    # under-favorites — that's what we want.
    base_wagered = sum(b["stake"] for b in bets)
    base_pnl = sum(b["pnl"] for b in bets)
    base_roi = base_pnl / base_wagered * 100
    base_ev = base_pnl / len(bets)
    base_lo, base_hi = block_bootstrap_roi_ci(bets)
    print(f"Baseline (no cap): n={len(bets)} wagered=${base_wagered:,.0f} "
          f"pnl=${base_pnl:+,.0f} ROI={base_roi:+.2f}% EV/bet={base_ev:+.2f}u "
          f"95%CI=[{base_lo:+.2f},{base_hi:+.2f}]\n")

    rows = []
    print(f"  {'thr':>5s} {'dropped':>8s} {'%drop':>6s} {'$drop':>10s} "
          f"{'pnl_drop':>10s} {'remain_n':>8s} {'remain_$':>10s} "
          f"{'ROI%':>7s} {'EV/bet':>8s} {'win%':>6s} "
          f"{'95%CI':>20s}")
    for thr in (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
        dropped = [b for b in bets if b["model_p"] > thr]
        kept = [b for b in bets if b["model_p"] <= thr]
        n_drop = len(dropped)
        d_wagered = sum(b["stake"] for b in dropped)
        d_pnl = sum(b["pnl"] for b in dropped)
        n_keep = len(kept)
        k_wagered = sum(b["stake"] for b in kept)
        k_pnl = sum(b["pnl"] for b in kept)
        k_wins = sum(b["won"] for b in kept)
        k_roi = (k_pnl / k_wagered * 100) if k_wagered else 0.0
        k_ev = k_pnl / n_keep if n_keep else 0.0
        k_wr = k_wins / n_keep if n_keep else 0.0
        lo, hi = block_bootstrap_roi_ci(kept)
        rows.append({
            "threshold": thr,
            "dropped_n": n_drop,
            "dropped_pct": 100 * n_drop / len(bets),
            "dropped_wagered": d_wagered,
            "dropped_pnl": d_pnl,
            "remaining_n": n_keep,
            "remaining_wagered": k_wagered,
            "remaining_pnl": k_pnl,
            "remaining_roi_pct": k_roi,
            "remaining_ev_per_bet": k_ev,
            "remaining_win_rate": k_wr,
            "ci95_lo": lo,
            "ci95_hi": hi,
        })
        print(f"  {thr:>5.2f} {n_drop:>8d} {100*n_drop/len(bets):>5.1f}% "
              f"${d_wagered:>9,.0f} ${d_pnl:>+9,.0f} {n_keep:>8d} "
              f"${k_wagered:>9,.0f} {k_roi:>+7.2f} {k_ev:>+8.2f} "
              f"{k_wr*100:>5.1f}% [{lo:>+5.2f},{hi:>+5.2f}]")

    # Find a flatten point. Strategy: find the threshold that maximizes
    # ROI improvement — but also take the LARGEST threshold that still
    # captures most of the win, to avoid overfitting to this dataset.
    deltas = [r["remaining_roi_pct"] - base_roi for r in rows]
    best_idx = int(np.argmax(deltas))
    best_delta = deltas[best_idx]
    best_thr = rows[best_idx]["threshold"]
    print(f"\n  Best Δ vs baseline: +{best_delta:.2f}pp at thr={best_thr}")

    # "Flatten point": find the smallest (most permissive) threshold that
    # still gets within 0.3pp of the best ROI. That's the largest threshold
    # we can use while still capturing ~the full effect — less overfit.
    chosen_idx = best_idx
    for i, r in enumerate(rows):
        if deltas[i] >= best_delta - 0.3:
            chosen_idx = i  # take the latest (largest) threshold meeting bar
    chosen_thr = rows[chosen_idx]["threshold"]
    chosen_delta = deltas[chosen_idx]
    print(f"  Flatten-rule pick: thr={chosen_thr}  Δ={chosen_delta:+.2f}pp "
          f"(ROI {base_roi:+.2f}% → {rows[chosen_idx]['remaining_roi_pct']:+.2f}%)")

    decision = chosen_delta >= 0.5
    print(f"\n  Decision: {'PROCEED to Phase 2' if decision else 'STOP — exclusion alone < 0.5pp'}")

    Path("data/phase1_edge_cap_search.json").write_text(json.dumps({
        "baseline": {
            "n": len(bets), "wagered": base_wagered, "pnl": base_pnl,
            "roi_pct": base_roi, "ev_per_bet": base_ev,
            "ci95": [base_lo, base_hi],
        },
        "thresholds": rows,
        "best_threshold": best_thr,
        "best_delta_pp": best_delta,
        "chosen_threshold": chosen_thr,
        "chosen_delta_pp": chosen_delta,
        "proceed_to_phase2": decision,
    }, indent=2))
    print(f"  Wrote data/phase1_edge_cap_search.json")


if __name__ == "__main__":
    main()
