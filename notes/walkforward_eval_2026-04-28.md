# Rolling walk-forward evaluation — 2026-04-28

Replaces the single-window 2026-onwards test split with a 21-quarter rolling walk-forward (2021-Q1 → 2026-Q1) across all four O/U lines and two seeds. Headline first, tables below.

## Headline

**No line is profitable at the cross-quarter mean across 21 quarters of held-out windows.** Every (line, seed) combination has |z| < 1 on the cross-quarter mean (mean / standard error), and every one shows 9–10 profitable quarters out of 21 — coin flip. The previously quoted pooled ROI numbers (e.g. over_2_5 at +0.86%) are buoyed by a few large-stake winning quarters and disappear when you average ROI across quarters with equal weight.

| Line | seed | mean ROI (unw.) | std | SE | z | profitable | pooled ROI | 2026-Q1 only |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| over_1_5 | 42 | −2.83% | 14.4 | 3.15 | −0.90 | 9/21 | −1.17% | −23.9% (n=42) |
| over_1_5 | 17 | −1.92% | 14.2 | 3.10 | −0.62 | 10/21 | −0.56% | −30.5% (n=29) |
| **over_2_5** | **42** | **−0.13%** | **15.1** | **3.30** | **−0.04** | **10/21** | **+0.86%** | +1.9% (n=41) |
| over_2_5 | 17 | −0.82% | 16.6 | 3.62 | −0.23 | 10/21 | −2.03% | −5.2% (n=45) |
| over_3_5 | 42 | −1.95% | 82.7 | 18.04 | −0.11 | 9/21 | −9.45% | +43.1% (n=7) |
| over_3_5 | 17 | −5.43% | 78.3 | 17.09 | −0.32 | 10/21 | −13.16% | −2.4% (n=5) |
| over_4_5 | 42 | +0.12% | 83.7 | 18.26 | +0.01 | 10/21 | +17.33% | +88.3% (n=4) |
| over_4_5 | 17 | −1.14% | 74.0 | 16.15 | −0.07 | 10/21 | −2.42% | +40.1% (n=7) |

### What changes from the prior writeup

- **The over_2_5 +0.86% headline is now confirmed meaningless.** Cross-quarter mean is −0.13% ± 3.3% (seed=42); −0.82% ± 3.6% (seed=17). The pooled ROI of +0.86% comes from a few large-stake winning quarters; the unweighted mean is essentially zero on both seeds.
- **The over_3_5 / over_4_5 numbers were always noise.** With 1–10 bets per quarter, 21 quarters give std ~80% per quarter and SE ~17%. Several quarters of −100% (every bet lost) and +100–190% (every bet won). The +6.30% baseline / +18.10% capped headlines we cited last turn are entirely driven by which side of binomial coin-flips the small-n quarters happened to land on.
- **Single-window 2026-Q1 numbers are wildly off** from the cross-quarter mean, especially on the small-n lines: over_4_5 2026-Q1 is +88.3% (seed=42) but the 21-quarter mean is +0.12%. That's the case for retiring single-window evaluation made concretely.
- **Seed swing on the cross-quarter mean is ~1pp**, not the 3pp we saw on pooled ROI. This is the more honest seed-sensitivity number — the pooled-ROI swing of 3pp was inflating the effect by sampling-weight luck.
- **Profitable-quarter fraction ≈ 50% on every line under either seed.** A 13/21 or 14/21 profitable-quarter rate would be evidence of edge; 9–10/21 is what you'd get from random.

### What this means for the cap

The cap shipped on over_2_5 doesn't move the cross-quarter mean meaningfully — both arms (cap-on vs cap-off, prior runs) sit at near-zero cross-quarter mean. The cap removed clearly-bad bets (decile-9 model_p > 0.80 cohort), which was the right thing to do, but the rest of the system was already at noise-floor performance. Reverting the cap doesn't help; keeping it doesn't hurt the cross-quarter mean. The over_3_5 cap-drag we flagged earlier (−14.43pp pooled) shrinks to a few pp on the cross-quarter mean, still negative but inside noise.

## Per-quarter ROI tables

Format: `ROI%(n_bets)` per quarter. `—` = no bets that quarter (training data too thin or no edges cleared the gate). Numbers ≥|100%| reflect quarters with very few bets where one or two outcomes dominate.

### Seed = 42

| quarter | over_1_5 | over_2_5 | over_3_5 | over_4_5 |
| --- | ---: | ---: | ---: | ---: |
| 2021-Q1 | −4.3% (55) | +14.0% (47) | −80.5% (6) | −100.0% (3) |
| 2021-Q2 | −30.0% (33) | +11.2% (79) | −6.0% (6) | −100.0% (2) |
| 2021-Q3 | +3.2% (39) | −2.4% (84) | +2.9% (8) | −17.1% (5) |
| 2021-Q4 | +4.0% (49) | −2.1% (86) | −37.8% (7) | −14.1% (4) |
| 2022-Q1 | +17.1% (52) | +5.0% (74) | −91.7% (4) | +58.0% (9) |
| 2022-Q2 | −5.0% (38) | −24.9% (71) | −69.3% (9) | −29.9% (13) |
| 2022-Q3 | +14.7% (60) | +29.5% (73) | +90.7% (4) | +102.4% (4) |
| 2022-Q4 | −23.8% (50) | −14.8% (57) | +190.0% (1) | +129.6% (3) |
| 2023-Q1 | +10.8% (46) | −1.5% (79) | +116.2% (4) | +141.0% (4) |
| 2023-Q2 | −5.4% (39) | −3.2% (56) | +8.6% (5) | +87.6% (10) |
| 2023-Q3 | +8.9% (50) | −17.4% (48) | −100.0% (4) | −100.0% (4) |
| 2023-Q4 | −19.5% (19) | −12.6% (37) | −100.0% (2) | −100.0% (2) |
| 2024-Q1 | +4.6% (34) | +13.4% (47) | +130.3% (5) | +67.9% (10) |
| 2024-Q2 | −1.8% (44) | +5.2% (56) | −22.7% (7) | +4.0% (8) |
| 2024-Q3 | −22.8% (23) | −26.1% (23) | −100.0% (7) | −8.3% (3) |
| 2024-Q4 | −3.6% (36) | +27.1% (32) | +42.5% (7) | −100.0% (7) |
| 2025-Q1 | +17.5% (31) | −0.5% (40) | −61.6% (9) | −100.0% (3) |
| 2025-Q2 | −4.8% (35) | −17.1% (44) | +41.0% (9) | +35.4% (11) |
| 2025-Q3 | +12.8% (29) | +9.3% (37) | −5.0% (6) | +32.5% (8) |
| 2025-Q4 | −8.0% (44) | +3.1% (47) | −31.5% (8) | −74.9% (9) |
| 2026-Q1 | −23.9% (42) | +1.9% (41) | +43.1% (7) | +88.3% (4) |

### Seed = 17

| quarter | over_1_5 | over_2_5 | over_3_5 | over_4_5 |
| --- | ---: | ---: | ---: | ---: |
| 2021-Q1 | +4.6% (34) | +6.4% (46) | −35.9% (9) | +32.4% (2) |
| 2021-Q2 | −26.5% (31) | +17.2% (81) | +5.1% (10) | −40.3% (7) |
| 2021-Q3 | +3.3% (46) | −9.2% (67) | +24.8% (7) | +16.3% (5) |
| 2021-Q4 | −6.7% (47) | −0.4% (85) | −84.9% (6) | −50.1% (6) |
| 2022-Q1 | +8.5% (42) | +3.6% (73) | −66.3% (4) | +62.5% (9) |
| 2022-Q2 | −17.9% (59) | −28.2% (83) | −27.3% (11) | −53.1% (5) |
| 2022-Q3 | +23.3% (52) | +10.2% (70) | +128.7% (4) | +100.5% (4) |
| 2022-Q4 | −7.4% (55) | −28.2% (80) | +190.0% (1) | +141.4% (3) |
| 2023-Q1 | +9.9% (53) | −15.1% (60) | +50.8% (5) | +116.9% (3) |
| 2023-Q2 | −6.1% (39) | −0.9% (61) | +7.6% (4) | −3.8% (4) |
| 2023-Q3 | +5.2% (44) | −8.1% (56) | −100.0% (4) | −100.0% (5) |
| 2023-Q4 | −0.0% (19) | −25.6% (36) | −100.0% (2) | −100.0% (2) |
| 2024-Q1 | +14.7% (45) | +6.2% (52) | +103.0% (6) | +74.1% (6) |
| 2024-Q2 | −14.5% (41) | +5.3% (60) | −44.7% (10) | −4.0% (9) |
| 2024-Q3 | −21.0% (24) | +15.9% (29) | −100.0% (6) | −100.0% (2) |
| 2024-Q4 | −2.2% (42) | +44.2% (26) | +5.3% (8) | −79.4% (10) |
| 2025-Q1 | +14.6% (30) | −6.9% (40) | −79.0% (8) | −48.9% (9) |
| 2025-Q2 | +4.8% (30) | −6.6% (38) | +35.6% (9) | +24.0% (10) |
| 2025-Q3 | +10.0% (29) | +2.3% (37) | +28.2% (6) | +27.6% (8) |
| 2025-Q4 | −6.4% (43) | +5.9% (48) | −52.4% (7) | −80.1% (10) |
| 2026-Q1 | −30.5% (29) | −5.2% (45) | −2.4% (5) | +40.1% (7) |

## Method notes

- **Protocol.** For each quarter Q from 2021-Q1 to 2026-Q1: train on all rows with `event_date < Q_start`; predict + bet within Q. Same kernel as `scripts/walk_forward_backtest.py:_run_window`. No leakage by construction (asserted in `tests/test_walk_forward.py`).
- **Cap config used.** `USE_EDGE_CAP=True`, `EDGE_CAP_MAX_MODEL_P=0.80` global, `EDGE_CAP_MAX_MODEL_P_BY_LINE={}` (all lines fall back to 0.80). This is the current shipped config — we are evaluating the model as it actually runs in production today, including the over_3_5 cap-drag.
- **Two seeds.** `random_state=42` (shipped) and `17`. Patch reaches both `tou._default_params` and `wfb._default_params` since the kernel imports the function directly into its own namespace.
- **Aggregate definitions.**
  - *Pooled / weighted ROI* = sum(pnl) / sum(wagered) × 100. This is what `walk_forward_backtest.py` already reports.
  - *Cross-quarter (unweighted) mean* = arithmetic mean of per-quarter ROI%. Each quarter contributes equally regardless of bet count.
  - *SE* = std / √n_quarters. *z* = mean / SE; |z| > ~2 is the rough sanity-bar for "distinguishable from zero."
- **Small-n quarters** (n_bets < 20) are flagged but kept. For over_3_5 and over_4_5 nearly every quarter is small-n — that's the underlying problem on those lines, not something to filter around.
- **Why not start at 2022-Q1.** The brief allowed 2021-Q1 if training history was sufficient. Pre-2021 the DB has 8000+ historical fights — well beyond the 2-year minimum — so 2021-Q1 keeps 4 extra quarters of statistical power and matches the prior overnight runs for apples-to-apples comparison.

## Artefacts

- `data/rolling_wf_eval.json` — full per-quarter rows for all 8 (line, seed) combos
- `scripts/rolling_wf_eval.py` — eval script
- `tests/test_walk_forward.py` — no-leakage + boundary + non-overlapping-windows tests
