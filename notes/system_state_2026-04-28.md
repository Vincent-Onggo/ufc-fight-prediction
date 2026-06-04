# UFC duration model — system state, 2026-04-28

Snapshot after the per-line cap extension + over_2_5 verification + sharp-odds sensitivity probes. Three-minute read.

## Current default config

| Flag | Value | Source |
| --- | --- | --- |
| `USE_EDGE_CAP` | **True** | overnight 2026-04-27, Phase 3 |
| `EDGE_CAP_MAX_MODEL_P` | 0.80 | overnight 2026-04-27, Phase 1 |
| `EDGE_CAP_MAX_MODEL_P_BY_LINE` | `{}` (empty; all lines fall back to 0.80) | per-line follow-up 2026-04-28 |
| `USE_KELLY_TAPER` | False | overnight Phase 4 marginal |
| `USE_FIXED_STYLE_CLASH` | False | 2026-04-26 ablation null |
| `USE_ELO_FEATURES` | False | 2026-04-26 ablation null |
| `USE_FIGHT_CONTEXT_FEATURES` | False | 2026-04-22 ablation null |
| `KELLY_FRACTION` | 1/12 | 2026-04 audit (high ECE) |
| `EDGE_THRESHOLD` | 0.05 | unchanged |

`get_edge_cap_threshold(target)` helper added to `config.py`; per-line dict refactor wired through `scripts/walk_forward_backtest.py` and `predict/display.py`. Dict is empty by design — only `over_2_5_rounds` carries a cap and 0.80 is the right pick for it. Architecture is in place for future per-line tuning.

## WF ROI by line (current default config, 2021-Q1 → 2026-Q1, 21 quarterly windows)

| Line | n_bets | ROI | PnL | Cap status |
| --- | ---: | ---: | ---: | --- |
| over_1_5 | 1608 | +0.10% | +$448 | NULL — counterfactual hurts ROI by 1.18pp; heavy-favorite bets are individually profitable |
| **over_2_5** | **1158** | **+0.86%** | **+$1,488** | **SHIPPED** (caveats below) |
| over_3_5 | 204 | +6.30% | +$4,291 | NULL — ρ=+0.624, top deciles already profitable |
| over_4_5 | 210 | +1.14% | +$763 | NULL — ρ=+0.430 |

Three of four lines clear zero ROI on the central estimate (over_3_5 most strongly, but on a small bet count). The cap as a structural intervention applied only to over_2_5. See `data/wf_edge_cap_per_line.json`.

## over_2_5 verification

The +0.86% headline holds up directionally but **does not** survive a strict robustness gate.

| Check | Result | Verdict |
| --- | --- | --- |
| 2a — seed-17 re-run | baseline −4.72% / treatment −2.03% (Δ +2.68pp); +0.86% → −2.03% with seed change (−2.89pp swing) | SEED-SENSITIVE: cap **delta** is robust (>1.5pp lift both seeds), absolute level isn't |
| 2b — year-by-year | 2024 contributes 42.4% of Δ PnL (under 50% threshold). 2023 essentially unchanged | OK — no single-year concentration |
| 2c — block-bootstrap CI | 95% CI on point +0.86%: **[−5.37%, +6.82%]** (window-block, 5000 resamples) | NOT YET PROFITABLE: CI lower < −2% |

The cap fixes a structural pathology (decile-9 model_p>0.80 cohort) and the **delta** is real across both seeds. But the absolute level — both the +0.86% point estimate and the prior +4.76pp lift — is inside seed/window noise. Honest framing: a kernel-side fix that moves the system from clearly losing to break-even-ish, not a profitable system.

## Sharp-odds sensitivity

Using archival FanDuel prices vs the unknown true sharp close. ±1pp shift in implied probability, no resizing:

| Scenario | shift | ROI |
| --- | ---: | ---: |
| Sharp-favorable | +1.0pp | **+2.91%** |
| Sharp-neutral | 0.0pp | +0.86% |
| Sharp-unfavorable | −1.0pp | **−1.10%** |

Swing across ±1pp = **4.01pp**. Per the brief: "if our +0.86% number swings to +3% favorable and −2% unfavorable, ROI is almost entirely driven by price source uncertainty and the next priority is getting better odds data." We're directly in that bucket. The cap is helping, but most of the residual uncertainty is *price-source*, not *kernel*.

## Headline

The cap **shipped on 1 of 4 lines** (over_2_5; the other three had no leak signal). The over_2_5 win is **directional but fragile**: the delta survives a seed change with margin, but the absolute level is well inside noise (seed swing ~3pp, ±1pp odds shift swing ~4pp, block-bootstrap CI ~12pp wide). System is at break-even-ish on the central estimate, not statistically profitable.

## Next investigations (rank-ordered, with effort estimates)

1. **Better odds data** *(L–XL effort, days–weeks)* — sharp-odds sensitivity says ±1pp swings 4pp ROI. The 4pp price-source uncertainty band dominates the cap's 4.76pp central improvement. Sourcing closing-line consensus (or at least multi-book aggregates beyond the single archival FanDuel price) is the highest-leverage move. Until this lands, no kernel-side change can be cleanly evaluated against noise.

2. **Per-window stability of the cap's gain** *(M effort, hours)* — the deferred Phase 6 calibration audit from the overnight log. Treatment had several −15% to −28% blow-up quarters (2022-Q4, 2023-Q1, 2025-Q2 across both seeds). The cap improves aggregate ROI but doesn't fix per-window blow-ups. A per-window calibration / weight-class / fight-type breakdown would identify whether residual miscalibration concentrates somewhere structural.

3. **Mid-range bet quality (0.65–0.70 cohort)** *(S–M effort, hours)* — overnight Phase 1 counterfactual showed a non-monotone curve; bets in (0.65, 0.70] are also unprofitable. A targeted second-cap or recalibration on that cohort might add another 1–2pp without dropping more bets. Lower priority than #1 because the same price-source uncertainty caps the upside.

4. **Re-run determinism with one or two more seeds** *(S effort, ~5 min/seed)* — two seeds gave +0.86% and −2.03%. A third (e.g. 99) plus a fourth (123) would give a four-seed mean and a rough seed-variance estimate, which is more reliable than the single Δ−2.89pp swing. Cheap and worth doing before any further cap-side experiment.

5. **`over_3_5_rounds` is the only line currently profitable on the central estimate (+6.30% ROI on 204 bets)** *(S effort, hours)* — n is small but the line is structurally easy (most fights end before round 4). Worth a closer look at whether the existing edge gate / Kelly sizing is well-calibrated there, or whether it could carry more weight in a future portfolio mix. Out of scope for the cap kernel; flag it as next-quarter exploration.

## Artefacts written this session

- `data/wf_over_1_5_baseline_with_bets.json` / `..._decile_analysis.json` / `..._cap_search.json`
- `data/wf_over_3_5_baseline_with_bets.json` / `..._decile_analysis.json`
- `data/wf_over_4_5_baseline_with_bets.json` / `..._decile_analysis.json`
- `data/wf_edge_cap_per_line_phase1.json`
- `data/wf_edge_cap_per_line.json` (consolidated rollup)
- `data/over_2_5_determinism_seed17.json`
- `data/over_2_5_year_breakdown.json`
- `data/over_2_5_block_bootstrap.json`
- `data/over_2_5_verification.json` (consolidated)
- `data/sharp_odds_sensitivity.json`

Code: `scripts/per_line_cap_phase1.py`, `..._capsearch.py`, `..._finalize.py`, `over_2_5_determinism.py`, `over_2_5_year_breakdown.py`, `over_2_5_block_bootstrap.py`, `over_2_5_sharp_odds_sensitivity.py`, `over_2_5_verification_consolidate.py`. `config.py`, `scripts/walk_forward_backtest.py`, `predict/display.py` updated for per-line cap dispatch.
