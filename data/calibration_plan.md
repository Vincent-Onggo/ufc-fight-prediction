# Plan: Betting-Grade Calibration → Safe Kelly Bump

_Drafted 2026-06-03._

## Why this is the biggest single growth lever

Bankroll growth scales ~linearly with the Kelly fraction up to the optimum.
We currently throttle the moneyline head to **1/6 Kelly** (totals to **1/12**)
*solely* because calibration isn't betting-grade: `config.KELLY_FRACTION`
comment cites "ECE > 0.08" and `ECE_THRESHOLD = 0.05`. WF moneyline ECE is
~0.0996 (`moneyline/RESULTS.md`), vs the 0.02 betting-grade target the
calibration module documents.

The throttle exists because feeding noisy probabilities into Kelly over-bets
(Kelly is convex in the edge). If we can make the probabilities honest, the
throttle can safely loosen — and that's worth more than any feature, because
no feature we've found moves ROI/growth and this multiplies *all* bets at once.

## Success criteria (ship gates)

1. **Calibration**: pooled WF ECE *in the betting region* (model_p on the side
   actually bet, ~0.52–0.80) ≤ **0.05**, stretch ≤ 0.03, with a bootstrap CI
   that excludes the current level. Measured on the pooled cross-quarter held-
   out set, not per-window.
2. **No edge regression**: WF ROI and `gap_rec` (CLV proxy) hold or improve
   across the existing 16 quarters and 5 seeds (same discipline as every prior
   A/B: 4/5 seeds positive ROI, 5/5 positive CLV).
3. **Kelly**: if (1) holds, re-derive and ship a higher `MONEYLINE_KELLY_FRACTION`
   (target 1/4–1/3) justified by a calibration-stress growth simulation, not a
   round number.

Applies to both heads; the totals payoff (1/12 → higher) is even larger, so
re-run the same protocol there once the moneyline pipeline is proven.

---

## Phase 0 — Measure honestly: is the 0.10 even real?

Small-window ECE (n_val ≈ 75–118) is upward-biased and binning-sensitive. Most
of the reported 0.10 may be finite-sample noise, and global ECE includes prob
regions we never bet. **Outcome of this phase decides whether we need Phases
1–2 at all.**

- **0a — Pool the OOF/val predictions across all 16 WF quarters** into one
  held-out set (n ≈ 1500). Compute ECE there with a bootstrap CI and with
  multiple binning schemes (10/15 quantile bins + the binning-free estimator).
  Per-quarter mean ECE overstates the true level.
- **0b — Reliability diagram + Brier reliability decomposition** on the pooled
  set. Locate *where* miscalibration lives (which prob band, over- vs
  under-confident). Save the plot.
- **0c — Region-restricted ECE.** Recompute ECE on just the staking region
  (the model_p values that clear the 0.08 edge gate + edge cap 0.80). This is
  the number that actually governs Kelly safety; global ECE is misleading.
- **0d — Calibrator bake-off on pooled OOF.** Compare current
  `select_best_calibrator` vs `EnsembleCalibrator` vs `BetaCalibrator` vs
  isotonic-fit-on-more-data, scored by pooled region-ECE with CI.

**Deliverable**: `data/calibration_diagnostics.json` + reliability plot.
**Decision gate**: is there > 0.02 of *real* (CI-excluded) miscalibration in
the betting region?
- **No** → the throttle is over-conservative. Skip to Phase 3 and bump Kelly
  with no model change. (Cheapest possible win — check this first.)
- **Yes** → proceed to Phase 1.

Tooling: new `scripts/calibration_diagnostics.py`. Reuse
`cross_fit_oof_predictions`, `compute_ece`, and the WF window loop from
`moneyline/backtest.py` (extract the pooled OOF instead of per-window fits).

---

## Phase 1 — Fix the calibrator wrapper

If Phase 0 confirms real miscalibration:

- **1a — Unify the method.** WF (`walk_forward.py:154`) and `train_moneyline.py`
  use `select_best_calibrator`; `config.CALIBRATION_METHOD` says `"ensemble"`.
  `select_best` overfits its selection on a 20% slice. Route both through one
  config-driven path and default to `EnsembleCalibrator` (already built).
- **1b — Pooled / expanding-window calibrator fit.** The saved-bundle calibrator
  should see as much OOF data as possible. Raise `OOF_CALIBRATION_SPLITS` and/or
  fit the calibrator on pooled OOF across an expanding window rather than one
  ~1500-row block evaluated on ~90.
- **1c — Venn-Abers calibrator** (the original `model_improvement_plan.md`
  Phase 3 suggestion). Add `VennAbersCalibrator` to `models/calibration.py` —
  inductive Venn-Abers gives probabilities with validity guarantees, which is
  exactly the property betting wants. Compare on pooled region-ECE.

**Deliverable**: updated `models/calibration.py` + `data/calibration_fit_ab.json`.
Ship a calibrator only if pooled region-ECE drops with CI separation AND WF
ROI/CLV hold.

---

## Phase 2 — Fix the source, not just the wrapper

`RESULTS.md` insight: adding features *re-introduced* miscalibration the closing
line had already removed (ECE 0.0926 market → 0.0996 fundamentals). A wrapper
can't fully undo an overconfident base model.

- **2a — Calibration-friendly base model.** Logloss-trained GBMs over-sharpen.
  The 2026-05 hyperopt already found heavier regularization
  (`min_child_samples=41`, `reg_alpha=1.78`, `max_depth=5`) gives marginally
  better Brier — re-judge those params on *region-ECE* (it may help calibration
  even where it didn't help gated ROI).
- **2b — Monotonic constraint on `p_fav_no_vig`.** LightGBM supports per-feature
  monotone constraints. Forcing model_p monotonic-increasing in the market prob
  is a strong, true prior that improves both calibration and generalization.
- **2c — Shrink toward the market prior.** `model_p' = (1−λ)·model_p + λ·p_fav_no_vig`.
  The market is itself well-calibrated; a small λ inherits that calibration.
  Market-blending was a *null result for ROI* (RESULTS.md §2) — but the
  objective here is **calibration**, not ROI, so re-judge on region-ECE. Pick λ
  by pooled region-ECE, then confirm ROI/CLV don't regress.

Each is independent and cheap; test in isolation, keep only what passes both
gates. Expect 2b and 2c to be the highest-yield.

---

## Phase 3 — Re-derive the Kelly fraction from measured calibration

The payoff. Replaces the heuristic 1/6 with a calibration-justified number.

- **3a — Calibration-stress growth simulation.** Extend the existing
  `scripts/growth_rescore.py`: re-score the (edge gate × Kelly fraction) grid
  but perturb each bet's `model_p` by the *measured* residual calibration error
  (sampled from the Phase 0/1 reliability curve). The growth-optimal Kelly under
  *honest* probabilities is the in-sample ceiling; under calibration stress it's
  the safe, deployable fraction.
- **3b — Pick the fraction** that maximizes stressed terminal log-growth subject
  to a drawdown/ruin tolerance (e.g. P(>30% DD) below a chosen bar from the
  Monte-Carlo path).
- **3c — Validate** the new fraction under the standard 5-seed WF discipline.

Expected outcome: if region-ECE reaches ≤0.03, the stressed optimum lands near
1/4–1/3 Kelly — a 1.5–2× growth-rate increase over today's 1/6.

---

## Phase 4 — Lock in + monitor forward

- **4a** — Update `config.MONEYLINE_KELLY_FRACTION` (and the ECE-gate comment)
  with the dated rationale + the diagnostics path, matching existing config style.
- **4b** — Add a calibration regression test: pin pooled region-ECE of the saved
  bundle below the ship threshold so a future retrain can't silently regress it.
- **4c** — Forward calibration monitor: extend `scripts/resolve_bet_log.py` to
  bin realized bets (model_p vs actual hit rate) as real bets accumulate, so we
  watch live calibration converge against the OOF estimate alongside CLV.

---

## Ordering / expected payoff

1. **Phase 0 first, always.** It's a day of work and may hand you a free Kelly
   bump (if the throttle is over-conservative) or a precise target (if not).
2. If real miscalibration: **2b (monotonic) + 2c (market shrink)** are the
   cheapest source-level fixes with the best calibration yield.
3. **1c (Venn-Abers)** if wrapper-level headroom remains.
4. **Phase 3** turns the calibration gain into the actual growth — don't skip
   the stress simulation; deploying full naive-Kelly on a 0.03-ECE model still
   over-bets if you ignore the residual.

## What NOT to do

- Don't chase global ECE — optimize the *betting region* (0c). Global ECE
  improvements in regions you never bet are wasted and can mask region misfit.
- Don't ship a Kelly bump on per-window ECE — it's noise-dominated at n≈90.
- Don't re-run per-segment isotonic (RESULTS.md §11 null: less data per
  segment, ECE got *worse*). Pooled calibration is the right direction.
- Don't optimize the calibrator on Brier alone — Brier conflates calibration
  and resolution; use the reliability component / region-ECE directly.

---

## Phase 0 results (2026-06-03)

Run via `python -m scripts.calibration_diagnostics`
(`data/calibration_diagnostics.json` + `data/calibration_reliability.png`).
Pooled **1,463** validation fights across all 16 WF quarters.

### The model is well-calibrated GLOBALLY but miscalibrated WHERE IT BETS

| calibrator | global ECE (q10) | global CI95 | bet-set ECE | bet-set CI95 | n_bet |
|------------|-----------------:|:-----------:|------------:|:------------:|------:|
| raw (uncal)|           0.0636 | [.053,.093] |      0.1368 | [.121,.275]  |    72 |
| **current (select-best)** | **0.0293** | **[.024,.060]** | **0.1333** | **[.104,.243]** | **80** |
| ensemble   |           0.0273 | [.024,.058] |      0.1452 | [.103,.248]  |    80 |
| beta       |           0.0241 | [.023,.057] |      0.1394 | [.105,.246]  |    81 |
| isotonic   |           0.0390 | [.028,.066] |      0.0922 | [.104,.242]  |    81 |
| platt      |           0.0244 | [.025,.059] |      0.1056 | [.094,.224]  |    94 |

**Two findings that reframe the whole effort:**

1. **The "0.10 ECE" was mostly small-window bias.** Pooled global ECE under
   the production calibrator is **0.0293** (CI [0.024, 0.060]) — already at /
   near betting-grade. The per-quarter ~0.10 in RESULTS.md was finite-sample
   inflation (n_val ≈ 90). The reliability curve confirms it: every decile
   gap is within ±0.056, most within ±0.02.

2. **Miscalibration is concentrated in the bet set.** ECE on the side actually
   bet is **0.133** (CI lower bound 0.104 — robustly above 0.05), ~4.5× the
   global figure. This is a *selection effect*: the bet set is by construction
   the fights where the model most disagrees with the market (edge > 0.08), and
   that disagreement tail is exactly where model overconfidence lives. The
   "edge" you select on is partly real signal, partly miscalibration.

### Implications (revises the plan)

- **Phase 1 (generic calibrator swaps) is deprioritized.** The model is already
  globally well-calibrated, so ensemble/beta/platt barely move the bet-set ECE
  (they tune the bulk, not the tail). Only isotonic shows a bet-set improvement
  (0.133 → 0.092), and platt at higher bet count (0.106, n=94) — both worth
  carrying, neither sufficient.
- **Phase 2c (shrink toward the market prior) is now the lead lever.** Shrinking
  `model_p` toward `p_fav_no_vig` *in the disagreement tail* directly attacks
  the bet-set overconfidence. It was a null result for ROI (RESULTS.md §2) but
  we now judge it on bet-set region-ECE, where it targets the actual defect.
  Phase 2b (monotonic constraint on the market feature) is complementary.
- **Keep Kelly at 1/6 for now — the throttle is doing real work.** It's
  protecting precisely the overconfident bet tail. A bump is unsafe until
  bet-set ECE comes down.
- **Measurement caveat / argues for forward logging.** At n_bet ≈ 80 over 5
  years, the bet-set ECE is itself fragile (bootstrap CIs are wide, and some
  point estimates sit below their CI lower bound from ECE's positive
  finite-sample bias). The *direction* (region ≫ global) is robust because it
  holds across all six calibrators, but the precise level isn't pin-downable
  historically. This is a strong argument for Phase 4c real-bet calibration
  logging — live bet outcomes are the only way to measure the region that
  matters at adequate n.

### Revised next step
Execute Phase 2c (market-prior shrink) + 2b (monotonic constraint), A/B'd on
**bet-set region-ECE** (this script) with WF ROI/CLV as the non-regression gate.
Carry isotonic/platt from the bake-off as the calibrator alongside.

---

## Phase 2 results (2026-06-03) — and a correction to Phase 0's read

Run via `python -m scripts.calibration_phase2_ab`
(`data/calibration_phase2_ab.json`). 2×4 grid, seed 42, gate 0.08.

| mono | lam  | global ECE | bet-set ECE | n_bet | ROI    | gap_rec | maxDD |
|:----:|-----:|-----------:|------------:|------:|-------:|--------:|------:|
| N    | 0.00 |     0.0293 |  **0.1332** |    80 | 19.59% |  0.114  |  9.4% |
| N    | 0.15 |     0.0341 |      0.1358 |    58 | 16.51% |  0.108  |  8.8% |
| N    | 0.30 |     0.0335 |      0.1688 |    35 | 21.05% |  0.100  |  6.1% |
| N    | 0.50 |     0.0352 |        (n=8)|     8 | 29.97% |  0.095  |  3.4% |
| Y    | 0.00 |     0.0273 |      0.1345 |    85 | 16.51% |  0.117  | 12.1% |
| Y    | 0.15 | **0.0166** |      0.1573 |    61 |  9.96% |  0.109  | 10.2% |
| Y    | 0.30 |     0.0230 |      0.1739 |    42 | 12.60% |  0.098  | 11.0% |
| Y    | 0.50 |     0.0317 |        (n=8)|     8 | 27.30% |  0.089  |  2.7% |

**Both levers fail to lower bet-set ECE.** Market-shrink makes it *worse*
(0.133 → 0.169) because re-selecting after shrink keeps only the most extreme
disagreement bets — the most cursed tail. The monotone constraint improves
*global* ECE (down to 0.0166 at lam=0.15) but never the bet set. Baseline
(mono=N, lam=0) stays best; no variant ships.

### The decomposition that corrects Phase 0

Bet-set mean predicted prob vs actual hit rate (baseline, n=80):

    mean predicted = 0.7075   actual hit rate = 0.7250   bias = −0.0175

**The model is NOT overconfident on its bets — it's marginally *under*-confident
(predicts 70.8%, wins 72.5%).** The "bet-set ECE 0.133" is almost entirely
within-bin sampling scatter at n=80 (8 fights/bin), not systematic bias. That
also explains the Phase 0 anomaly (point ECE below its own bootstrap CI lower
bound — ECE's positive finite-sample bias). The bets are well-priced in
aggregate, profitable (+19.6% ROI), and beat the close (+0.114 CLV).

### Corrected conclusion

1. **There is no calibration defect to fix.** The model is well-calibrated
   globally (0.029) *and* on its bets in aggregate (bias −0.018). Phases 1–2
   are exhausted — confirmed null, as the discipline expects.
2. **The original "ECE > 0.08 → throttle Kelly" rationale was built on a
   noise-inflated per-window ECE.** Pooled + decomposed, that barrier doesn't
   exist. So the 1/6 throttle is justified by **sample size / outcome variance**
   (80 bets, 5 years), not by miscalibration.
3. **A modest Kelly bump is defensible on calibration grounds** — there's no
   miscalibration penalty to fear — but it must be sized by variance/drawdown
   tolerance, not cranked, because n is tiny. The `growth_rescore` Kelly axis
   (growth rising to ~1/3, capped by the 5% per-bet rule) and this calibration
   read jointly support moving 1/6 → ~1/4, no higher, pending forward data.
4. **The binding constraint is n, everywhere.** 80 bets can't resolve bet-set
   calibration to better than ±0.07 ECE. Forward real-bet logging (Phase 4c) is
   now the highest-value action — it's the only way to measure the region that
   governs Kelly at adequate sample size.

### Revised next step (supersedes the one above)
Calibration modeling is done. Two concrete moves:
  * **Optional, low-risk**: bump `MONEYLINE_KELLY_FRACTION` 1/6 → 1/4 (no
    calibration barrier; growth-favored; drawdown stays acceptable at the 5%
    per-bet cap). Confirm with a 5-seed `growth_rescore` pass first.
  * **Highest-value**: stand up Phase 4c forward calibration + CLV logging so
    the bet-set question is answerable on real n within months.

---

## Reproducing (once built)

```bash
# Phase 0: pooled calibration diagnostics + reliability plot
python -m scripts.calibration_diagnostics --save data/calibration_diagnostics.json

# Phase 1/2: calibrator + source-fix A/Bs (region-ECE + WF ROI/CLV)
python -m moneyline.backtest --preset fundamentals --seed 42 --save data/cal_ab.json

# Phase 3: calibration-stress growth sim → Kelly fraction
python -m scripts.growth_rescore --files data/loose_pool_s*.json --calibration-stress
```
