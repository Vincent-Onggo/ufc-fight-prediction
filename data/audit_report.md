# UFC O/U Model — Part 1 Forensic Audit Report

**Scope:** Silent correctness bugs across temporal integrity, data integrity, train/score parity, calibration integrity, bet simulation, cache consistency, and feature-audit cross-check.
**Status:** Audit only. No code changes made. Awaiting fix-list approval.
**Date:** 2026-04-18

---

## ⚠️ STOP-THE-LINE FINDING

Per the meta rule ("stop if you find a bug that invalidates all prior walk-forward results") — one P0 meets that bar and is called out first:

> **`scripts/walk_forward_backtest.py` scores folds with the *uncalibrated* base classifier, not the production `CalibratedModel`. Every metric in `data/wf_*.json` (Brier 0.2297, ROI +5.51%, ECE 0.1179) is measured on a model that is *not* the model you ship.**

Until this is fixed, none of the WF snapshots can be compared to each other or to any future "post-fix" result on a like-for-like basis. The observed ECE regression (0.1083 → 0.1179) may be entirely an artifact of measuring an uncalibrated head.

Details: **D-1** below.

---

## Executive Summary

| # | Severity | Category | Finding | Invalidates |
|---|----------|----------|---------|-------------|
| D-1 | **P0** | Calibration | WF backtest uses uncalibrated `base_model.predict_proba` | All `data/wf_*.json` metrics |
| A-1 | **P0** | Temporal | `impute_with_weight_class_averages` computes means on full df (future→past leak), fires on ~45% of fights | All training / WF results |
| B-1 | **P0** | Data | `referee_decision_rate` always 0 (SQL `LIKE '%Decision%'` never matches `U-DEC`/`S-DEC`/`M-DEC`) | Any gain attributed to this feature |
| B-2 | **P0** | Data | `commission_decision_rate` same bug, always 0 when present | Any gain attributed to this feature |
| B-3 | **P0** | Data | `is_title_fight` 100% zero in feature matrix (8505 rows) | Any gain attributed to this feature |
| C-1 | **P1** | Parity | `predict/score_card.py` missing cardio_pace / venue / commission / style_clash / market feature groups | Live predictions diverge from training |
| E-1 | **P1** | Bet sim | `-110/-110` default odds in `bet_log.py` / `display.py` / dashboard fabricate phantom edges for fights with no real odds | Displayed wagers + bet log |
| F-1 | **P1** | Cache | `df = build_feature_matrix()` called once and reused across folds; combined with A-1 means the leak is baked into every fold | WF per-fold independence |
| G-1 | **P1** | Feature audit | `market_main_line` still in feature matrix (r=1.0 with `market_p_over_2_5`) despite being removed from `market_features.py` output | Feature importance readings |
| G-2 | **P2** | Feature audit | `sig_strikes_per_min` ↔ `cardio_ssl_pm_r1r2` r=0.97; several VIF > 100 (`f1_recent_finish_rate` = 166) | Coefficient / SHAP stability |
| A-2 | **P2** | Temporal | `styles/matchup_matrix.py:as_of_date <= f.event_date` non-strict filter | Decorative (not used in training) |

**Net read:** two of the three "improvement" features (venue/commission derivatives, referee effects) are silently zero. The WF number you have been tuning against is measuring the wrong model. Recommend halting any downstream tuning (half-life sweep, blend alpha sweep, confidence gate sweep) until D-1 and A-1 are resolved and a new `wf_post_audit.json` baseline exists.

---

## A. Temporal Integrity

### A-1 [P0] Weight-class imputation leaks future into past
- **File:** `features/engineer.py:296-341` (`impute_with_weight_class_averages`)
- **Bug:** Weight-class means are computed over the *entire* feature matrix `df` with no `as_of_date` filter. Fights in 2015 receive imputed values derived from fights in 2024.
- **Blast radius:** `data/feature_audit.json` shows imputation fires on ~45% of rows. Any feature that is NaN at the fighter-history level (early-career fights, short records) inherits an averaged signal that includes future fights.
- **Evidence:** confirmed by reading the function body — there is no temporal mask before the `groupby(weight_class).mean()` call.
- **Likely effect:** inflated training metrics; understates the true "cold start" problem; contaminates the WF folds (since the same leaked imputation is baked into the cached feature matrix — see F-1).

### A-2 [P2] Non-strict date filter in matchup matrix
- **File:** `styles/matchup_matrix.py` — `as_of_date <= f.event_date` (rather than `<`).
- **Status:** decorative. Confirmed not wired into the training feature pipeline, so this does not leak into the model. Flagging so it is not accidentally promoted.

### A-OK Fighter features use strict `<`
- **File:** `features/duration_features.py:compute_fighter_features` — uses `f.event_date < ?`. No leak on the per-fighter path.

---

## B. Data Integrity

### B-1 [P0] `referee_decision_rate` is always 0
- **File:** `database/db.py:309-310` (`get_referee_stats_before`)
- **Bug:** SQL filter `method LIKE '%Decision%'`. Actual `method` values in the `fights` table are `U-DEC`, `S-DEC`, `M-DEC` — the substring "Decision" never appears.
- **Evidence:** direct DB query: `referee_decision_rate` mean=0, std=0 across 7937 non-null rows.
- **Effect:** any recent WF gain attributed to the referee feature family is a false positive. The feature is structurally zero.

### B-2 [P0] `commission_decision_rate` same bug
- **File:** `features/venue_commission.py:201` — mirrors the `LIKE '%Decision%'` pattern.
- **Evidence:** 1449 NaN + remaining rows all 0.
- **Effect:** identical to B-1.

### B-3 [P0] `is_title_fight` is 100% zero
- **Evidence:** `data/feature_matrix.parquet` inspection — `is_title_fight` column is 0 for all 8505 rows.
- **Root cause:** not diagnosed in this audit; either the scraper never writes `True` or the column derivation in `features/engineer.py` checks the wrong field. Needs triage before the fix list is finalized.
- **Effect:** any model credit for "title fights go longer" is spurious; the feature provides no signal.

### B-4 [P2] Odds coverage is incomplete and single-sourced
- **Evidence:** `odds_rounds` has 5192 rows, single source `bestfightodds`, all scraped 2026-04-04 (post-hoc). Coverage by year: 2021 ≈ 90%, 2025 ≈ 69%.
- **Effect:** systematic survivorship; fights with no odds are dropped from real-odds backtest. Combined with E-1 below, this creates a subtle bias: the training set sees market features for some fights and NaN for others, and that NaN pattern is itself correlated with event recency.

---

## C. Train/Score Parity

### C-1 [P1] `predict/score_card.py` computes a strict subset of training features
- **File:** `predict/score_card.py` — `score_fight` / `compute_features_for_upcoming`.
- **Missing at serve time (present at train):** `cardio_pace_*`, `venue_*` / `commission_*`, `style_clash_*`, some `market_*` keys.
- **Effect:** XGBoost/LightGBM will encounter NaN at serve time for features the model relied on during training. The model *will* still predict (tree models handle NaN natively), but the default-direction branches were fit assuming a *different* NaN pattern than the one served.
- **Additional mismatches noted:**
  - `predict/score_card.py:168-169` — defaults `book_over_odds = -110`, `book_under_odds = -110` when odds are missing. See E-1 for downstream effect.
  - `predict/score_card.py:291` — hard-codes `is_small_cage = 0`. APEX fights in training have `is_small_cage = 1`, so the serve distribution cannot match.

### C-OK Training path
- `models/train_over_under.train_over_under_model` (lines 170–228) *does* calibrate. The production pickle on disk *is* a `CalibratedModel`. The divergence is only in the WF script (D-1), not in the production serving path.

---

## D. Calibration Integrity

### D-1 [P0] WF backtest does not apply calibration
- **File:** `scripts/walk_forward_backtest.py:158-162`
- **Bug:** The fold trains `base_model = XGBClassifier(...)` and then calls `base_model.predict_proba(X_val)` directly. No `CalibratedModel` wrapper. No isotonic / Platt / temperature step. ECE/Brier/log-loss are all computed on the raw classifier output.
- **Why this matters:** the production model at serve time is always a `CalibratedModel` (see `models/train_over_under.py:170-228`). The WF script therefore measures a model that is *not the one you deploy*. Any time you compare two WF snapshots, you are comparing two *uncalibrated* models, and their relative ordering is not guaranteed to match the relative ordering of their calibrated deployed counterparts.
- **Concrete implication for the observed regression:**
  - Brier 0.2297 and ECE 0.1179 are the raw XGBoost outputs. The production serve path with isotonic calibration will almost certainly have lower ECE than 0.1179.
  - The "ECE got worse" signal (0.1083 → 0.1179) may be explained entirely by feature-set changes affecting the *raw* head more than they affect the *calibrated* head, and the user has no way to tell without re-running.
- **Fix (for Part 2 only):** wrap `base_model` in `CalibratedModel` using `models/calibration.py:select_best_calibrator` or `cross_fit_oof_predictions`, fit per-fold on the fold's train window, then score `X_val`. Do not fit the calibrator on any data overlapping the eval window.

### D-2 [P1] `walk_forward_cv` in training module calibrates, but WF script bypasses it
- **File:** `models/train_over_under.py:381-383` — the function `walk_forward_cv` does call calibration. But the backtest script reimplements the loop without it.
- **Effect:** two parallel WF implementations, one correct, one not. The user's `data/wf_*.json` files come from the incorrect one.

### D-OK Cross-fit OOF helper
- **File:** `models/calibration.py:cross_fit_oof_predictions` — chronological 5-fold; fold boundaries are disjoint; refit per fold. No overlap detected.
- **File:** `models/calibration.py:select_best_calibrator` — uses 80/20 split for *selection*, then refits on all training data. `cal_ece` in the returned dict is the 20% eval slice, not a full CV estimate. Callers should not treat `cal_ece` as the production ECE.

---

## E. Bet Simulation

### E-1 [P1] `-110/-110` default odds fabricate phantom edges
- **Files:**
  - `predict/bet_log.py:_extract_bets` — `.get("book_over_odds", -110)`
  - `predict/display.py:65-66, 161-162`
  - `dashboard/pages/4_score_card.py:108-109, 139-140`
- **Bug:** when a fight has no real sportsbook odds, all three paths default to symmetric `-110/-110`. `no_vig_probabilities(-110, -110)` returns exactly `(0.5, 0.5)`. Any model probability ≠ 0.5 therefore shows up as a non-zero edge.
- **Effect:** phantom bets get logged and displayed at the de-facto implied-price of 0.5, which is almost never the true market. The bet log's historical ROI inherits this contamination.
- **Downstream:** `models/evaluate.py:192` has a sibling pattern — `implied_probs = np.full_like(y_proba, 0.5)` fallback when odds are missing. Same class of bug in evaluation.

### E-2 [OK] Kelly / no-vig math
- Hand-verified: `american_to_decimal(+150) = 2.50`, `american_to_decimal(-200) = 1.50`, `american_to_decimal(+100) = 2.00`. `no_vig_probabilities` normalization correct. `fractional_kelly` math correct.

### E-3 [OK] Push handling
- 40 "Overturned" method rows in `fights` are correctly excluded. No evidence of double-counting. Single duplicate `(date, f1, f2)` row (noise, not systematic).

---

## F. Cache Consistency

### F-1 [P1] Feature matrix cached once, shared across all WF folds
- **File:** `scripts/walk_forward_backtest.py:298` — `df = build_feature_matrix()` called once outside the fold loop.
- **Why it matters on its own:** not necessarily wrong *if* every feature is strictly `<` time-filtered (it would just be an optimization).
- **Why it matters given A-1:** the weight-class imputation values are computed once on the full df and then sliced per fold. Every fold's "train" window contains imputation values derived from the fold's *eval* window. The leak is not a per-fold accident; it is baked in at matrix construction.
- **Coupling risk:** any future feature that is computed at the whole-df level (rather than per-fighter with a temporal mask) will silently leak in the same way, and the cached-matrix pattern will hide it.

---

## G. Feature Audit Cross-check

### G-1 [P1] `market_main_line` duplicated in feature matrix
- **Evidence:** `data/feature_audit.json` — `market_p_over_2_5 <-> market_main_line` Pearson r = 1.0.
- **Status:** `features/market_features.py:compute_market_features` no longer emits `market_main_line` (confirmed by rereading the file — the output dict has only `market_p_over_{1_5,2_5,3_5,4_5}`, `market_has_any_odds`, `market_line_count`). Yet the column still exists in the stored parquet.
- **Cause (likely):** stale column carried over from a prior feature-matrix build. `engineer.py` is merging or renaming somewhere that keeps the old name alive. Needs triage.
- **Effect:** feature importance is split between two identical columns; SHAP readings for the market signal are halved or noisy.

### G-2 [P2] Collinearity clusters
- **Evidence:** `data/feature_audit.json`
  - `sig_strikes_per_min` ↔ `cardio_ssl_pm_r1r2` r = 0.97
  - `f1_recent_finish_rate` VIF ≈ 166
  - Multiple other VIF > 100
- **Effect:** not a correctness bug, but makes feature-importance and ablation readings unreliable. Pruning one side of each near-duplicate pair would tighten interpretation.

### G-3 [P2] Feature import hygiene
- Several `market_*` keys appear in the stored feature matrix that are not in the current `compute_market_features` output. This is the same class of issue as G-1 (stale columns). A single "drop columns not in the current schema" pass at matrix build time would prevent regressions.

---

## Cross-Cutting Observations

1. **Two parallel implementations.** Calibration (`models/train_over_under.walk_forward_cv` vs `scripts/walk_forward_backtest`), bet simulation (train-time evaluator vs `predict/bet_log.py` vs `predict/display.py` vs dashboard). The four paths have subtly different handling of missing odds and missing calibration. Any of them can be "right" in isolation while the system reports wrong numbers.
2. **Silent-zero features.** Three features (`is_title_fight`, `referee_decision_rate`, `commission_decision_rate`) provide zero signal. Adding features without an audit pass means recent "gains" may be measurement noise on top of three dead inputs.
3. **Default-to-fair pattern.** The `-110/-110` and `p=0.5` defaults are the common failure mode: they look innocuous but they manufacture signal where none exists.
4. **One-shot cache hiding a leak.** The cached feature matrix pattern + global imputation means the leak is hermetic — it does not appear as a per-fold discrepancy, so standard fold-diff diagnostics would not have caught it.

---

## Recommended Fix Order (for your approval in Part 2)

Ordered so that each fix makes the next fix's measurement meaningful.

1. **D-1** — wire calibration into `scripts/walk_forward_backtest.py` per fold. *Rationale:* until this is done, no "before/after" comparison of any other fix is trustworthy. Re-run baseline → `data/wf_post_d1.json`.
2. **A-1** — move weight-class imputation inside the per-fight temporal window (or drop it entirely and let tree models handle NaN). Re-run → `data/wf_post_a1.json`.
3. **B-1 / B-2** — fix the `LIKE '%Decision%'` SQL to match `IN ('U-DEC','S-DEC','M-DEC')`. Decide whether to keep or drop the features based on post-fix signal. Re-run → `data/wf_post_b.json`.
4. **B-3** — diagnose `is_title_fight`. Either fix the scraper/derivation or drop the column. Re-run.
5. **G-1** — drop stale `market_main_line` and any other columns not emitted by current feature functions. No expected metric change; it cleans up importance readings.
6. **E-1** — remove `-110` defaults from `bet_log.py`, `display.py`, dashboard, and `evaluate.py`. Skip rather than fabricate. Expect displayed ROI to change (likely lower).
7. **C-1** — bring `score_card.py` to full feature parity with training. This is the largest change; do it last so the earlier fixes establish a stable baseline first.

After each of steps 1–4, if ROI drops, that is the correct direction — the prior ROI was inflated by the bug. Per the meta rule: measure honestly.

---

## Files Touched (reads only — zero writes)

- `scripts/walk_forward_backtest.py`
- `features/engineer.py`
- `features/duration_features.py`
- `features/market_features.py`
- `features/venue_commission.py`
- `styles/matchup_matrix.py`
- `database/db.py`
- `models/train_over_under.py`
- `models/calibration.py`
- `models/evaluate.py`
- `predict/score_card.py`
- `predict/display.py`
- `predict/kelly.py`
- `predict/bet_log.py`
- `dashboard/pages/4_score_card.py`
- `dashboard/data_layer.py`
- `data/feature_audit.json`
- `data/feature_matrix.parquet` (via DataFrame inspection)
- `data/ufc.db` (via direct SQL)

---

**End of Part 1.** Awaiting approval on the fix list above before proceeding to Part 2.
