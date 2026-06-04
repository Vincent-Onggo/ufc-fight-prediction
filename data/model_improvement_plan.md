# Plan: Improving the Moneyline Model

_Drafted 2026-05-22._

## Diagnosis

The current moneyline model is ~95% "the closing line." Permutation importance
(`data/moneyline_permutation_importance.json`):

| Feature | ΔBrier when shuffled |
|---|---|
| `p_fav_no_vig` (closing line) | 0.0107 |
| `age_diff` | 0.0059 |
| `age_above_inflection_diff` | 0.0027 |
| `recent_ko_loss_flag_dog` | 0.0017 |
| `recent_ko_loss_flag_fav` | 0.0011 |

WF Brier ~0.199, barely separated from a market-only baseline.

### Three structural problems

1. **The model can't beat the line because it *is* the line.** `train_moneyline.py`
   feeds the closing no-vig prob in as the dominant feature; `moneyline/backtest.py`
   places bets at that same closing line. `schema.sql:124`: "Closing-line snapshots
   only — opening lines are not archived."
2. **Evaluation is underpowered.** Backtests run 80-130 bets with ROI 95% CIs like
   [1.7%, 38%]. CLAUDE.md says ~385 bets needed for significance.
3. **Calibration isn't betting-grade.** ECE ~0.09-0.10 vs the 0.02 target; this is
   why `KELLY_FRACTION` is throttled to 1/12.

Every May A/B failed (track record, style, microstructure, recent-form, method,
mirror aug, segment calibration). Bagging returned byte-identical metrics across
all configs — a no-op bug. Feature engineering on UFCStats fundamentals has hit
diminishing returns.

## Plan

### Phase 0 — Make the measurement honest
- 0a. Fix or delete the bagging script (identical output = `selective_std_threshold`
  never takes effect).
- 0b. Paired significance test: fundamentals vs market-only per WF quarter on Brier.
- 0c. Power analysis: how many quarters until the ROI CI excludes 0.

### Phase 1 — Get a real placement price
- Finish the BFO opening-line backfill; add `odds_moneyline_open`.
- Re-architect: model predicts true prob; edge = model − opening; CLV = closing − opening.

### Phase 2 — Re-test drift/line-movement features on CLV
- Drift features were rejected on Brier-vs-close — the wrong metric. Re-judge on CLV.

### Phase 3 — Betting-grade calibration
- Drive ECE 0.09 → 0.02 (pooled cross-fit, Venn-Abers, or beta calibration).

### Phase 4 — If fundamentals can't beat the market, pivot
- Either edge is pure timing (capture stale opening lines), or add non-UFCStats data
  (short-notice flags, weight-miss data, injury news).

### Phase 5 — Accumulate real out-of-sample evidence
- Formalize `data/bet_log.json` logging of every pick with opening price; track
  cumulative CLV and bet count toward the 385-bet bar.

## One-line summary

Stop adding features. Fix the measurement (Phase 0), get opening-line prices
(Phase 1), and re-judge everything on CLV.

---

## Phase 0 results (2026-05-22)

Run via `python -m scripts.phase0_diagnostics`.

### 0a — Bagging is structurally doomed, not just buggy
- `BaggedLightGBM` relies on `subsample=0.8` for diversity, but LightGBM
  ignores `subsample` unless `subsample_freq > 0` — so row bagging never
  happened. Confirmed bug.
- But fixing it barely helps: per-row ensemble std max **0.024** (current)
  vs **0.028** (fixed). With only 5 features and heavily regularized trees
  the model is near-deterministic — nothing to average over.
- Selective-prediction thresholds (0.05/0.07/0.10) can never fire, which is
  exactly why `moneyline_ab_bagged.json` shows identical rows / `n_skipped=0`.
- **Action: abandon the bagging/selective-prediction line entirely.**

### 0b — Fundamentals do NOT significantly beat the market
Paired per-quarter WF Brier, 16 quarters (2022-Q1 .. 2026-Q1):
- Fundamentals won 11/16 quarters; weighted mean ΔBrier **+0.0025**.
- Paired t-test **t=+1.76, p=0.099** — not significant.
- Sign test **p=0.21** — not significant.
- Recent quarters (2025-Q3, 2025-Q4) the model is *worse* than market.
- **Verdict: the 5-feature model is, within noise, just the closing line.**

### Implication
Phase 1 (opening-line prices + CLV) is no longer optional — there is no
measurable edge to tune against the closing line. Proceed to Phase 1.

## Phase 1 sanity check (2026-05-23)

Run via `python -m scripts.phase1_open_vs_close`. Uses the 927 fights
already in `odds_moneyline` with both `bestfightodds_open` and
`bestfightodds_close` snapshots.

### Line movement
Mean abs open->close move = **+0.068** in no-vig prob. 71.6% of fights
move >3%, 54.6% move >5%, 21.4% move >10%. The line is materially
different at open vs close on the vast majority of fights.

### Closing line strictly dominates opening line
- Brier(open)  = 0.2120
- Brier(close) = 0.1982
- ΔBrier = **+0.0137** (5.5x the Phase 0b fundamentals-vs-market delta).

### Line-follower edge is large
When the no-vig prob moves >2% toward a side, that side wins far more
often than the *opener* priced:
- toward favorite: n=446, win=76.5%, opener_implied=65.3%, edge=+11.2%
- toward underdog: n=304, win=44.7%, opener_implied=36.9%, edge=+7.8%

### Verdict
The Phase 0 "no edge" finding was framing the model against the wrong
opponent. Framed against the opening line, the edge is obvious and large.

### Backfill status
101/347 events done -> 927 fights with full snapshots. ~246 events left,
~1.5-2 hr of scraping to bring the modeling pool to ~2800 fights.
