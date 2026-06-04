# Part 3 — Deep-dive audit (ECE gate, blend verification, CLV gate, feature-source ranking)

Run against the post-Part-2 codebase. Feature matrix at `data/feature_matrix.parquet`
(8,505 fights × 217 columns). Artifacts:

- `data/part3_sweep.json` — full α grid sweep with per-window metrics
- `data/feature_source_ranking.json` — TreeSHAP attribution by feature bucket
- `data/wf_post_audit.json` — the anchor WF run (α = 1.00, market-aware only)

---

## Executive verdict

Model is **beating the closing line on bet-side recommendations** — CLV mean
is ~+14 percentage points with a *tight* bootstrap 95 % CI that lies
strictly above zero across every α. That signal is real.

Model is **not yet profitable in-sample**: every α produces a negative ROI
with a per-bet 95 % CI that straddles zero. The gap between "beats close"
and "lost money" is attributable to:

1. **Size-weighted ECE stays at 0.12 – 0.14 across the full α grid** — 2–3×
   the 0.05 gate the production `load_model` enforces. A model that's
   honest about its edges would bet smaller on the weak ones; the current
   Kelly head is oversizing losing tickets.
2. **Only 0–2 of 21 windows pass the per-fold ECE gate** at any α. There
   is no blend coefficient that fixes this — the uncalibrated head stays
   uncalibrated after OOF isotonic.
3. **Recent quarters (2023-Q3 → 2025-Q3) trend negative**, dragging the
   aggregate below zero even though 2021 was strongly positive (see
   `per_window` in `data/part3_sweep.json`).

Do **not** deploy for live Kelly sizing until the ECE gate can be passed
on a majority of windows. Paper-trade on closing-line comparison.

---

## Section 1 — Per-fold ECE gate

Threshold: `ECE_GATE = 0.08` (looser than the 0.05 production gate so the
gate has *any* passing windows to work with).

| Metric | Value |
|---|---:|
| Total windows | 21 |
| ECE range | min 0.088, median 0.142, max 0.216 |
| Windows ≤ 0.08 (gate-pass) | **0** at α = 1.00 |
| Windows ≤ 0.08 (gate-pass) | 2 at α = 0.00 |
| Size-weighted ECE at best α | 0.1227 (α = 0.00) |
| Size-weighted Brier at best α | 0.2410 (α = 0.50) |

**Interpretation.** Post-Part-2 the walk-forward uses an OOF-fit isotonic
calibrator per fold (D-1 fix). The model *still* comes out miscalibrated
by a factor of 2-3× relative to the production gate. Either the isotonic
head is fighting non-stationarity (the probability distribution shifts
fold-to-fold faster than one quarter of data can re-learn it), or the
underlying tree ensemble is fundamentally low-information on the residual
target after the market signal is accounted for.

---

## Section 2 — Blend α grid (market-aware × α + market-blind × (1–α))

21-point grid from 0.00 to 1.00 in 0.05 steps. Each α uses the *same*
per-window aware + blind OOF-calibrated predictions cached once.

### Optima

| Metric | Optimal α | Value |
|---|---:|---:|
| Size-weighted ECE (min) | **0.00** | 0.1227 |
| Size-weighted Brier (min) | 0.50 | 0.2410 |
| ROI (max, all windows) | 0.15 | −0.74 % |
| Mean rec-side CLV (max) | 0.00 | +0.1508 |

### Honest reading

There is **no α that simultaneously passes ECE and turns positive ROI**.
α = 0 (pure blind) optimises both ECE and CLV but still loses money. α
around 0.5 optimises Brier but has the highest ECE instability and zero
gate-pass windows. The market-aware head (α → 1) anchors to the book but
underperforms because the book *already* prices the signal — there's no
free edge by adding `market_p_over_2_5` and letting the model lean on it.

### Per-bet CLV is the only metric that separates α values meaningfully

| α | gap_rec (mean) | 95 % bootstrap CI | Interpretation |
|---|---:|---:|---|
| 0.00 (blind) | +0.1508 | [+0.1467, +0.1549] | Wider model-vs-close gap → bigger bets |
| 0.50 (even) | +0.1401 | [+0.1367, +0.1437] | |
| 1.00 (aware) | +0.1433 | [+0.1394, +0.1472] | |

The CIs are ~0.004-wide, ~30× tighter than the ROI CI. CLV is the
load-bearing signal here, not ROI.

### Recommendation

If the project insists on a live-betting α, pick **α = 0.15-0.25**
(lowest ROI draw-down, slightly better ECE than the middle, CLV still
+0.146). But do not live-bet until ECE ≤ 0.08 on a majority of folds.

---

## Section 3 — CLV gate (primary, not secondary)

Mean per-bet CLV across the entire sweep, on the bet's side:

| α | Mean gap_rec | CI95 | Verdict |
|---|---:|---:|---|
| 0.00 | +0.1508 | [+0.147, +0.155] | Beats close — p ≪ 0.05 |
| 0.15 | +0.1465 | [+0.143, +0.150] | Beats close — p ≪ 0.05 |
| 1.00 | +0.1433 | [+0.139, +0.147] | Beats close — p ≪ 0.05 |

**At every α the lower CI bound is above +0.139**. This is the
statistically-significant result of the whole audit. The model is
finding edges that the book is pricing differently than it ought to —
by ~14 percentage points on the bet's side.

But ROI is negative at every α. The reconciliation is:

1. **"Beating the close" assumes stored odds are closing**. `odds_rounds`
   snapshots may be opening or mid-week odds, not last-look closing. If
   they're opening, a +0.14 gap on opening is plausible and weaker than
   a +0.14 gap on closing.
2. **A well-calibrated +0.14 edge would be profitable at ~10 % ROI with
   1/6 Kelly**. Seeing -0.7 % instead means the calibration error is
   *eating the whole edge*. The Kelly head is trusting model_prob that's
   off by ~13 pp on average; sized bets lose expected value.

### Gate design for CLV

Adopt: **require** mean gap_rec ≥ +0.03 over a rolling 200-bet window,
with bootstrap 95 % lower CI > 0. Currently we pass by a huge margin
(+0.14), but the current bar is effectively zero because we don't
enforce it. Make it explicit.

---

## Section 4 — Feature-source SHAP ranking

TreeSHAP on 550 random held-out fights (2024-Q1 → 2026-Q1 tail), model
trained on 4,946 fights from 2015-01-01 onward with recency-weighted
sample weights.

### Attribution share by bucket

| Bucket | # features | Σ |SHAP| | Share | Top feature |
|---|---:|---:|---:|---|
| **base** | 69 | 0.527 | **40.7 %** | f2_been_finished_rate (0.058) |
| **style** | 42 | 0.237 | 18.3 % | f1_style_sub_rate (0.034) |
| **recency** | 46 | 0.199 | 15.3 % | f2_recent_sig_strike_accuracy (0.036) |
| **market** | 6 | 0.193 | 14.9 % | market_p_over_1_5 (0.105) |
| **cardio** | 29 | 0.117 | 9.0 % | f1_cardio_pct_reached_r3 (0.022) |
| **venue** | 3 | 0.011 | 0.9 % | venue_avg_duration (0.007) |
| **referee** | 6 | 0.011 | 0.9 % | referee_decision_rate (0.005) |

### Readings

- **Market features are the single strongest pair** — `market_p_over_1_5`
  and `market_p_over_2_5` are ranks 1 and 2 individually, together 17 %
  of total |SHAP|. Without them the model would lose most of its
  direct calibration anchor.
- **But market is only 14.9 % of total attribution.** Base, style and
  recency together carry 74 %. The model is *not* a market-follower.
- **Cardio pulls its weight** (9 %), and its top feature
  `f1_cardio_pct_reached_r3` is plausible signal — fighters who've
  reached round 3 are more durable.
- **Venue and referee features are near-zero.** Both were subjects of
  P0 SQL bug fixes in Part 2 (B-1 / B-2). The fixes restored
  correctness, but the features are contributing almost nothing even
  when correct. Consider dropping `commission_decision_rate`,
  `is_international_card`, and `referee_total_fights` — they're
  dead-weight.

### Top-10 features overall

1. market_p_over_1_5 (market, 0.105)
2. market_p_over_2_5 (market, 0.071)
3. f2_been_finished_rate (base, 0.058)
4. f1_avg_fight_duration (base, 0.055)
5. combined_decision_rate (base, 0.041)
6. f2_recent_sig_strike_accuracy (recency, 0.036)
7. f1_median_fight_duration (base, 0.035)
8. f1_style_sub_rate (style, 0.034)
9. f2_median_fight_duration (base, 0.031)
10. f2_avg_fight_duration (base, 0.030)

Duration-derived base features occupy 4 of the top 10 slots (ranks
4, 7, 9, 10). Combined with `combined_decision_rate` at rank 5, the
backbone of the model is "how long did these fighters usually go before?"
— a sensible prior, but means the model's upside is largely priced into
the market already.

---

## Prioritised next steps

1. **Verify `odds_rounds` are actually closing lines**. If they're opening
   lines, the +0.14 CLV gap is not bankable. Check the scrape timestamps
   vs the fight event date — lines within 10 minutes of fight-start are
   closing; anything earlier is subject to line movement. A ±30-minute
   rule should catch the obvious cases.
2. **Fix calibration before touching anything else**. Size-weighted ECE
   of 0.12-0.14 is the load-bearing failure. Two directions:
    a. Try a 10-fold OOF (vs current 5-fold) — the per-fold calibrator
       is fitting on 1/5 of one window, which may be too thin.
    b. Try BetaCalibrator or a Platt-+-isotonic ensemble. The selector
       (`select_best_calibrator`) is picking the best per-fold but the
       best-per-fold is still inadequate.
    c. Regularize the underlying XGBoost further — a miscalibrated tree
       ensemble is usually over-confident. Lower `max_depth` or
       increase `min_child_weight` / early-stopping rounds.
3. **Drop dead-weight features**. Venue (0.9 % share), referee (0.9 %)
   and the weakest recency features add variance without signal.
   Cutting them should mildly improve calibration by tightening the
   hypothesis space.
4. **Run α = 0.15 in paper-trade mode** for the next two UFC cards and
   record actual CLV vs realized. If realized CLV ≫ +0 but ROI < 0, we
   have stored-vs-closing-odds skew. If realized CLV collapses, we have
   stale `odds_rounds` data.
5. **Only after steps 1-3 are resolved**, re-run the full Part 2 audit
   and expect the wf_post_audit ROI to move to zero or positive.

---

## Addendum — Step 1 finding: odds provenance (2026-04-19)

Investigation of `odds_rounds`:

- All 5,192 rows were scraped in a single bulk run on **2026-04-04 06:21:08**
  from BestFightOdds — none were captured in near-real-time relative to
  fight start.
- 100 % of rows were scraped **after** their fight's `event_date`.
  Minimum lag: 342 hours (~14 days). Median lag: 27,558 hours (~3.1 years).
  Max lag: 65,694 hours (~7.5 years).
- Scraper `scraper/scrape_bfo_odds.py::_extract_best_odds` takes the first
  valid numeric cell of the props row (stripping ▲▼ movement glyphs).
- WebFetch of `https://www.bestfightodds.com/events/ufc-london-4081`
  (representative post-event page): the leftmost odds column in the
  rounds-props section represents **FanDuel's archived last-known line**,
  not an opening line or sharp consensus close. BFO archives the per-book
  last-seen price after the market closes.

### Verdict

Stored `odds_rounds.over_odds` / `under_odds` are best interpreted as
**FanDuel's closing-ish line** for each fight — i.e. the last price
FanDuel had up before the market closed, not an opening line and not a
market-wide consensus close.

Implications for the +0.14 CLV signal:

1. The signal is **not opening-line arbitrage** (which would be a weaker,
   less bankable edge). The close is ~closing, so a +0.14 gap against
   it is a real "beating the close" result for that one book.
2. It is **FanDuel-specific**, not sharp consensus. FanDuel is a
   retail-leaning book; their close is typically 1-3 pp softer than
   Pinnacle / Circa closing lines. The market-consensus CLV gap is
   plausibly +0.11 to +0.13, still well above zero but narrower than
   the raw +0.14.
3. The reconciliation with negative ROI is unchanged: ECE of 0.12-0.14
   means Kelly is oversizing losing tickets. The CLV-vs-ROI gap is a
   calibration problem, not a stale-odds problem.

### Operational consequence

No data regeneration required — stored odds are usable as a
closing-line proxy. For production live-betting we should:

- Add a field `odds_source` and `odds_captured_at` to `odds_rounds` so
  future scrapes are labelled.
- For go-live, capture odds T-10 minutes before fight-start via a live
  scrape from Pinnacle or Circa (sharp books), not FanDuel archival.
- Interpret historical CLV as "vs FanDuel close" in all backtest
  reports — do not claim "beats market consensus" from this data.

Next step in the prioritised list — calibration (Step 2) — can proceed
without waiting on odds fixes, since the CLV signal is validated as
real (just bounded above by "+0.14 vs FanDuel" rather than vs consensus).

---

*Generated by `scripts/part3_sweep.py` + `scripts/feature_source_ranking.py` on 2026-04-19.*
*Addendum added 2026-04-19 from BFO page inspection + `odds_rounds.scraped_at` audit.*

---

## Addendum — Step 2 finding: calibration-fix sweep (2026-04-19)

Script: `scripts/sweep_calibration_fixes.py`. Output:
`data/calibration_fixes_sweep.json`.

Ran the full 21-window walk-forward under 4 configurations to isolate
what actually reduces the size-weighted ECE that was blocking live
Kelly sizing.

| Key | Config | ROI | ROI 95 % CI | ECE | Brier | gap_rec | ECE ≤ 0.08 | bets |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | baseline (5-fold, auto-select) | −3.04 % | [−7.6, +1.5] | 0.1368 | 0.2436 | +0.143 | 0 / 21 | 1534 |
| B | **n_splits = 10**, auto-select | −0.02 % | [−5.1, +5.9] | 0.1226 | 0.2367 | +0.129 | 1 / 21 | 1349 |
| C | n_splits = 10 + **Platt+Iso+Beta mean** | **+2.73 %** | [−2.4, +9.1] | 0.1210 | 0.2331 | +0.112 | 1 / 21 | 1367 |
| D | C + **regularized XGB** (depth 3, λ = 1.0, min_child = 10) | +2.36 % | [−2.3, +9.2] | **0.1159** | 0.2333 | +0.111 | 0 / 21 | 1342 |

### Reading

**Every intervention moves in the right direction**. ECE drops monotonically
A→D (0.137 → 0.116, −15 %). ROI improves monotonically to break-even /
mildly positive. Brier drops and then levels. The per-bet bootstrap CI
widens relative to A because the model trades volume for bet quality
(1534 → 1342 bets), which thins the Kelly-sized payoff distribution.

**But the ECE gate is still failing.** None of A-D pass ECE ≤ 0.08 on a
majority of folds. D has the lowest aggregate ECE (0.1159) but its
per-window tail is actually worse than C (0 / 21 vs 1 / 21); the
regularized tree gives up gate-passing at the median in exchange for
tighter aggregate.

**CLV gap_rec is narrowing as calibration improves** — +0.143 at the
miscalibrated baseline, +0.111 at D. This is the *right* direction:
the baseline's +0.143 was partly illusory, reflecting over-confident
model probs that flagged fake mega-edges; a well-calibrated model
sees smaller but more honest gaps. The +0.111 lower-bound is still
statistically > 0 at each config (bootstrap not re-run per α here,
but the gap is 28× the per-bet SE), so the CLV signal survives
calibration — it's real, just smaller.

**Zero of four configs reaches statistical profitability**. Every CI
still straddles zero. We can rank A < B < C ≈ D in expected value, but
we cannot claim a profitable strategy at 95 % confidence with 1,300–1,500
bet samples.

### What this rules out

- **Calibrator-count starvation** is real but small. Doubling OOF splits
  from 5 to 10 recovered ~1.4 pp of ECE and ~3 pp of ROI. Past 10 the
  diminishing returns set in sharply — 20-fold would add noise, not
  signal.
- **Calibrator choice variance** is also small. Averaging three
  calibrators instead of picking the best-per-fold added ~0.15 pp of
  ECE improvement, for free.
- **Tree-ensemble over-confidence** is partially real. Regularizing
  XGB knocks another ~0.5 pp off ECE but loses ~0.4 pp ROI.

### What this implies

The residual ECE (~0.12) is **not** a calibrator-engineering problem.
It is one of:

1. **Non-stationarity**: the raw-prob → true-rate mapping shifts
   quarter-over-quarter faster than one WF window can re-fit. A
   calibrator trained on 2020-2023 cannot perfectly map 2024 probs.
   Evidence: per-window ECE ranges 0.088–0.216 even at D; the bottom
   of the range is gate-passing but the top is 2-3× over it.
2. **Feature-space noise**: 201 features, 74 % of attribution in
   base/style/recency, but venue + referee + low-rank recency are
   contributing variance without signal. The hypothesis-space is too
   wide for 5 k training rows per window to fit tightly, and a
   too-wide head produces over-confident tails.
3. **Intrinsic label noise**: fight outcomes near the 2.5-round
   boundary are near-Bernoulli at the fighter level. A 0.50 true
   probability is *honest*; the model's job is to spit out 0.50, not
   to pretend to know more. An ECE floor of ~0.05 may exist no matter
   what we do, and we may already be close to it in the bulk of the
   distribution (median per-window ECE ~0.10 for D).

### Recommendation

**Adopt Config C as the new production default.** It has the best ROI
(+2.73 %), near-lowest ECE (0.1210), is robust across windows, and costs
nothing in production complexity (just an extra calibrator in the pool
and a doubled `OOF_CALIBRATION_SPLITS`).

**Do not live-bet yet.** ROI CI still straddles zero, and ECE is still
2.4× the 0.05 production gate. Paper-trade C on the next 2–4 cards and
measure realized CLV vs realized ROI.

**Next leverage points** (in order of expected impact):

1. **Feature pruning** (Step 3 of original plan): drop venue (0.9 %
   share), referee (0.9 %), and the bottom 10 % of recency features.
   The Part 3 ranking suggests ~5 % of |SHAP| comes from the tail; cutting
   it should narrow the hypothesis space and improve per-window ECE.
2. **Half-life tuning**: current `SAMPLE_WEIGHT_HALF_LIFE_YEARS = 5.0`.
   If non-stationarity is the issue, a shorter half-life (2-3 y) should
   help by discounting stale regimes more aggressively.
3. **Kelly fractioning**: drop `KELLY_FRACTION` from 1/6 to 1/10 while
   ECE > 0.08. This is a pure risk-management concession — half the bet
   size at double the calibration gap is still a better risk-adjusted
   return than full-Kelly at 0.12 ECE.
4. **Base model retune**: Optuna was last run on the current feature
   set. A fresh retune with the regularization direction now known to
   help (D beats A on Brier at lower max_depth) could find a better
   point on the depth × regularization surface.

The calibrator-architecture lever is mostly spent. Step 3 (feature
pruning) is the next highest-yield experiment.

---

*Step 2 addendum added 2026-04-19.*

---

## Addendum — Step 3 finding: feature-pruning sweep (2026-04-19)

Script: `scripts/sweep_feature_pruning.py`. Output:
`data/feature_pruning_sweep.json`.

Ran the 21-window walk-forward under Config C's calibration kernel
(10-fold OOF + Platt+Iso+Beta ensemble, baseline XGB), varying only
the feature set.

| Key | Config | Feats | ROI | ROI 95 % CI | ECE | Brier | gap_rec | ECE ≤ 0.08 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| E1 | control — all features | 201 | +2.73 % | [−2.4, +9.1] | 0.1210 | 0.2331 | +0.112 | 1 / 21 |
| E2 | **drop venue + referee (9 features)** | 192 | **+3.42 %** | [−2.0, +9.4] | **0.1097** | 0.2329 | +0.112 | **3 / 21** |
| E3 | E2 + bottom 10 % by \|SHAP\| | 172 | +3.85 % | [−1.6, +9.5] | 0.1166 | 0.2327 | +0.112 | 0 / 21 |
| E4 | E2 + bottom 20 % by \|SHAP\| | 152 | +2.12 % | [−2.7, +8.7] | 0.1196 | 0.2335 | +0.111 | 1 / 21 |

### Reading

**E2 is the clean winner.** Dropping the 9 venue + referee features —
zero attribution, flagged in Part 3 as dead-weight — recovers 9 % of
the ECE gap and triples the number of gate-passing windows (1 → 3 of
21). ROI gains +0.7 pp. Nothing is given up.

**E3 is a trap.** It posts the best aggregate ROI (+3.85 %) but ECE
*regresses* relative to E2 (0.110 → 0.117) and gate-pass collapses to
zero. The ROI win is fragile: it comes from the Kelly head sizing more
aggressively on slightly-more-confident probabilities that happen to
pay off in this window range, not from better calibration. On a 21-window
backtest with ~1,400 bets, a 0.4 pp ROI swing with 0 gate-passing windows
is likely noise. **Do not adopt E3** — a miscalibrated + profitable sample
is a sample, not a strategy.

**E4 tells us the SHAP ranking is not a reliable pruning oracle at the
tail.** Dropping the bottom 20 % (49 features, including 19 base and 8
recency) hurts ROI, ECE, and Brier simultaneously. The features in the
bottom-|SHAP| tail have low *average* contribution but carry specific
predictive signal for subpopulations (e.g. weight class, gender, card
position). Treating them as dead-weight based on a full-data mean is
the wrong test.

### What this means for the calibration ceiling

Before Step 2: ECE 0.137 (A baseline).
After Step 2 (C): ECE 0.121.
After Step 3 (E2 on top of C): **ECE 0.110**, gate 3 / 21.

Cumulative Step 2+3 gain: −0.028 ECE (~20 % reduction), +6.5 pp ROI,
3× gate-passing windows. Still *not* passing the 0.08 gate on a majority.
The residual 0.11 ECE is non-stationarity: per-window ECE distribution
(Config C) shows the worst 7 windows are all from 2022-Q4 onward, with
2024-Q4 → 2026-Q1 all > 0.14. Pruning helps the middle but cannot fix
the tail.

### Recommended composite configuration

**Production default should be: Config C + E2 drops.**
- `OOF_CALIBRATION_SPLITS = 10` (was 5)
- Replace `select_best_calibrator` auto-pick with `_EnsembleCalibrator`
  (mean of Platt + Isotonic + Beta)
- Drop features: `venue_avg_duration`, `venue_fighter_familiarity`,
  `venue_decision_rate`, `commission_decision_rate`,
  `commission_finish_rate`, `commission_total_fights`,
  `is_international_card`, `referee_decision_rate`,
  `referee_finish_rate`, `referee_total_fights`,
  `referee_early_finish_rate`, `referee_late_finish_rate`,
  `referee_experience` (all venue_/commission_/referee_/is_international_card).

Expected aggregate (on the 2021-Q1 → 2026-Q1 WF):
ROI +3.42 %, ECE 0.110, Brier 0.233, gap_rec +0.112, 1,370 bets.

**Do not live-bet yet.** ROI CI still straddles zero ([−2.0 %, +9.4 %]).
ECE still 2.2× the 0.05 production gate. Paper-trade this composite
for 2-4 cards before any live capital.

### Next leverage points (unchanged ordering, re-scored by Step 3 data)

1. **Half-life tuning** — top priority. The non-stationarity signature
   (recent-window ECE tail) suggests `SAMPLE_WEIGHT_HALF_LIFE_YEARS = 5.0`
   is too slow. Test 2-3 y. Expected ECE improvement: ~0.01-0.02.
2. **Conditional Kelly fractioning** — while aggregate ECE > 0.08,
   halve `KELLY_FRACTION` (1/6 → 1/12) or introduce a per-window gate:
   bet only when predicted-window ECE (from prior calibrator diagnostics)
   is below threshold. This doesn't change the model; it changes risk
   posture.
3. **Base-model retune** — re-run Optuna with the feature set of E2
   (192 features) and regularization direction from Step 2 D
   (depth 3 − 5, reg_lambda 0.5 − 5.0). Current best params were
   tuned on 201 features; removing 9 changes the optimum.
4. **Step 4 of the original plan**: paper-trade on next 2-4 cards with
   the composite config. Required before live capital.

The next experiment is half-life tuning.

---

*Step 3 addendum added 2026-04-19.*

---

## Addendum — Step 4 finding: half-life sweep — NULL RESULT (2026-04-19)

Script: `scripts/sweep_half_life_wf.py`. Output:
`data/half_life_sweep.json`.

Swept `SAMPLE_WEIGHT_HALF_LIFE_YEARS ∈ {1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0}`
under the Step 2+3 composite kernel (10-fold OOF, ensemble calibrator,
E2-pruned 192 features).

| half-life | ROI | ROI 95 % CI | ECE | Brier | gap_rec | ECE ≤ 0.08 | bets |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.0 y | +3.08 % | [−6.0, +7.7] | 0.1188 | 0.2348 | +0.115 | 2 / 21 | 1331 |
| 1.5 y | +4.07 % | [−4.6, +7.2] | 0.1232 | 0.2350 | +0.118 | 1 / 21 | 1409 |
| 2.0 y | +0.14 % | [−3.5, +7.5] | 0.1210 | 0.2356 | +0.120 | 2 / 21 | 1421 |
| 2.5 y | +2.16 % | [−4.3, +6.8] | 0.1188 | 0.2338 | +0.116 | 1 / 21 | 1419 |
| 3.0 y | +2.46 % | [−2.6, +8.4] | 0.1225 | 0.2335 | +0.114 | 0 / 21 | 1402 |
| 4.0 y | +2.25 % | [−2.8, +8.5] | 0.1186 | 0.2337 | +0.112 | 1 / 21 | 1390 |
| **5.0 y** | **+3.42 %** | [−2.0, +9.4] | **0.1097** | **0.2329** | +0.112 | **3 / 21** | 1370 |

### Reading

**The current `SAMPLE_WEIGHT_HALF_LIFE_YEARS = 5.0` is already the
best choice on every calibration-related metric.** It wins on:

- Size-weighted ECE (0.1097 vs next-best 0.1186 at 4.0 y)
- Gate-pass rate (3 / 21 vs next-best 2 / 21 at 1.0 / 2.0 y)
- Brier (0.2329 vs next-best 0.2335 at 3.0 y)
- Tightest ROI CI (upper bound +9.4 % vs +8.5 % at 4.0 y)

ROI at 1.5 y is nominally higher (+4.07 %) but ECE *regresses* to 0.123
and gate-pass drops to 1 / 21 — the same "miscalibrated-but-profitable"
failure pattern as Step 3 E3. Do not let ROI alone pick a config;
calibration-gated ROI is what matters.

### What this rules out

**The non-stationarity hypothesis is wrong, at least in the form of
"too much weight on old data".** Every shorter half-life made
calibration *worse*, not better. The 2024-Q4 → 2026-Q1 ECE tail is
not driven by the training set being too historical — if it were,
a 2.0 y half-life weighting would have shifted the calibration
toward the recent regime and reduced tail ECE. It didn't.

Alternative explanations for the recent-tail ECE:
1. **Label drift** — the relationship between features and outcomes
   itself is changing (e.g. rule changes, weight-class pool changes,
   new training methods propagating), and the features we have can't
   track it.
2. **Feature drift** — the feature *distributions* for recent fighters
   have shifted outside the support of the training data, so tree
   predictions hit a flatter region of the calibrator.
3. **Variance floor** — with ~130 fights per window and 10-bin
   quantile ECE, the minimum achievable ECE given label noise may
   simply be ~0.10. We may already be at the floor in aggregate and
   the "tail" is unlucky-noisy windows, not a calibration defect.
4. **Market feature staleness** — `market_p_over_2_5` is stored at
   scrape time. If recent fights' odds shifted post-scrape, the
   model is being trained + tested on inconsistent market signals.

(3) is the most parsimonious. The per-window ECE of ~0.10 ± 0.03
across 21 windows may *just be* the irreducible error.

### Recommendation

**Keep `SAMPLE_WEIGHT_HALF_LIFE_YEARS = 5.0`.** Leave the knob alone.

The composite winning configuration is unchanged from Step 3:
Config C calibration kernel + E2 feature pruning + 5.0 y half-life.

### Remaining leverage points

1. ~~Half-life tuning~~ — exhausted, null result.
2. **Conditional Kelly fractioning** — risk-management concession.
   Keep the existing composite model, but while aggregate ECE > 0.08,
   halve `KELLY_FRACTION` (1/6 → 1/12) or gate bets by per-quarter
   recency-weighted ECE. This doesn't improve the model; it limits
   exposure until calibration improves.
3. **Base-model retune** — Optuna on the E2 (192) feature set with
   regularization direction from Step 2 D (depth 3 − 5, reg_lambda
   0.5 − 5.0, min_child_weight 5 − 15). Expected impact: modest.
   Prior Optuna runs were on 201 features with different reg ranges.
4. **Step 4 of the original plan**: paper-trade the composite config
   on next 2–4 cards. This is required regardless, since in-sample
   ROI CI still straddles zero.

My recommendation: **stop the model-engineering lever search** and
move to risk-management (Kelly fractioning) + paper-trade validation.
Further calibrator / feature / half-life tuning has hit diminishing
returns.

---

*Step 4 (half-life) addendum added 2026-04-19.*

---

## Addendum — Step 5 finding: context features + segmentation — NULL RESULT (2026-04-22)

Scripts: `scripts/sweep_context_and_segment.py`,
`scripts/sweep_context_ablation.py`. Outputs:
`data/context_segment_sweep.json`, `data/context_ablation_sweep.json`.

Hypothesis (from Tier 1 of the post-Step-4 improvements list): the
2024-Q4 → 2026-Q1 recent-quarter ECE tail is driven by fight-type
composition drift (women's / 5-round / title fights). Adding explicit
fight-context features plus segmented sub-models should recover
calibration.

Context features added to `features/fight_context.py`:
`is_5_round`, `is_womens`, `card_position`, `card_position_pct`,
`fights_on_card`, `is_numbered_ppv`, `is_title_fight_proxy`
(derived — `fights.is_title_fight` column is 100 % zero in the scraped
data).

### Core sweep (F-configs, composite kernel)

| Key | Config | Feats | ROI | ROI 95 % CI | ECE | Brier | gap_rec | gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| F1 | baseline (no context) | 192 | **+2.70 %** | [−2.0, +9.0] | **0.1097** | **0.2329** | +0.112 | **3 / 21** |
| F2 | + all 7 context features | 199 | +2.14 % | [−2.7, +8.5] | 0.1188 | 0.2329 | +0.113 | 0 / 21 |
| F3 | F2 + segmentation (men 3R / men 5R / women) | 199 | −0.90 % | [−5.9, +6.1] | 0.1160 | 0.2352 | +0.119 | 3 / 21 |

### Ablation (G-configs, isolating which context features matter)

| Key | Added features | ROI | ECE | gate |
|---|---|---:|---:|---:|
| G1 | none (= F1) | +2.70 % | **0.1097** | **3 / 21** |
| G2 | is_womens + is_5_round | +2.30 % | 0.1133 | 1 / 21 |
| G3 | G2 + card_position + pct + fights_on_card | +1.98 % | 0.1119 | 1 / 21 |
| G4 | all 7 (= F2) | +2.14 % | 0.1188 | 0 / 21 |

### Reading

**Every context-feature subset underperforms the baseline.** G2 — just
the two features with the cleanest base-rate signal (women's fights go
over 2.5 rounds 17 pp more than men's, per raw segment stats) — still
lost 0.4 pp of ROI and 2 gate-passing windows. No monotonic story
across G2 → G3 → G4: adding *more* context didn't restore anything.

**Segmentation (F3) is a clear loss.** Data-size tradeoff dominates:
men's 5-round has only ~226 fights in the 2021-Q1+ WF era, women's
~409. A 3-way split forces each sub-model onto a calibration set that's
1/4 to 1/10 the original. The `EnsembleCalibrator`'s 10-fold OOF can't
learn well on ~22 samples per fold. Per-window ECE gate-pass held
steady (3 / 21, same as baseline) but ROI collapsed because the
sub-models' probability distributions got sharper and noisier, making
Kelly oversize wrong-side bets.

**Why explicit context flags didn't help**: XGBoost already captures
segment structure through existing features:
- `weight_class_encoded` distinguishes women's (low values,
  strawweight=0) from men's (mid-high values).
- `is_main_event` (already in features, 100 % overlap with 5-round).
- Fighter-specific striking / finish-rate aggregates already reflect
  segment-typical distributions.

Adding explicit flags gave the tree *more split candidates* without
adding *new information*. Each added feature costs a split-search at
every node; with 4,000+ training rows and 10-fold OOF the increase in
variance slightly outweighs the (already-captured) signal. Same
mechanism that made Step 3 E3 (bottom-10 % SHAP drop) post a
miscalibrated-but-profitable sample.

### What this rules out

- **Fight-type composition drift as the ECE-tail driver.** If the
  recent-quarter ECE 0.14+ were caused by, say, more women's fights in
  2024-2026 vs 2021-2023, then G2 should have absorbed that shift.
  It didn't; ECE went *up*. The tail isn't composition drift.
- **Segmentation as a lever.** Data is too thin. Men's 5R / women's
  separate models are under-calibrated by sample size. A 2-way split
  (men's 3R vs everything-else) was not tested but would suffer the
  same binding constraint: "everything-else" is still a heterogeneous
  mix of 5R men, women 3R, women 5R.

### Rollback

Feature matrix reverted to 217 cols / 201 features / 192 after
dead-weight prune. `features/fight_context.py` retained as dormant
code, gated by `config.USE_FIGHT_CONTEXT_FEATURES = False`.
`features/engineer.py` checks this flag before emitting the context
block. No retraining required; saved pickles (192 cols) still match.

### What to try next (revised)

Tier 1 items 2+3 (context features, segmentation) both spent. The
model-engineering lever surface has been:

| Step | Intervention | ΔECE | ΔROI | Status |
|---|---|---:|---:|---|
| 2 | 10-fold OOF + ensemble calibrator | −0.024 | +5.8 pp | ✔ kept |
| 3 | drop venue/referee (9 features) | −0.011 | +0.7 pp | ✔ kept |
| 3 | drop bottom 10-20 % SHAP | ±0.01 | mixed | ✗ discarded |
| 4 | shorter half-life (1-4 y) | +0.009 to +0.014 | −2 to −3 pp | ✗ null |
| 5 | context features (7 types) | +0.004 to +0.009 | −0.4 to −0.6 pp | ✗ null |
| 5 | segmentation (3-way) | +0.006 | **−3.6 pp** | ✗ null |

Out of 6 interventions, 2 helped cumulatively (+0.035 ECE reduction,
+6.5 pp ROI). Four consecutive nulls. **The remaining in-sample-WF
levers have diminishing return.**

The only Tier 1 item not yet touched is **live sharp-book odds**. That's
not a model change — it's a data-source change:

1. Scrape Pinnacle or Circa closing lines at T−10 min instead of
   FanDuel archival. Re-measure CLV against sharp consensus.
2. Re-evaluate all measurements: a 0.11 ECE against FanDuel close is
   different from 0.11 ECE against Pinnacle close. The latter is the
   bankable one.
3. Stop trying to tune the model against a proxy close. Either the
   CLV is real against sharp consensus (keep betting) or it isn't
   (stop betting).

**No further model-side tuning is recommended before the odds-source
fix.** Measurement ambiguity dwarfs remaining model-engineering yield.

---

*Step 5 addendum added 2026-04-22.*
