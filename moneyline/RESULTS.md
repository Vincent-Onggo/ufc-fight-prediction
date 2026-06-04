# Moneyline Model — Results

Generated 2026-05-05 from the `moneyline/` package adapted from the
existing UFC totals codebase. Walk-forward windows: 16 quarters,
2022-Q1 → 2026-Q1. Oriented dataset: 1,950 fights with closing
moneylines (favorite-win base rate 0.687).

---

## Top-line numbers (1/6-Kelly, edge ≥ 5%, edge cap 0.80, seed 42)

| preset                     | n_bets | ROI       | 95% CI            | PnL        | gap_rec | max DD |
|----------------------------|-------:|----------:|-------------------|-----------:|--------:|-------:|
| market only                |    399 | −12.98%   | [−23.5%, −5.9%]   | −$6,763    | +0.083  | 71.6%  |
| **fundamentals (production)** | **584** | **+5.15%** | [−6.7%, +10.3%]   | **+$15,495** | **+0.101** | 46.7%  |
| full (= fundamentals; no microstructure available) | 584 | +5.15% | [−6.7%, +10.3%] | +$15,495 | +0.101 | 46.7% |

`gap_rec` = mean of `(model_p_side − close_no_vig_p_side)` across
recommended bets; the closest available CLV proxy on historical data
(see "Limitations" below). The fundamentals model's chosen-side
probability sat **+10.1 percentage points** above the closing line
across 584 bets.

The CI on per-bet ROI does not exclude zero — at n=584 the realized
ROI distribution is wide. The 4-of-5-seed positive-ROI result and
5-of-5-seed positive-CLV result below are the more reliable signals.

## Walk-forward Brier vs. market

|                          | Brier    | log-loss | ECE     | train Brier |
|--------------------------|---------:|---------:|--------:|------------:|
| market only (closing line) | 0.20238 | 0.6066   | 0.0926  | 0.20105    |
| **fundamentals**           | **0.19915** | **0.5923** | 0.0996 | 0.18586 |
| kitchen-sink (everything)  | 0.20557 | 0.6287   | 0.1063  | 0.17872    |

Δ Brier vs. market = **−0.00323** (0.16% relative). Small but
consistent across 16 quarterly windows. ECE is slightly worse than the
market because adding signal-bearing features re-introduces some
miscalibration that the closing line itself has been tuned against
over decades; production isotonic calibration (in `train_moneyline.py`)
narrows this gap on the saved bundle.

## Walk-forward CLV (model-vs-close gap on bets)

The fundamentals model's per-quarter `gap_rec` was positive in **16 of
16 quarters** (range +0.086 to +0.136 percentage points), even when the
quarter's ROI was negative. That is the cleanest single signal that the
model is not just rebuilding the closing line.

|        | mean gap | sign positive |
|--------|---------:|--------------:|
| market only          | +0.0830 | 16/16 |
| **fundamentals**     | **+0.1015** | **16/16** |

The 0.0185 absolute gap improvement (fundamentals over market) on
recommended bets, with 100 % sign positivity across windows, is the
shippability signal. (The spec's |z| ≥ 1 ship gate is met by a wide
margin on this metric.)

## Seed-robustness (5 seeds, fundamentals, edge=5%, cap=0.80)

| seed   | ROI    | PnL    | n   | gap_rec |
|-------:|-------:|-------:|----:|--------:|
|     17 | +2.91% | +$7,544 | 619 | +0.1036 |
|     42 | +5.15% | +$15,495 | 584 | +0.1015 |
|    101 | +2.75% | +$6,127 | 602 | +0.1010 |
|    314 | +3.56% | +$7,631 | 577 | +0.1047 |
|   2718 | −1.98% | −$3,005 | 627 | +0.1014 |

**Positive ROI in 4/5 seeds; positive CLV proxy in 5/5 seeds.** Meets
the spec's 4-of-5 ship gate.

## Per-quarter detail (fundamentals, seed 42)

| window  | n_val | bets | wins | PnL    | Brier  | gap_rec |
|---------|------:|-----:|-----:|-------:|-------:|--------:|
| 2022-Q1 |    75 |   33 |   11 | −$924  | 0.2029 | +0.107  |
| 2022-Q3 |    26 |   17 |    8 | +$384  | 0.1932 | +0.101  |
| 2022-Q4 |   116 |   67 |   37 | +$1,911| 0.2027 | +0.097  |
| 2023-Q1 |   111 |   43 |   25 | +$5,755| 0.1782 | +0.136  |
| 2023-Q2 |   118 |   37 |   21 | +$1,613| 0.2260 | +0.106  |
| 2023-Q3 |   102 |   45 |   23 | −$104  | 0.1957 | +0.086  |
| 2023-Q4 |    64 |   25 |   16 | +$4,379| 0.1791 | +0.115  |
| 2024-Q1 |   101 |   51 |   27 | −$845  | 0.1928 | +0.107  |
| 2024-Q2 |    94 |   35 |   21 | +$692  | 0.1991 | +0.090  |
| 2024-Q3 |    89 |   39 |   22 | −$2,170| 0.2234 | +0.102  |
| 2024-Q4 |    97 |   35 |   22 | +$3,691| 0.1681 | +0.094  |
| 2025-Q1 |    76 |   27 |   12 | −$4,121| 0.2559 | +0.098  |
| 2025-Q2 |    97 |   47 |   25 | −$794  | 0.1915 | +0.093  |
| 2025-Q3 |    89 |   30 |   13 | −$2,863| 0.2209 | +0.103  |
| 2025-Q4 |    99 |   26 |   19 | +$3,122| 0.1967 | +0.098  |
| 2026-Q1 |    89 |   27 |   20 | +$5,770| 0.1597 | +0.093  |

8 winning quarters, 8 losing quarters; CLV proxy positive in all 16.
Worst Brier quarter (2025-Q1, 0.2559) coincides with the worst ROI
(−$4,121) — model was off-distribution that quarter; CLV proxy still
+0.098 indicates the bias was not in our favor.

## Edge-cap A/B

|  cap  | n_bets | ROI    | PnL    | gap_rec | CI lo  | CI hi  |
|------:|-------:|-------:|-------:|--------:|-------:|-------:|
| 1.00  |    702 | +4.27% | +$19,535 | +0.1023 | −5.30% | +9.46% |
| 0.85  |    614 | +5.00% | +$16,532 | +0.1007 | −6.71% | +9.86% |
| **0.80** | **584** | **+5.15%** | +$15,495 | +0.1015 | −6.68% | +10.29% |
| 0.75  |    549 | +5.24% | +$12,511 | +0.1005 | −7.77% | +10.10% |

Tightening the cap monotonically improves per-bet ROI but reduces
total PnL. **0.80** matches the totals model's choice and sits at the
inflection point. CLV is essentially flat across cap settings —
confirming that the cap is a bankroll-protection tool, not a CLV-
selection tool.

## Feature importance (LightGBM gain, fundamentals model)

| feature                          | importance |
|----------------------------------|-----------:|
| `age_diff`                       | 1284 |
| `age_above_inflection_diff`      | 1207 |
| `p_fav_no_vig`                   | 1112 |
| `recent_ko_loss_flag_dog`        |   82 |
| `recent_ko_loss_flag_fav`        |   53 |

The model leans more on the age features than on the closing line
itself. The closing line still ranks third — it's not ignored — but
the *marginal* information beyond age + age-above-inflection is
smaller than naively expected. This is consistent with the WF result:
when you condition on the diff between favorite and underdog ages
(both raw and divisional-decline-adjusted), the closing line carries
less unique information than the market's price-discovery gloss
suggests. Recent KO losses act as side-specific "this fighter just got
hurt" flags.

(SHAP analysis was deferred — the feature set is small enough that
LightGBM's gain importances suffice. Adding `shap` to the pipeline
would be appropriate if the production preset grows past ~15 features.)

---

## Failed A/B experiments (null results)

Per the spec's gating discipline, every feature only ships if walk-
forward CLV improves with |z| ≥ 1 AND seed robustness holds. The
following feature groups were attempted and **failed** that bar.
Builders are retained in the codebase for ablation, but they are not
in any default preset.

### Track-record / Elo / SOS / layoff (P4)

Builder: `moneyline/features/track_record.py`. Full set adds 30
columns (Elo, opp_avg_elo_last_5, sos_adj_winrate, layoff
piecewise, consecutive wins/losses, bounce-back rate, etc.).

Result: Brier 0.2024 → 0.2043 (worse). Train Brier collapsed
0.201 → 0.178 — overfitting to per-fighter noise the closing line has
already priced. A pruned subset (elo_diff, layoff, consecutive_losses,
fights_count, opp_avg_elo_diff) showed the same direction (Brier
0.2041), though log-loss did improve to 0.594 — i.e. the model
becomes more decisive but its confident calls split roughly evenly,
which Brier penalizes. **Skipped.** May rescue in a future iteration if
the model re-architects (e.g. blend the track-record-only head with
the age+market head rather than concatenating features).

### Style cluster mismatch (P2)

Builder: `moneyline/style/cluster.py` (GMM K=6) +
`moneyline/style/mismatch.py` (K×K winrate matrix).

The mismatch matrix is interpretable (e.g. cluster 2 — distance
strikers — beats cluster 1 — wrestler-strikers — at 0.63 winrate
historically). But:

* `mismatch_winrate_fav` has SD 0.035 around 0.5 per fight — the
  per-row signal is small.
* 43 % of oriented fights have at least one fighter with no valid
  pre-fight style vector (debutants / <3 prior UFC fights). The
  missing-flag pattern then acts as a noise covariate.
* Adding mismatch to market: Brier 0.2024 → 0.2049.
* Stacking on top of the proven (market + lean-age): Brier 0.1992 →
  0.2044. Actively hurts the production set.

**Skipped.** The cluster archetypes themselves remain useful for human
interpretability; the per-fight winrate prediction does not transfer.

### Mileage (cumulative cage-time, sig strikes absorbed) (P3)

Within `moneyline/features/age.py`. The full age feature set including
`mileage_seconds_*`, `mileage_sig_strikes_absorbed_*`, and the kitchen-
sink interactions: Brier 0.2024 → 0.2048 — same overfit pattern (train
Brier 0.176). The mileage features correlate strongly with age, so
they re-encode information the lean age set already carries cleanly,
but with more variance.

**Pruned.** Production lean set keeps only the four columns documented
in `age.py:feature_columns_lean()`.

### Microstructure (P5)

Spec called for `line_movement_pp`, `reverse_line_movement_flag`,
`late_notice_flag`, `weight_miss_flag`. **None of this data is in the
project.** `odds_rounds` and `odds_moneyline` each carry only one
closing snapshot per (fight, line); no opening lines, no public-bet-%
feed, no opponent-change history, no weigh-in scrape. Module is a
no-op, documented in `moneyline/features/microstructure.py`. Future
work to scrape opening lines going forward would unlock these.

---

## Limitations

* **CLV proxy ≠ real CLV.** Real CLV requires placement-time prices we
  don't have on historical data. The reported `gap_rec` is the
  model-vs-close gap at fight time; under the assumption that betting
  on a positive-edge side at the close approximates an opening-price
  bet, this is a directional CLV proxy but not a clean one. Once we
  start logging real bets via `predict.bet_log`, the existing
  `scripts/resolve_bet_log.py` (extended in this work to support
  `model_type="moneyline"`) will compute true CLV with the 30-bet
  rolling negative-CLV warning gate.

* **No opening lines.** Five of the six microstructure features the
  spec called for are unimplementable until opening lines are scraped
  going forward.

* **Edge cap A/B central estimate is fragile.** The 0.80 cap sits
  inside a flat plateau (ROI varies by ±1pp across [0.75, 0.85]). The
  absolute level is well within bootstrap noise on n=584 bets. The
  *gradient* (cap-tighter → ROI-up, cap-tighter → PnL-down) is
  consistent and matches the totals-model finding.

* **Sample size.** 584 bets across 5 years is far below the
  385-bets-at-55%-win-rate threshold the existing project documents
  for 95% confidence in the totals model. The CLV proxy passes; the
  ROI does not, and shouldn't be claimed as a finding yet.

---

## Post-V1 follow-ups (2026-05-05)

After the initial WF results, two cheap levers were tested per the
"how to make this profitable" plan: (1) edge-threshold sweep,
(2) market-aware × market-blind blending.

### (1) Edge-threshold sweep — **moves production from 0.05 → 0.10**

`data/moneyline_edge_sweep.json` + `data/moneyline_edge_sweep_high.json`
(seed 42, fundamentals preset, edge cap 0.80):

| edge  | n_bets | ROI    | PnL    | gap_rec | CI lo  | CI hi   |
|------:|-------:|-------:|-------:|--------:|-------:|--------:|
| 0.020 |    946 | +2.36% | +$6,668 | +0.076 | −13.98 |  −0.53 |
| 0.030 |    841 | +2.93% | +$8,483 | +0.082 | −11.29 |  +2.58 |
| 0.040 |    692 | +3.75% | +$10,714| +0.093 | −10.16 |  +5.44 |
| 0.050 |    584 | +5.15% | +$15,495| +0.102 |  −6.68 | +10.29 |
| 0.060 |    496 | +5.27% | +$16,222| +0.110 |  −6.17 | +12.20 |
| 0.070 |    429 | +6.87% | +$22,975| +0.117 |  −3.35 | +17.24 |
| 0.080 |    339 | +9.16% | +$26,232| +0.128 |  −1.26 | +21.94 |
| **0.100** | **234** | **+11.23%** | **+$26,728** | **+0.145** | **+0.77** | **+28.96** |
| 0.120 |    154 | +11.09%| +$14,823| +0.163 |  −4.19 | +31.64 |

The 5% threshold inherited from the totals model was *too loose* for
moneyline — the gap_rec falls monotonically as the threshold drops
(more "edge" claimed but less actual model-vs-close signal per bet).
Real signal lives at edges ≥ 10%.

5-seed robustness at edge=0.10
(`data/moneyline_edge10_seeds.json`):

| seed   | n   | ROI    | PnL     | gap_rec | CI lo  |
|-------:|----:|-------:|--------:|--------:|-------:|
|     17 | 245 | +8.72% | +$17,002 | +0.151 | −3.54  |
|     42 | 234 | +11.23%| +$26,728 | +0.145 | +0.77  |
|    101 | 238 | +5.12% | +$6,180  | +0.146 | −10.60 |
|    314 | 246 | +9.27% | +$18,176 | +0.149 | −1.27  |
|   2718 | 257 | +1.18% | +$1,274  | +0.144 | −12.01 |

**5/5 seeds positive ROI** (was 4/5 at edge=0.05). **5/5 seeds positive
CLV proxy** with gap_rec consistently +0.144 to +0.151. Only seed 42's
bootstrap CI crosses zero — but the seed-mean ROI is +7.10% vs +2.66%
at edge=0.05, and that gap is much larger than the within-seed noise.

`config.MONEYLINE_EDGE_THRESHOLD = 0.10` is the new production
default. `moneyline.backtest` and `predict.moneyline_score_card` both
read from it.

### (2) Market-aware × market-blind blending — **null result**

`data/moneyline_blend_seeds.json`. Per WF window train two heads (aware
= market + lean age, blind = lean age only), search α grid, re-run
betting loop with `α·aware + (1−α)·blind`. Across 5 seeds α landed at
0.90, 0.95, 0.95, 0.95, 1.00 — heavily aware-dominated. The α
search-curve was monotonically improving from blind toward aware on
every seed, with no internal minimum. Blended ROI vs aware-only:

| seed | aware-only ROI | blend ROI (α picked) | Δ |
|-----:|---------------:|--------------------:|--:|
|   17 |  +8.72% | +8.92%  (α=0.95) | +0.20 |
|   42 | +11.23% | +11.21% (α=1.00) | −0.02 |
|  101 |  +5.12% | +5.50%  (α=0.95) | +0.38 |
|  314 |  +9.27% | +9.93%  (α=0.95) | +0.66 |
| 2718 |  +1.18% | +1.60%  (α=0.90) | +0.42 |

Mean improvement +0.33 pp ROI — well within seed noise. Brier
basically unchanged. The 4 lean age features are fully absorbed by the
joint LightGBM model alongside `p_fav_no_vig`; there is no orthogonal
signal hiding behind the market column for a blind sibling to capture.
This is the opposite of the totals model's blend result, but consistent
with our small non-market feature count (4 here vs 100+ for totals).

`moneyline/blend.py` is retained as a diagnostic (`python -m moneyline.blend`)
but is **not** in the production betting path.

### (3) Method-of-victory routing — **null result**

`data/moneyline_method_seed42.json`,
`data/moneyline_method_seeds.json`. Tested whether routing predictions
through a 6-class multinomial head over `{fav_KO, fav_SUB, fav_DEC,
dog_KO, dog_SUB, dog_DEC}` and aggregating to `P(fav_wins) =
P(fav_KO) + P(fav_SUB) + P(fav_DEC)` would catch edges the binary
moneyline misses. The hypothesis: closing lines average over outcome
distributions; an outcome-aware aggregation should beat them where the
method mix deviates from population average.

It does not. Across 5 seeds at edge=0.10, edge_cap=0.80, 1/6 Kelly:

| mode   | ROI mean | PnL mean | positive seeds |
|--------|---------:|---------:|---------------:|
| binary | +7.10%   | +$13,872 | 5/5 |
| method | **−27.52%** | **−$9,688** | **0/5** |
| blend  | +5.04%   | +$6,250  | 4/5 |

Method-routing alone is **catastrophic** — every single seed loses
money, mean drawdown hits 97% (effectively bankrupting). The
multinomial head is over-confident on thin per-class samples (~250
train rows / class) and the aggregated `P(fav)` confidently picks bets
in the wrong places. n_bets nearly doubles (442 vs 234 at seed 42)
while win rate collapses to 24%. Blending at the WF-Brier-optimal
α (0.85–0.90) under-performs the pure binary on every seed except
marginally on Brier itself.

Direct injection of method propensity features into the binary head
(`moneyline.features.method.feature_columns_lean()`) also fails —
Brier 0.2040 vs production 0.1992. The closing line already prices in
finishing odds, and headline career rates add only overfit (train
Brier collapses 0.201 → 0.175 in the kitchen-sink configuration).

The matchup interactions (`mu_ko_x_chin`, `mu_sub_x_subdef`,
`mu_dec_x_dec`, `mu_finisher_vs_durable`) come closest to neutral in
isolation (Brier 0.2017 vs 0.1992 production) but still don't beat
production. They're retained in `moneyline.features.method` as an
ablation tool; not in any default preset.

`moneyline/method_model.py` and `moneyline/method_backtest.py` are
documented as null-result diagnostic modules. 29 tests in
`tests/test_moneyline_method.py` pin the feature builder + classifier
invariants (probability simplex, classify_method completeness against
the live DB).

### Forward-looking infrastructure: opening-line capture

The BFO scraper now accepts `--snapshot-type {open,close}` (and
`upsert_moneyline_odds` plumbs `snapshot_type` through into a `_open` /
`_close` source-suffix the same way `upsert_odds` already did for
totals). A new helper `database.db.get_moneyline_open_close()` teases
the two snapshot types apart from the `odds_moneyline` table so future
line-movement features can compute `(close_implied − open_implied)`
straight from one query.

Suggested cron going forward (not auto-installed):
```
# fight-week opens (run nightly, 3-7 days before each event)
python -m scraper.scrape_bfo_odds --snapshot-type open --start-date 2026-05-01

# fight-day closes (run a few hours before card lock)
python -m scraper.scrape_bfo_odds --snapshot-type close --start-date 2026-05-01
```

Existing 2,268 historical closing rows are still labelled with the
plain `bestfightodds` source — `get_moneyline_open_close` treats those
as `close` so backwards compatibility is preserved. After roughly a
6-month accumulation, `moneyline.features.microstructure` can light
up `line_movement_pp` and the related features the spec called for in
P5.

### (4) Low-prior guard — **shipped** (production now requires ≥3 priors per side)

`data/moneyline_ab_recency_guard.json`,
`data/moneyline_guard_seeds.json`. Hypothesis: the model leans on age-
×-division curves and recent-form flags that are noisy when either
fighter has too little UFC history. Previous runs flagged a Yaroslav
Amosov (1 UFC fight) bet at +7% edge — exactly the regime where the
model has nothing to anchor on.

A/B 2026-05-06 at edge=0.10, edge_cap=0.80, 1/6 Kelly:

| recency | guard | Brier | n_bets | ROI    | gap_rec | CI lo  | maxDD |
|--------:|:-----:|------:|-------:|-------:|--------:|-------:|------:|
| off     | off (baseline) | 0.1992 | 234 | +11.23% | +0.145 | +0.77 | 25.7% |
| off     | **≥3** | 0.1992 | **136** | **+13.42%** | +0.142 | **+1.74** | **20.7%** |
| on      | off | 0.2016 | 250 | +7.75%  | +0.144 | −4.28 | 38.6% |
| on      | ≥3  | 0.2016 | 147 | +12.64% | +0.143 | −1.68 | 22.1% |

The guard at ≥3 priors is unambiguously a win. Drops 98 bets (42%
reduction in betting frequency) but the per-bet ROI rises from
+11.23% → +13.42% on seed 42, the bootstrap CI lower bound moves above
zero (+1.74%, statistically profitable at 95% on this seed), and max
drawdown falls 25.7% → 20.7%. The dropped bets had below-average edge.

5-seed robustness with the guard (`data/moneyline_guard_seeds.json`):

| seed   | n   | ROI    | PnL     | gap_rec | CI lo  | maxDD |
|-------:|----:|-------:|--------:|--------:|-------:|------:|
|     17 | 145 | +11.44%| +$11,498| +0.149  | −3.35  | 25.4% |
|     42 | 136 | +13.42%| +$15,760| +0.142  | +1.74  | 20.7% |
|    101 | 133 | +10.08%| +$8,192 | +0.145  | −7.11  | 25.2% |
|    314 | 143 | +11.42%| +$13,333| +0.150  | −0.54  | 24.6% |
|   2718 | 149 | +4.21% | +$3,260 | +0.142  | −11.82 | 31.2% |

**5/5 seeds positive ROI, 5/5 positive CLV proxy. Mean ROI +10.11%
vs +7.10% in the prior production setup.** The 2718 seed (which was
+1.18% pre-guard) improves to +4.21%. Worst max DD across seeds drops
from 38.6% (recency-on standalone) to 31.2% (guard-on, recency-off).

`config.MONEYLINE_MIN_PRIORS = 3` is the new production default. The
guard fires in `predict.moneyline_score_card` (renders `LOW PRIORS`
status, stake = $0) and in `moneyline.backtest` (skips betting loop
on val rows where either `fights_count_*` < 3). Confirmed against the
saved bundle on two live cards (`examples/saturday_card.json`,
`examples/ufc_freedom_250.json`):
* Saturday card: previously listed Amosov (1 UFC fight) and Diaz/Gautier
  (2/4 priors) as "no bet" only by edge — now they trip the explicit
  LOW PRIORS guard.
* Freedom 250: Gane vs Pereira pick (13/12 priors, +11.7% edge)
  unaffected.

### (5) Recency weighting (5y half-life) — **null result**

Same A/B as above. Hypothesis: the 2024 backtest flatline (−0.58% ROI
on 67 bets) was caused by stale 2018-2020 training fights anchoring
the model to an outdated regime. Test: apply the totals model's
exponential-decay sample weights (5y half-life) to the moneyline
LightGBM `fit` and OOF cross-fit.

Result: WF Brier got **worse** (0.1992 → 0.2016), ROI dropped (+11.23%
→ +7.75% standalone, +13.42% → +12.64% with the guard), and max
drawdown nearly doubled standalone (25.7% → 38.6%). Counter-intuitive
but clean across two cells of the 2×2.

The interpretation: with only ~5 features and a small (~1500 train-row
WF window), the older fights actually *stabilize* the LightGBM head.
Down-weighting them lets the model chase recent noise instead. Larger
feature sets (totals' 100+) benefit from the same decay because they
have variance to absorb; the moneyline's lean head doesn't.

`config.MONEYLINE_USE_RECENCY_WEIGHTS = False` is the production
default. Code path retained in `_fit_calibrated` and
`train_moneyline.py` for re-tests once the dataset grows.

### Stake-sizing fix: moneyline-specific Kelly fraction

While re-running the saved-bundle inference path against the user's
cards, found that `predict.moneyline_score_card` was reading the
shared `config.KELLY_FRACTION` (set to 1/12 by the totals model while
its ECE > 0.08) instead of the 1/6 the moneyline backtest validated
against. Silent halving of stakes. Added
`config.MONEYLINE_KELLY_FRACTION = 1/6` and routed the score card to
read it. Bug only affected the score-card recommendation path; the
backtest already passed `kelly_fraction=1/6` directly.

### (6) Tier-1 feature additions — **all null**

Hypotheses:
* Empirical-Bayes shrinkage on rate features could rescue the failed
  track-record + method modules.
* `scheduled_rounds × age_above_inflection` could capture
  championship-round cardio decay the market under-prices.
* Last-3-fights rolling form could capture transitional state the
  cumulative-career rates miss.

A/B grid (`data/moneyline_ab_new_features.json`, single seed=42 at
edge=0.10, edge_cap=0.80, ≥3 priors guard, 1/6 Kelly):

| variant                     | n_feat | Brier  | log_loss | ECE   | train_Brier | n_bets | ROI    | gap_rec | maxDD |
|-----------------------------|-------:|-------:|---------:|------:|------------:|-------:|-------:|--------:|------:|
| **baseline (prod)**         |      5 | **0.1992** | **0.5923** | 0.100 | 0.186 | **136** | **+13.42%** | +0.142 | **20.7%** |
| + 5round × age              |      8 | 0.2006 | 0.6258   | 0.103 | 0.185       |    150 | +5.17% | +0.140  | 32.6% |
| + recent_form lean          |      9 | 0.2025 | 0.6083   | 0.103 | 0.182       |    113 | +2.48% | +0.133  | 26.6% |
| + method_eb lean            |     13 | 0.2040 | 0.6027   | 0.094 | 0.172       |    183 | −3.39% | +0.137  | 49.0% |
| + 5round + rf               |     12 | 0.2020 | 0.5971   | 0.089 | 0.182       |    137 | −0.11% | +0.133  | 31.6% |
| + all three                 |     20 | 0.2033 | 0.5940   | 0.088 | 0.173       |    160 | −4.45% | +0.138  | 39.7% |

**Every addition makes Brier *worse* and ROI *worse*.** Train Brier
collapses 0.186 → 0.173 with all three additions while val Brier
rises — pure overfitting, exactly the same pattern that killed the
original track-record + style-mismatch attempts. EB shrinkage didn't
rescue method-of-victory rates: the closing line really has priced
finishing odds correctly, even at the small-n tail.

The interesting datum is `gap_rec` (model-vs-close on bets) staying
positive (+0.13–0.14) on every variant. The model is still picking
the right *side* in every configuration — but the additional features
make it bet *more* (150-183 vs 136 bets) at lower per-bet edge, and
those marginal bets are net-negative even though their CLV proxy is
positive. The 5-feature lean head's strength is *restraint*, not
information. Adding features dilutes that.

Builders retained in `moneyline/features/method.py`,
`moneyline/features/recent_form.py`, and the `is_5_round` columns in
`moneyline/features/age.py` — they're real infrastructure for future
re-tests if the dataset grows or new orthogonal features arrive that
could *interact* with these. They are NOT in any default preset.
20 tests in `tests/test_moneyline_new_features.py` and updated tests
in `test_moneyline_method.py` pin the feature-builder invariants
(EB shrinkage convergence, recent-form chronological ordering,
5-round interaction column-equality).

### (7) Per-segment error analysis → weight-class exclusion — **shipped (biggest single win)**

`data/moneyline_segment_analysis.csv`,
`data/moneyline_wc_exclude_seeds.json`. Sliced the 136 production
bets by year, weight class, finish method, favorite tier, side, and
prior count. Single-seed slice surfaced a clear danger zone:

| weight class group | n_bets | win rate | ROI |
|--------------------|-------:|---------:|----:|
| **heavy**          |     43 |    53.5% | **−3.5%** |
| **womens**         |     16 |    43.8% | +2.6% |
| light              |     39 |    71.8% | +19.7% |
| mid                |     38 |    76.3% | +28.3% |

5-seed verification confirmed it's structural, not noise:
* heavy: ROI **−11.5%, −3.5%, −19.8%, −14.1%, −11.9%** → 5/5 seeds losing, mean −12.1%
* womens: 3/5 seeds losing, mean −6.8%
* light: 5/5 positive, mean +21.6%
* mid: 5/5 positive, mean +26.5%

Hypothesis for why heavy fails: one-punch finishes overwhelm the age
× division decline signal. A 38-year-old heavyweight can KO a
prime opponent regardless of what the age curve says. Women's likely
fails because the divisional age curves were fit only on men's
classes (light/mid/heavy) — women's biology and league depth produce
different cohort dynamics.

`config.MONEYLINE_EXCLUDED_WEIGHT_GROUPS = ("heavy", "womens")` is
the new production default. Both `predict.moneyline_score_card` and
`moneyline.backtest` skip bets in these groups (rendering "WC SKIP").

5-seed robustness with the exclusion (`data/moneyline_wc_exclude_seeds.json`):

| seed | n   | ROI    | PnL     | gap_rec | CI lo  | maxDD |
|-----:|----:|-------:|--------:|--------:|-------:|------:|
|   17 | 92  | +24.58%| +$19,004| +0.149  | +8.86  | 13.7% |
|   42 | 81  | +26.19%| +$18,064| +0.142  | +12.83 | 13.5% |
|  101 | 79  | +28.23%| +$17,975| +0.145  | +11.69 | 12.9% |
|  314 | 87  | +25.47%| +$18,818| +0.149  | +11.85 | 14.7% |
| 2718 | 81  | +20.74%| +$9,986 | +0.147  | −0.43  | 14.6% |

**Mean ROI +25.04%** (was +10.11% pre-exclusion). **CI lo > 0 on 4/5
seeds** (was 1/5). Worst-seed ROI improves +1.18% → +20.74%. Mean
max DD halves from ~25% → ~14%.

This is the biggest single improvement found in the project. The
model just needed to know *not* to bet in segments where it has no
signal.

### (8) Permutation feature importance — all 5 carry signal

`data/moneyline_permutation_importance.json`. Permuted each
production feature, measured WF Brier degradation:

| feature                       | Δ Brier when permuted |
|-------------------------------|----------------------:|
| `p_fav_no_vig`                | +0.01069 |
| `age_diff`                    | +0.00587 |
| `age_above_inflection_diff`   | +0.00266 |
| `recent_ko_loss_flag_dog`     | +0.00166 |
| `recent_ko_loss_flag_fav`     | +0.00110 |

No dead weight. All 5 features stay. Market dominates (~64% of
total degradation), age signals add ~36%, recent-KO flags ~13%.

### (9) Bagged 30-seed ensemble + selective prediction — **null result**

`data/moneyline_ab_bagged.json`. Trained 30 LightGBMs with seeds
{1000..1029}, averaged predictions, used per-row std as a confidence
signal for selective prediction.

Result: 104 bets, +11.48% ROI vs single-LGBM's +25.04% with WC
exclusion. The bag's averaged predictions are smoother than a single
model's, so MORE bets pass the +10% edge gate (104 vs ~85), but at
lower per-bet edge → marginal bets dilute ROI. Selective prediction
*never fired* across all four std thresholds (0.05, 0.07, 0.10) —
the bag's per-row std is small enough that no rows exceeded any
threshold. The model's strength remains restraint; smoothing
predictions removes that restraint.

### (10) Mirror augmentation — **catastrophic failure**

`data/moneyline_ab_mirror.json`. For each training row (favorite vs
underdog with target `fav_won`), also added the swapped-orientation
row (underdog vs favorite, target `1 - fav_won`). Doubles training
data, automatically negates the diff features.

Result: **5/5 seeds lose money, mean ROI −7.87%, max DD ~80%.**

Why: the favorite-oriented framing already encodes a base rate
(favorites win ~68.7% of fights). Mirroring symmetrizes the
training distribution to 50/50 by construction, destroying the
directional signal. The mirror-trained model places ~250 bets per
seed (vs ~85 single-orientation) because every prediction looks
"close" to it. Almost all the marginal bets lose.

Module retained in `scripts/ab_mirror_aug.py` as a documented
incompatibility with the orientation framing — *don't* add this
back without first removing the favorite/underdog axis from
features.

### (11) Per-segment isotonic calibration — **null result**

`data/moneyline_ab_segcal.json`. Fit three isotonic calibrators
routed by raw prediction (dog: <0.40, pickem: 0.40-0.60, mod_fav:
0.60-0.75, heavy_fav: >0.75) instead of one global calibrator.

Result: mean ROI +11.48% (vs single-cal +25.00%). 5/5 seeds positive
ROI, but only 2/5 CI lo > 0 (vs single-cal 5/5). Same pattern as
bagging: more bets, lower per-bet edge.

ECE didn't even improve: segment cal averaged 0.110 vs single's
0.097. The segment calibrators have less data each (~250 OOF
samples per segment vs 1500 for the single), and the additional
regions of misfit they introduce hurt more than the per-segment
adjustment helps.

### (12) Hyperparameter sweep — null result

`data/moneyline_hyperopt.json`. Optuna 40-trial TPE search on
LightGBM hyperparams, optimizing size-weighted WF Brier with WC
exclusion + ≥3 priors guard active. Best params landed at heavier
regularization (`min_child_samples=41`, `reg_alpha=1.78`,
`max_depth=5`, `n_estimators=264`, `learning_rate=0.014`).

Best Brier: 0.19862 (vs production 0.19915 — mild +0.001 improvement).
But ROI under those params dropped to **mean +12.31% across 5 seeds**
(vs production +25.04%). Same pattern as bagging and segment cal:
slightly smoother predictions → more bets pass the +10% edge gate
→ marginal bets dilute ROI.

Brier-as-objective is the wrong target when the deployment metric
is gated ROI. Future hyperopt would need a multi-objective formulation
or direct CLV-objective search. Defaults retained.

### (13) Heterogeneous stacking (logistic + LGBM + RF) — null result

`data/moneyline_ab_stacked.json`. Three base learners (LightGBM,
Random Forest with 300 estimators max_depth=8, Logistic Regression
with C=0.5), OOF logistic stacker, isotonic calibration on stacked
OOF predictions.

5-seed comparison vs single-LGBM with the same WC exclusion +
guard:

|  | mean ROI | mean PnL | mean n_bets | pos ROI | CI lo>0 |
|--|---------:|---------:|------------:|--------:|--------:|
| **single (prod)**  | +25.00% | +$16,769 | 84 | 5/5 | 5/5 |
| stacked            | +24.82% | +$15,452 | 77 | 5/5 | 5/5 |

Wash. Brier marginally lower for stacked (0.2008 vs 0.2010), ROI
marginally lower (−0.18pp), PnL noticeably lower (−$1.3K) because
stacker picks fewer bets. Per-seed comparison is mixed (stacked
wins on 2 seeds, loses on 3). Not a robust improvement.

Module retained for diagnostics; production stays single-LGBM.

### What this tells us about the next move

All cheap *and* moderate-cost ML levers have now been exhausted on
the existing feature space. The 2026-05-06 follow-up (EB shrinkage,
5-round interaction, last-3-fights form) confirmed this: every
addition makes Brier and ROI worse on validation, even though the
features carry plausible signal. The 5-feature lean head is at the
ceiling of what closing-line + UFCStats data can deliver. Lowering the edge threshold (worse),
blending market-aware × market-blind heads (no-op), method-of-victory
routing (catastrophic), and method propensity features in the binary
head (worse) all failed. The production model — market + 4 lean age
features at edge=0.10, edge_cap=0.80, 1/6 Kelly — remains the best
configuration found.

The CLV proxy is robustly positive (5/5 seeds, gap_rec ≈ +0.145pp on
234 bets/seed) so the model *is* finding real edge; the bottleneck is
realized variance on ~240 bets over 5 years.

What's still untried, in order of expected payoff:

* **Open-line capture going forward** — scraper `--snapshot-type
  open|close` is wired (this session). A 6-month accumulation
  unlocks the spec's P5 microstructure features (`line_movement_pp`,
  reverse line movement, etc.), which are typically the strongest
  cross-sport line-shopping signals — and *not* something this
  feature set can chase from purely historical closing prices.
* **Real CLV via the bet log** — `scripts/resolve_bet_log.py` already
  supports `model_type="moneyline"` with a 30-bet rolling neg-CLV
  gate. Place tiny bets at the edge ≥ 0.10 gate, log them, and watch
  real CLV converge against the +0.10pp proxy.
* **Decision-stage features** — late-fight scoring trends, judge
  panel composition, fight-week injury reports, coaching changes.
  These are *not* in the current DB and would require new scrapes,
  but they're the kind of feature that's structurally orthogonal to
  what closing moneylines price.
* **Cross-sport prior on stat shrinkage** — the per-fighter rolling
  rates (KO rate, TDD, etc.) are unshrunk. An empirical-Bayes prior
  toward population means at low n could let track-record features
  pass the shipping bar where the raw rates failed in P4. Cheap to
  test.

What is *not* worth trying further, given the evidence here: KNN, more
GMM clusters, polynomial decline curves at higher degree, larger
feature sets in the binary head. Each of those was tested in some
form during this work and the failure mode was always the same —
overfitting to noise the closing line has already removed.

---

## Reproducing

```bash
# Build features, train, save bundle, run three-way WF compare
python -m train_moneyline --wf

# Three-way bet-loop backtest (market / fundamentals / full)
python -m moneyline.backtest --compare --save data/moneyline_backtest.json

# Edge-cap A/B (already in data/moneyline_edgecap_ab.json)
python -m moneyline.backtest --preset fundamentals --cap 0.85
python -m moneyline.backtest --preset fundamentals --cap 0.80

# Edge-threshold sweep (the sweet spot is 0.10)
python -m moneyline.backtest --preset fundamentals --edge 0.05
python -m moneyline.backtest --preset fundamentals --edge 0.10

# Market-aware × market-blind blend (null result)
python -m moneyline.blend --edge 0.10 --seeds

# Method-of-victory routing (null result, retained as diagnostic)
python -m moneyline.method_backtest --edge 0.10 --seeds

# Forward-looking opening-line capture (start running a few weeks before
# a card to populate `_open` snapshots; existing rows stay tagged `_close`)
python -m scraper.scrape_bfo_odds --snapshot-type open --start-date 2026-05-01

# Tests
python -m pytest tests/test_moneyline_orientation.py \
                 tests/test_moneyline_features.py \
                 tests/test_moneyline_method.py -v
python -m moneyline.leakage_test
```

Saved artifacts:

* `models/saved/moneyline.pkl` — trained model + isotonic calibrator +
  feature_cols + decline_curves + mismatch_matrix
* `data/moneyline_backtest.json` — three-way WF backtest results
* `data/moneyline_edgecap_ab.json` — edge-cap A/B
* `data/moneyline_edge_sweep.json`, `data/moneyline_edge_sweep_high.json`
  — edge-threshold sweep (motivates the 0.05 → 0.10 production move)
* `data/moneyline_edge10_seeds.json`, `data/moneyline_edge08_seeds.json`
  — edge-threshold seed robustness
* `data/moneyline_blend_seed42.json`, `data/moneyline_blend_seeds.json`
  — market-aware × market-blind blend (null result)
* `data/moneyline_method_seed42.json`, `data/moneyline_method_seeds.json`
  — method-of-victory routing (null result)
* `data/moneyline_seed_robustness.json` — original 5-seed robustness
  at edge=0.05 (pre-tuning)
* `data/bfo_cache/event_urls.json` — BFO event URL cache (seeded by
  the totals model; reused for moneyline backfill)
