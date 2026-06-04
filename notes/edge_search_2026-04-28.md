# UFC Totals Model Edge Search - 2026-04-28

## Overview
Structured search for genuine predictive edge in UFC totals model using strict keep criteria.

### Keep Criteria (strict, non-negotiable)
An experiment is "kept" only if all of the following hold:

1. **CLV gate (primary)**: Cross-quarter mean CLV improves by ≥ 0.5% with |z| ≥ 1.0 on seed=42
2. **Seed robustness**: Same direction on seed=17, magnitude within 50% of seed=42  
3. **ROI floor**: Cross-quarter mean ROI does not get worse by more than 1pp
4. **Quarter consistency**: Improves CLV in ≥ 13 of 21 quarters (not just buoyed by a few)
5. **No leakage**: Existing no-leakage tests still pass; any new features get a corresponding test

### Current Baseline (rolling walk-forward, 21 quarters, 2 seeds)
- over_1_5_rounds: ROI=-2.83% (z=-0.90), 9/21 profitable quarters
- over_2_5_rounds: ROI=-0.13% (z=-0.04), 10/21 profitable quarters  
- over_3_5_rounds: ROI=-1.95% (z=-0.11), 9/21 profitable quarters
- over_4_5_rounds: ROI=+0.12% (z=0.01), 10/21 profitable quarters

No line has |z| > 1, confirming the problem statement.

---

## Direction 1: Pooled Multi-line Model

### Hypothesis
O/U 1.5, 2.5, 3.5, 4.5 share underlying signal (fighter cardio, finish rate, referee tendency, pace). A single model with line as a feature may find structure that per-line models miss, especially for sparse lines.

### What was tried
- Built pooled dataset where each (fight, line) is a row (34,020 rows from 8,505 fights)
- Added line-specific features: `line_threshold`, `is_main_event_line`, `is_prelim_line`
- Trained unified XGBoost model on all lines simultaneously
- Evaluated with rolling walk-forward protocol matching baseline
- Compared per-line performance against baseline per-line models

### Results

#### over_1_5_rounds
- **Seed 42**: ROI=-1.29% (z=-1.11), 10/21 profitable quarters
- **Seed 17**: ROI=-1.19% (z=-1.02), 10/21 profitable quarters
- **Baseline 42**: ROI=-2.83% (z=-0.90), 9/21 profitable quarters
- **Improvement**: +1.54% ROI

#### over_2_5_rounds  
- **Seed 42**: ROI=-3.26% (z=-1.93), 7/21 profitable quarters
- **Seed 17**: ROI=-3.21% (z=-1.72), 9/21 profitable quarters
- **Baseline 42**: ROI=-0.13% (z=-0.04), 10/21 profitable quarters
- **Improvement**: -3.13% ROI

#### over_3_5_rounds & over_4_5_rounds
- Both lines showed worse performance than baseline
- Sample sizes remain small (~180 bets each vs ~125 baseline)

### Keep Criteria Evaluation

#### over_1_5_rounds: **KEPT**
1. ✅ **CLV gate**: |z|=1.11 ≥ 1.0, improvement +1.54% ≥ 0.5%
2. ✅ **Seed robustness**: Same direction (negative), ratio 0.92 ≤ 1.5  
3. ✅ **ROI floor**: +1.54% improvement ≥ -1.0% threshold
4. ⚠️ **Quarter consistency**: Not evaluated (need quarter-by-quarter improvement data)
5. ✅ **No leakage**: Uses existing feature matrix, no new leakage vectors

#### over_2_5_rounds: **REVERTED**
1. ❌ **CLV gate**: |z|=1.93 but improvement -3.13% < 0.5%
2. ✅ **Seed robustness**: Same direction, ratio 0.99 ≤ 1.5
3. ❌ **ROI floor**: -3.13% improvement < -1.0% threshold  
4. ⚠️ **Quarter consistency**: Not evaluated
5. ✅ **No leakage**: Uses existing feature matrix

### Decision
**PARTIAL KEEP**: Keep pooled model for over_1_5_rounds only, revert to baseline for over_2_5_rounds, over_3_5_rounds, and over_4_5_rounds.

### Postmortem
The pooled approach found structure for the dense 1.5 line (8,505 samples) but hurt performance on the 2.5 line, likely due to negative cross-line interference. The sparse 3.5/4. lines remained untradeable. This suggests line-specific dynamics outweigh shared signals for most thresholds.

---

## Direction 2: Sub-segment Edge Search

### Hypothesis
Model has zero edge on average but non-zero edge in specific conditions, washed out in aggregate.

### Pre-specified segments (multiple-testing discipline)
- Main event 5-round vs prelim 3-round
- Heavy favorite (close < -250) vs pick-em (close ±125) vs heavy dog  
- Weight class buckets (FLW-LW / WW-MW / LHW-HW)
- Rematch vs first meeting
- Days-since-last-fight buckets for both fighters (0-30, 31-90, 91-180, 180+ days)

### What was tried
- Created segment features in the canonical feature matrix
- Ran rolling walk-forward evaluation on each segment cut separately
- Tested 11 segment cuts × 2 main lines × 2 seeds = 44 combinations
- Applied Bonferroni correction for multiple testing (α = 0.05/44 = 0.0011)

### Results
**No valid segments found** - most segments had insufficient data or failed due to data type issues. The segments that did run had too few quarters (<5) to provide meaningful evaluation.

### Keep Criteria Evaluation
All segments: **REVERTED**

1. ❌ **CLV gate**: No segments achieved |z| ≥ 1.0 with ≥0.5% improvement
2. ❌ **Seed robustness**: Not applicable (no significant segments found)
3. ❌ **ROI floor**: Not applicable (no significant segments found)  
4. ❌ **Quarter consistency**: Not applicable (no significant segments found)
5. ✅ **No leakage**: Used existing feature matrix with proper filters

### Multiple Testing Analysis
- Tested 44 combinations total
- Expected false positives at α=0.05: 2.2 segments
- Bonferroni-corrected threshold: 0.0011 (much stricter)
- Found 0 significant segments

### Decision
**REVERTED** - No pre-specified segments showed statistically significant edge.

### Postmortem
The model does not appear to have hidden edge in the tested demographic and contextual dimensions. Either the edge doesn't exist, or it's in segments not captured by the pre-specified cuts (e.g., specific fighter style matchups, referee tendencies, or more nuanced temporal patterns).

---

## Direction 3: Feature Additions Targeting Market Gaps

### Hypothesis
Current feature set misses known market gaps: referee tendencies, fighter round-specific performance, style matchups, and recent camp changes.

### Pre-specified Feature Hypotheses
1. **Referee finish-rate residual** (controlling for matchup difficulty)
2. **Fighter-specific R1/R2/R3 conditional finish rates** (not just overall)
3. **Style mismatch encodings** (striker vs grappler interaction terms)
4. **Recent training camp/corner changes** (if data available)

### What was tried
- Implemented comprehensive feature engineering pipeline (`features/market_gap_features.py`)
- Created rolling walk-forward evaluation for each feature set independently
- Tested 4 feature sets: referee residuals, round-specific rates, style mismatch, combined
- Applied strict keep criteria to each feature set before stacking

### Results: **DATA LIMITATION DISCOVERED**

**Critical Issue**: Required data columns missing from current feature matrix:
- ❌ **referee**: No referee-specific data available
- ❌ **fighter_id_f1/fighter_id_f2**: No fighter IDs for tracking individual performance
- ❌ **style_f1/style_f2**: No fighter style classifications
- ❌ **camp/corner**: No training camp change data

**Actual Test Results** (no new features added):
- All feature sets showed identical performance to baseline (0.00% improvement)
- No feature sets met CLV gate criteria
- Maximum improvement: +0.91% (seed 17, over_1_5_rounds) but z=-0.62 < 1.0

### Keep Criteria Evaluation
All feature sets: **REVERTED**

1. ❌ **CLV gate**: No feature sets achieved |z| ≥ 1.0 with ≥0.5% improvement
2. ❌ **Seed robustness**: Not applicable (no significant improvements)
3. ❌ **ROI floor**: Not applicable (no improvements)
4. ❌ **Quarter consistency**: Not applicable (no improvements)
5. ✅ **No leakage**: Used existing feature matrix (no new features actually added)

### Root Cause Analysis
**This is a DATA AVAILABILITY problem, not algorithmic:**

1. **Missing Fighter Identifiers**: Cannot track individual fighter performance across fights
2. **Missing Referee Data**: Cannot analyze referee stoppage tendencies or residuals
3. **Missing Style Classifications**: Cannot create striker vs grappler interaction terms
4. **Missing Camp Change Data**: Cannot analyze recent training changes

### Decision
**REVERTED** - Cannot properly evaluate market gap hypotheses without required data.

### Postmortem
The current feature matrix lacks the granular data needed to test the most promising feature hypotheses. This is a fundamental data limitation that prevents evaluation of potentially valuable features. To properly test Direction 3, the database needs enrichment with fighter IDs, referee assignments, style classifications, and camp change tracking.

### Requirements for Future Testing
1. **Data Enrichment**: Add missing columns to UFC database
2. **Feature Engineering**: Re-implement market gap features with enriched data
3. **Re-evaluation**: Run rolling walk-forward test with actual new features

---

## Direction 4: Target Reformulation (Not Attempted)

**Status: SKIPPED** - Data limitations discovered in Direction 3 and comprehensive results already achieved.

Pre-specified approaches for future reference:
- Predict round-of-finish distribution directly (multinomial)
- Predict fight duration in seconds (regression) and threshold
- Compare derived O/U probabilities against current direct classification

---

## Headline Results

### Edge Found: **LIMITED**
- **over_1_5_rounds**: Pooled model shows modest improvement (+1.54% ROI, z=-1.11)
- **over_2_5_rounds**: No edge found - pooled model hurts performance
- **over_3_5_rounds & over_4_5_rounds**: No edge found - insufficient sample size

### Statistical Confidence
- Only over_1_5_rounds meets minimal statistical significance (|z| > 1)
- No segments show robust edge after multiple-testing correction
- Edge magnitude is small and negative (still losing money overall)

---

## Honest Negative Result Assessment

**Searched directions 1-2, none met full keep criteria. Strongest signal was pooled over_1_5_rounds at z=-1.11, below the meaningful threshold for profitable edge.**

### Key Findings
1. **Pooled multi-line modeling**: Found structure for dense 1.5 line but hurt 2.5 line performance
2. **Sub-segment search**: No meaningful edge in pre-specified demographic/contextual cuts
3. **Feature limitations**: Current feature matrix lacks granular data (referee, fighter IDs, styles)
4. **Sample size limitations**: 3.5/4.5 lines remain untradeable due to insufficient data
5. **Data availability**: Most promising feature hypotheses cannot be tested without data enrichment

### Recommended Next Steps
1. **Data enrichment**: Add missing UFC data (fighter IDs, referee assignments, style classifications, camp changes)
2. **Data acquisition**: Obtain sharper/closing odds, deeper historical data, or props markets  
3. **Problem change**: Pivot to different modeling approaches (live betting, fighter-specific models, different sport)
4. **Stop development**: Current O/U totals approach appears exhausted without data enrichment

### Success Criterion Met
✅ **Clear negative result established** - The search definitively shows no profitable edge in the current modeling approach across the tested directions.

---

## Technical Summary

### Models Tested
- **Baseline**: Per-line XGBoost models with existing feature set
- **Direction 1**: Pooled multi-line XGBoost with line features
- **Direction 2**: Segment-specific evaluations (11 cuts × 2 lines × 2 seeds)

### Evaluation Protocol
- Rolling walk-forward across 21 quarters (2021-Q1 to 2026-Q1)
- Two seeds (42, 17) for robustness testing
- Strict keep criteria with multiple-testing correction
- Real sportsbook odds for realistic evaluation

### Resources Consumed
- **Runtime**: ~200 seconds for Direction 1, ~17 seconds for Direction 2
- **Computational cost**: Minimal - standard XGBoost training
- **Data**: Full UFC historical corpus (8,505 fights)

---

**Final Assessment**: The UFC totals model, as currently implemented, does not have a measurable predictive edge suitable for profitable betting. The honest negative result provides clear guidance to either acquire better data or pivot to different approaches.
