# `scripts/` index

Research scripts, not library code. Each one is a self-contained experiment or
operational task, runnable as `python -m scripts.<name>` from the project root.
They are kept rather than deleted so every published number can be regenerated,
including the experiments that failed their ship gate.

## Pipeline operations

Run these to move the system forward.

| Script | Purpose |
|---|---|
| [`refresh.py`](refresh.py) | Full pipeline refresh: scrape, build features, retrain, validate |
| [`walk_forward_backtest.py`](walk_forward_backtest.py) | Walk-forward backtest harness — primary evaluation for the O/U model |
| [`rolling_wf_eval.py`](rolling_wf_eval.py) | Rolling walk-forward evaluation — per-quarter ROI distribution |
| [`rolling_wf_eval_pooled.py`](rolling_wf_eval_pooled.py) | Rolling walk-forward evaluation for pooled multi-line model |
| [`_eval_all.py`](_eval_all.py) | Ad-hoc eval: test-set metrics for every saved model |
| [`resolve_bet_log.py`](resolve_bet_log.py) | Resolve the persistent bet log against actual fight outcomes |
| [`show_pending_bets.py`](show_pending_bets.py) | Print a one-line summary of open bets as a Claude Code hook system message |
| [`backfill_bfo_movement.py`](backfill_bfo_movement.py) | Backfill historical opener / T-24h / close moneyline odds from BFO |

## Feature A/Bs (ship-gate experiments)

Each one answers 'does this feature group earn its place?'. Most answered no; see `moneyline/RESULTS.md` for the null results that are documented rather than deleted.

| Script | Purpose |
|---|---|
| [`ab_bagged_ensemble.py`](ab_bagged_ensemble.py) | A/B: single-LGBM (current production) vs bagged-30 ensemble |
| [`ab_mirror_aug.py`](ab_mirror_aug.py) | A/B: training with mirror-orientation augmentation |
| [`ab_new_features.py`](ab_new_features.py) | A/B grid: production + each new feature group, then combinations |
| [`ab_recency_guard.py`](ab_recency_guard.py) | A/B grid: recency weights × low-prior guard |
| [`ab_segment_calibration.py`](ab_segment_calibration.py) | A/B: per-segment isotonic calibration vs single calibrator |
| [`ab_stacked.py`](ab_stacked.py) | A/B: heterogeneous stacking (logistic + LightGBM + RF) vs single LGBM |
| [`wf_combined_ab.py`](wf_combined_ab.py) | Phase 5: Combined cap + taper vs cap-only |
| [`wf_drift_features_ab.py`](wf_drift_features_ab.py) | Walk-forward A/B: moneyline `fundamentals` vs `fundamentals + drift` |
| [`wf_edge_cap_ab.py`](wf_edge_cap_ab.py) | Phase 3: Walk-forward A/B for the edge cap |
| [`wf_elo_ab.py`](wf_elo_ab.py) | Walk-forward A/B: O/U 2.5 ROI/EV with vs without Elo features |
| [`wf_elo_ab_with_bets.py`](wf_elo_ab_with_bets.py) | Re-run of scripts/wf_elo_ab.py with per-bet record retention |
| [`wf_elo_narrow.py`](wf_elo_narrow.py) | Narrow Elo A/B: only quality_adj_finish_rate + quality_adj_been_finished_rate |
| [`wf_kelly_taper_ab.py`](wf_kelly_taper_ab.py) | Phase 4: WF A/B for the Kelly taper (cap explicitly OFF in both arms) |
| [`wf_style_clash_ab.py`](wf_style_clash_ab.py) | Walk-forward A/B: legacy vs fixed style_clash_score |
| [`compare_elo_features.py`](compare_elo_features.py) | A/B compare: O/U 2.5 model with vs without opponent-quality (Elo) features |
| [`test_pre_elo_performance.py`](test_pre_elo_performance.py) | Test model performance before ELO features were added |
| [`test_market_gap_features.py`](test_market_gap_features.py) | Test Direction 3: Market gap features with rolling walk-forward evaluation |

## Sweeps and tuning

Parameter searches over calibration, half-life, edge thresholds, and caps.

| Script | Purpose |
|---|---|
| [`sweep_calibration_ensemble.py`](sweep_calibration_ensemble.py) | Walk-forward comparison of calibration + ensembling variants |
| [`sweep_calibration_fixes.py`](sweep_calibration_fixes.py) | Step 2 — Calibration fix sweep |
| [`sweep_confidence_gate.py`](sweep_confidence_gate.py) | Does confidence gating improve PnL on top of OOF calibration? |
| [`sweep_context_ablation.py`](sweep_context_ablation.py) | Context-feature ablation to isolate which (if any) of the 7 context |
| [`sweep_context_and_segment.py`](sweep_context_and_segment.py) | Tier 1 items 2+3: context features + segmentation sweep |
| [`sweep_feature_pruning.py`](sweep_feature_pruning.py) | Step 3 — Feature pruning sweep |
| [`sweep_half_life.py`](sweep_half_life.py) | Sweep SAMPLE_WEIGHT_HALF_LIFE_YEARS and pick the most profitable value |
| [`sweep_half_life_wf.py`](sweep_half_life_wf.py) | Step 4 — Half-life tuning sweep on walk-forward |
| [`sweep_moneyline_edge.py`](sweep_moneyline_edge.py) | Sweep moneyline edge thresholds across multiple seeds |
| [`sweep_oof_all_lines.py`](sweep_oof_all_lines.py) | Walk-forward: baseline (val-split cal) vs OOF cal, for every O/U line |
| [`hyperopt_moneyline.py`](hyperopt_moneyline.py) | Optuna hyperparameter sweep on the moneyline LightGBM |
| [`cv_half_life_check.py`](cv_half_life_check.py) | Walk-forward CV sanity check: compare hl=5 vs hl=10 on each fold |
| [`part3_sweep.py`](part3_sweep.py) | Part 3 audit — α grid sweep, ECE gate, CLV gate, and feature-source ranking |
| [`phase1_edge_cap_search.py`](phase1_edge_cap_search.py) | Phase 1: counterfactual edge-cap search on baseline bets |
| [`per_line_cap_phase1.py`](per_line_cap_phase1.py) | Per-line edge cap extension — Phase 1 of the 2026-04-27 follow-up |
| [`per_line_cap_phase1_capsearch.py`](per_line_cap_phase1_capsearch.py) | Phase 1 step 4 — counterfactual cap search on over_1_5 |
| [`per_line_cap_finalize.py`](per_line_cap_finalize.py) | Finalize Phase 1 — write the per-line cap rollup with all four lines |
| [`sub_segment_search.py`](sub_segment_search.py) | Direction 2: Sub-segment edge search |
| [`kelly_sized_betting.py`](kelly_sized_betting.py) | Kelly sizing implementation for UFC totals betting |

## Diagnostics and audits

Why is the model behaving this way?

| Script | Purpose |
|---|---|
| [`calibration_diagnostics.py`](calibration_diagnostics.py) | Phase 0 of data/calibration_plan.md — measure calibration honestly |
| [`calibration_phase2_ab.py`](calibration_phase2_ab.py) | Phase 2 of data/calibration_plan.md — fix the bet-set miscalibration |
| [`phase0_baseline_deciles.py`](phase0_baseline_deciles.py) | Phase 0: re-run the edge-decile analysis on the BASELINE arm |
| [`phase0_diagnostics.py`](phase0_diagnostics.py) | Phase 0 diagnostics for the moneyline-model improvement plan |
| [`phase1_open_vs_close.py`](phase1_open_vs_close.py) | Phase 1 sanity check: does the open->close line movement carry signal? |
| [`feature_audit.py`](feature_audit.py) | Feature correlation / VIF audit |
| [`feature_source_ranking.py`](feature_source_ranking.py) | Feature-source ranking via TreeSHAP |
| [`permutation_importance.py`](permutation_importance.py) | Permutation feature importance on the production WF backtest |
| [`segment_error_analysis.py`](segment_error_analysis.py) | Per-segment error analysis on the production WF backtest |
| [`audit_fighter_styles.py`](audit_fighter_styles.py) | Diagnostic audit of the fighter_styles table |
| [`analyze_elo_impact.py`](analyze_elo_impact.py) | Analyze ELO feature impact and test historical performance |
| [`diag_elo_bet_overlap.py`](diag_elo_bet_overlap.py) | Parts 2 & 3 of the calibration-vs-EV decoupling diagnostic |
| [`diag_style_clash.py`](diag_style_clash.py) | Phase 1 diagnostic for style_clash_score |
| [`postmortem_zalal_sterling.py`](postmortem_zalal_sterling.py) | Post-mortem: Aljamain Sterling vs Youssef Zalal, O/U 4.5 (model picked under, fight went over) |

## Robustness verification

The over_2_5 line was the only totals line that shipped, so it got the hardest scrutiny: seed determinism, year concentration, block-bootstrap CIs, and price-source sensitivity.

| Script | Purpose |
|---|---|
| [`over_2_5_determinism.py`](over_2_5_determinism.py) | Phase 2a — determinism check on the over_2_5 cap A/B |
| [`over_2_5_year_breakdown.py`](over_2_5_year_breakdown.py) | Phase 2b — year-by-year breakdown for the over_2_5 cap A/B |
| [`over_2_5_block_bootstrap.py`](over_2_5_block_bootstrap.py) | Phase 2c — block-bootstrap WF ROI CI on the over_2_5 cap treatment |
| [`over_2_5_sharp_odds_sensitivity.py`](over_2_5_sharp_odds_sensitivity.py) | Phase 3 — sharp-odds sensitivity on the over_2_5 cap-on treatment |
| [`over_2_5_verification_consolidate.py`](over_2_5_verification_consolidate.py) | Consolidate Phase 2 verification numbers into a single artefact |
| [`totals_go_nogo.py`](totals_go_nogo.py) | Go/no-go test: can a moneyline-style totals model beat the totals market? |

## Plots and reporting

| Script | Purpose |
|---|---|
| [`plot_3yr_bankroll.py`](plot_3yr_bankroll.py) | Replay the 3-year moneyline backtest at a $1000 starting bankroll |
| [`plot_3yr_compare.py`](plot_3yr_compare.py) | Compare bankroll curves across backtest variants at $1000 start, 1/6 Kelly |
| [`plot_5yr_bankroll.py`](plot_5yr_bankroll.py) | Plot the 5-year shipped-config bankroll curve at $1000 start, 1/6 Kelly |
| [`growth_rescore.py`](growth_rescore.py) | Re-score saved backtests by bankroll *growth*, not per-bet ROI |
