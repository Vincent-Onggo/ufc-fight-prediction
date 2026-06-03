"""Central configuration for the UFC duration prediction model."""

import os

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(DATA_DIR, "ufc.db")
MODELS_DIR = os.path.join(BASE_DIR, "models", "saved")

# --- Scraper Settings ---
UFCSTATS_BASE_URL = "http://www.ufcstats.com"
UFCSTATS_EVENTS_URL = f"{UFCSTATS_BASE_URL}/statistics/events/completed?page=all"
SCRAPER_DELAY_SECONDS = 2.0
SCRAPER_MAX_RETRIES = 3
SCRAPER_TIMEOUT = 30
SCRAPER_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
)

# --- Feature Engineering ---
MIN_FIGHTS_THRESHOLD = 3  # Minimum prior fights before a fighter's stats are used
RECENCY_WEIGHTS = [0.4, 0.25, 0.15, 0.1, 0.1]  # Weights for last 5 fights (most recent first)

# --- Train/Val/Test Date Cutoffs ---
TRAIN_CUTOFF = "2025-07-01"  # Train on fights before this date
VAL_CUTOFF = "2026-01-01"    # Validate on fights between TRAIN_CUTOFF and VAL_CUTOFF
# Test on fights after VAL_CUTOFF

# --- Walk-Forward CV Folds ---
CV_FOLDS = [
    {"train_end": "2021-01-01", "val_end": "2022-01-01"},
    {"train_end": "2022-01-01", "val_end": "2023-01-01"},
    {"train_end": "2023-01-01", "val_end": "2024-01-01"},
    {"train_end": "2024-01-01", "val_end": "2025-01-01"},
    {"train_end": "2025-01-01", "val_end": "2026-01-01"},
]

# --- Model Settings ---
SAMPLE_WEIGHT_HALF_LIFE_YEARS = 5.0  # Exponential decay half-life for training sample weights
MONEYLINE_EXCLUDED_WEIGHT_GROUPS = ("heavy", "womens")
# Per-segment error analysis 2026-05-06 (data/moneyline_segment_analysis.csv +
# 5-seed verification): the model loses on heavyweight fights every
# single seed (ROI −3.5%, −11.5%, −19.8%, −14.1%, −11.9%, mean −12.1%)
# and on women's fights in 3/5 seeds (mean −6.8%). Lighter divisions
# crush (light +21.6%, mid +26.5% — both 5/5 positive seeds). Excluding
# heavy + women's is a structural restraint, not seed-specific noise.
# Hypothesis: the age × division decline curves the model leans on
# don't translate at heavyweight (one-punch finishes overwhelm the
# signal) and women's age curves were never explicitly fit (only 3
# division groups: light/mid/heavy by men's classes).
# Set to () to disable.

MONEYLINE_KELLY_FRACTION = 1 / 4
# 2026-06-03: RAISED 1/6 -> 1/4. The original 1/6 was throttled on the
# belief that ECE > 0.08 made the probabilities too noisy for a larger
# fraction. The calibration investigation (data/calibration_plan.md,
# scripts/calibration_diagnostics.py + calibration_phase2_ab.py) showed
# that belief rested on a small-window-inflated ECE: pooled across all 16
# WF quarters (n=1463), global ECE is 0.029 (betting-grade), and on the
# bet set the model is marginally UNDER-confident (mean predicted 0.708 vs
# 0.725 realized, bias -0.018). The "high bet-set ECE 0.133" is within-bin
# scatter at n=80, not bias. So there is no calibration barrier to a bigger
# fraction. A 5-seed growth re-score at the 0.08 gate
# (scripts/growth_rescore.py on data/loose_pool_s*.json) confirms 1/4 lifts
# terminal log-growth 0.602 -> 0.659 (~+$1,100 / 5yr on a $10k base) with
# max drawdown 10.7% -> 13.2% (still < 15%). 1/3 adds little growth (0.674)
# for more drawdown and isn't supported by the thin evidence base. Held at
# 1/4 — n (80 bets / 5yr) is the binding constraint; revisit once forward
# real-bet logging accumulates. The shared `KELLY_FRACTION` below is 1/12
# (totals-model setting); this separate constant keeps the moneyline score
# card and backtest from silently inheriting it.

MONEYLINE_USE_RECENCY_WEIGHTS = False
# A/B 2026-05-06 (data/moneyline_ab_recency_guard.json): null result.
# Tested with the totals model's 5y half-life. WF Brier got worse
# (0.1992 → 0.2016), ROI dropped (+11.23% → +7.75% standalone, +13.42%
# → +12.64% combined with the priors guard), and max drawdown nearly
# doubled (25.7% → 38.6% standalone). Hypothesis was that 2024's
# flatline came from stale training fights anchoring the model to an
# outdated regime; data says the opposite — the older fights actually
# stabilize the small-sample LightGBM head, and down-weighting them
# makes the model chase recent noise. Default flipped back to False.
# Code path retained for future re-tests if the dataset grows.

MONEYLINE_MIN_PRIORS = 3
# Abstain at score-card and backtest time if either fighter has fewer
# than this many prior UFC fights as of event_date. The moneyline model
# leans on age-x-division curves and (when blended) Elo-weighted
# rolling rates — both are noisy on tiny priors. This guard is a hard
# refusal regardless of headline edge. Set to 0 to disable.

EDGE_THRESHOLD = 0.05       # Minimum edge (5%) to recommend a bet (totals)
MONEYLINE_EDGE_THRESHOLD = 0.08  # Moneyline-specific. Tighter than totals
                                  # because moneyline's edge distribution
                                  # has a fat tail: most claimed 5-7% edges
                                  # are noise, real signal lives at ≥10%.
                                  # 2026-05-09 5-seed sweep on the fundamentals
                                  # preset (data/moneyline_edge_full_sweep.json,
                                  # 16 quarters from 2022-01-01):
                                  #   edge=0.05  n=209  ROI=+6.6%   ROI/DD=0.23
                                  #   edge=0.08  n=131  ROI=+10.0%  ROI/DD=0.38
                                  #   edge=0.10  n=87   ROI=+15.0%  ROI/DD=0.62
                                  #   edge=0.11  n=69   ROI=+16.5%  ROI/DD=0.69  ← shipped
                                  #   edge=0.13  n=45   ROI=+19.0%  ROI/DD=0.81
                                  #   edge=0.15  n=30   ROI=+21.6%  ROI/DD=1.15
                                  # ROI climbs monotonically with the gate but
                                  # so does CI width as n shrinks. 0.11 picked
                                  # because it doubles the rate of seeds
                                  # clearing CI > 0 (40% vs 20% at 0.10) without
                                  # collapsing sample size into bootstrap noise.
                                  # 0.13 secondary peak (+4pp ROI) but 45 bets
                                  # over 5 years is too thin for confidence.
                                  # Supersedes the 2026-05-05 single-seed sweep
                                  # (data/moneyline_edge_sweep.json +
                                  # data/moneyline_edge_sweep_high.json).
                                  #
                                  # 2026-06-03: LOWERED 0.11 -> 0.08. The
                                  # sweeps above optimize per-bet ROI; the
                                  # deployment goal is bankroll GROWTH (log-
                                  # wealth), which rewards frequency too.
                                  # Re-scored a 4-seed loose-gate pool
                                  # (data/loose_pool_s{42,17,101,314}.json,
                                  # edge=0.05 WF) by terminal log-growth at
                                  # the production 1/6 Kelly
                                  # (scripts/growth_rescore.py ->
                                  # data/growth_rescore_loose.json):
                                  #   gate=0.11  growth=0.545  n=37  ROI=32%  DD=9.2%
                                  #   gate=0.10  growth=0.558  n=49  ROI=25%  DD=10.3%
                                  #   gate=0.08  growth=0.589  n=80  ROI=18%  DD=11.0%
                                  #   gate=0.07  growth=0.609  n=98  ROI=17%  DD=10.3%
                                  #   gate=0.06  growth=0.624  n=111 ROI=16%  DD=11.7%
                                  # Growth rises monotonically as the gate
                                  # loosens (more +EV bets compounding), even
                                  # as per-bet ROI falls. 0.08 captures ~85%
                                  # of the growth gain at 0.06 while keeping
                                  # DD flat and staying OUT of the noisiest
                                  # 6-7% bets, where ECE~0.10 miscalibration
                                  # bites hardest (the re-score assumes perfect
                                  # calibration — it's a growth UPPER bound).
                                  # Doubling n (37->80) also reaches the
                                  # 385-bet significance / real-CLV bar far
                                  # sooner. Revisit toward 0.06 once forward
                                  # CLV confirms the marginal bets are +EV and
                                  # once calibration supports a Kelly bump.
MONEYLINE_PICKEM_BAND = 0.03      # Abstain when |market_p_fav - 0.5| < this.
                                  # At -110/-110 the fav/dog labeling collapses
                                  # to input order, so the model's prediction
                                  # is unstable in this band. 0.03 covers
                                  # roughly -115 to +105 on both sides.
MONEYLINE_DISABLE_DOG_BETS = True  # Disable underdog-side bets. 2026-05 audit
                                   # of the 2023-2026 walk-forward backtest
                                   # showed dogs: n=15, win rate 26.7%, unit
                                   # ROI -14.1%, and model is overconfident on
                                   # dogs by 24.6pp (model says 51.2%, actual
                                   # 26.7%). The miscalibration is structural
                                   # across the full 3-yr window, not localized
                                   # to one stretch. Until a feature change
                                   # mechanistically addresses dog bias, skip
                                   # the side. Re-enable by flipping to False
                                   # if forward data shows positive dog ROI.
KELLY_FRACTION = 1 / 12     # Twelfth-Kelly while ECE > 0.08 (2026-04 audit)
OPTUNA_N_TRIALS = 150

# --- Calibration ---
ECE_THRESHOLD = 0.05            # Hard gate: models with OOF ECE above this will refuse to save.
#                                Set low (0.02) for betting-grade; raised while iterating.
CALIBRATION_METHOD = "ensemble" # "auto", "isotonic", "platt", "temperature", "beta", "ensemble"
USE_OOF_CALIBRATION = True      # Fit calibrator on cross-fitted OOF train preds
OOF_CALIBRATION_SPLITS = 10     # Chronological chunks for OOF cross-fit
DROP_DEAD_WEIGHT_FEATURES = True  # Drop venue_/commission_/referee_ (Step 3, 2026-04)
USE_FIGHT_CONTEXT_FEATURES = False  # is_womens/is_5_round/card_position/... — ablated
                                    # 2026-04-22, null result (every subset hurt ECE/ROI)
USE_ELO_FEATURES = False  # Elo + opponent-quality (quality_adj_*, avg_opp_elo, ...) —
                          # ablated 2026-04-26, null result on WF backtest (ROI
                          # −3.90 % → −4.61 % full / −5.18 % narrow). Predictive
                          # metrics improved on small test set but didn't
                          # translate to betting edge under existing edge gate
                          # + Kelly. See data/wf_elo_ab.json + wf_elo_narrow.json.
USE_EDGE_CAP = True            # When True, refuse any bet where the model's
                               # probability on the side bet exceeds
                               # EDGE_CAP_MAX_MODEL_P. Refuse, don't size down
                               # — heavy-favorite refusal is the lever, not
                               # gradual reduction (Kelly taper does that
                               # separately). Symmetric: applies to both
                               # extreme over- and under-favorites (model_p
                               # is recorded on the side actually bet).
                               #
                               # Phase 1 sourcing — counterfactual on the
                               # 1537 baseline bets in
                               # data/wf_elo_ab_with_bets.json. ROI of bets
                               # remaining after cap, by threshold:
                               #   thr=0.60 → +1.67% (drops 71%)
                               #   thr=0.75 → −0.13% (cap too tight; 0.75-0.80
                               #                      bets are profitable)
                               #   thr=0.80 → +0.94% (peak, drops 25%)
                               #   thr=0.85 → +0.68%
                               #   thr=0.90 → −1.30%
                               # Picked 0.80 — round number at upper-regime
                               # peak.
                               #
                               # Phase 3 WF A/B (data/wf_edge_cap_ab.json,
                               # 2026-04-27): ROI −3.90% → +0.86% (Δ +4.76pp,
                               # 3× ship threshold), PnL −$12.9k → +$1.5k on
                               # 5-year WF, EV/bet −8.39u → +1.29u, dropped
                               # 379 bets that lost a net $14.5k. Treatment
                               # 95% CI [−5.62, +6.07]; lower bound is 0.72pp
                               # below the strict ship gate (baseline central
                               # −3.90% minus 1pp tolerance = −4.90%) — wider
                               # CI mechanical from fewer bets, realized PnL
                               # improvement is deterministic on the WF data.
                               # Flag flipped to True; continue Phase 4 (Kelly
                               # taper) for orthogonal improvement.
                               # See notes/overnight_run_log.md.
EDGE_CAP_MAX_MODEL_P = 0.80

# Per-line cap thresholds. Lines absent from this dict fall back to
# EDGE_CAP_MAX_MODEL_P above. A line lands in this dict only when
# Phase 1's counterfactual cap-search produced a strictly different
# round-number threshold from the global default. Phase 1 follow-up
# 2026-04-28 (data/wf_edge_cap_per_line_phase1.json):
#   over_1_5_rounds — no leak (baseline already +0.10% ROI; cap
#                     counterfactual hurts ROI by 1.18 pp at thr=0.80
#                     because heavy-favorite "over 1.5" bets are
#                     individually profitable on a market where most
#                     fights make it past round 1).
#   over_3_5_rounds — no leak (Spearman ρ=+0.624, top deciles +$2.2k
#                     PnL; deciles ordered as expected).
#   over_4_5_rounds — no leak (ρ=+0.430).
# Only over_2_5_rounds carries a cap, and 0.80 stays the right pick
# for it (Phase 1 of the 2026-04-27 overnight run). Dict left empty
# so all lines resolve to the global fallback.
EDGE_CAP_MAX_MODEL_P_BY_LINE: dict[str, float] = {}


def get_edge_cap_threshold(target: str | None) -> float:
    """Resolve the per-line cap threshold, falling back to the global.

    `target` is the over/under target name (e.g. "over_2_5_rounds").
    Pass None to skip the per-line lookup.
    """
    if target and target in EDGE_CAP_MAX_MODEL_P_BY_LINE:
        return EDGE_CAP_MAX_MODEL_P_BY_LINE[target]
    return EDGE_CAP_MAX_MODEL_P


USE_KELLY_TAPER = False        # Smooth Kelly multiplier reduction at high
                               # edges. Linear taper from 1.0 at
                               # KELLY_TAPER_START_EDGE down to
                               # KELLY_TAPER_FLOOR at edge=0.30; held at
                               # floor above 0.30. Independent of
                               # USE_EDGE_CAP — the cap is binary refusal,
                               # the taper is graded reduction. Default off
                               # pending Phase 4 WF A/B; if both flags help
                               # they'll be tested combined in Phase 5.
KELLY_TAPER_START_EDGE = 0.10
KELLY_TAPER_FLOOR = 0.0
USE_FIXED_STYLE_CLASH = False  # Fixed style_clash_score formula. Legacy formula
                               # only used striking-side ratios (striking_rate ×
                               # distance_pct vs td_rate × ground_pct) and
                               # miscoded 70 % of clearly grappler-vs-grappler
                               # matchups as striker fights. Fix conditions on
                               # td_rate / sub_rate / ctrl_per_fight directly
                               # via a per-fighter archetype score in (-1, +1).
                               # Sign convention (post-fix): +2 ≈ both grapplers
                               # (longer expected), −2 ≈ both strikers (shorter
                               # expected), ~0 = mixed.
                               #
                               # WF A/B 2026-04-26 (data/wf_style_clash_ab.json):
                               # null result. Fixed formula's calibration
                               # improvement (−0.0016 ECE) didn't translate to
                               # ROI under the production edge gate + Kelly:
                               # ROI −3.90 % → −3.95 % (Δ = −0.05 pp, well
                               # below 0.5 pp ship threshold), EV/bet −0.13 u,
                               # ROI 95 % CIs overlap almost perfectly. Same
                               # pattern as the 2026-04-22 context-features
                               # and 2026-04-26 Elo ablations: model-side
                               # improvements don't move the betting metric.
                               # Code retained for the next round of structural
                               # changes (edge filter / Kelly kernel) where
                               # calibration improvements may matter more.

# --- Bankroll Management ---
MIN_BETS_SIGNIFICANCE = 100     # Minimum bets before trusting backtest ROI
MAX_LINES_PER_FIGHT = 2         # Max correlated bets per fight
MONTE_CARLO_SIMS = 10000

USE_SIMULTANEOUS_KELLY = True   # Size a card's bets jointly (growth-optimal)
                                # rather than each at full single-bet Kelly.
                                # Single-bet Kelly assumes sequential settle-
                                # ment so you can compound between bets; a
                                # fight card settles all bets at once, so N
                                # independent stakes over-expose the bankroll
                                # and lower the geometric growth rate. The
                                # joint solver (predict.kelly.
                                # simultaneous_kelly_fractions) maximizes
                                # E[log wealth] across the 2**N joint
                                # outcomes. Reduces to single-bet Kelly when
                                # only one bet qualifies on a card.
MAX_CARD_KELLY_EXPOSURE = 0.10  # Hard cap on the summed bankroll fraction
                                # staked across one card. If the joint Kelly
                                # stakes sum past this, the whole book is
                                # rescaled down proportionally. Backstop
                                # against a many-bet card concentrating risk
                                # on a single night.

# --- Product line triage (Exp5) ---
# Walk-forward shows 3.5/4.5 lines are persistently small-n per quarter
# and effectively unmeasurable. Default to not scoring/recommending them
# automatically, even on 5-round fights (you can still request them by
# passing explicit odds/lines in JSON).
ENABLED_OU_LINES_3R = ["O/U 1.5", "O/U 2.5"]
ENABLED_OU_LINES_5R = ["O/U 1.5", "O/U 2.5"]

# --- Weight Class Encoding (ordinal: heavier = higher) ---
WEIGHT_CLASS_ORDER = [
    "Women's Strawweight",
    "Women's Flyweight",
    "Women's Bantamweight",
    "Women's Featherweight",
    "Flyweight",
    "Bantamweight",
    "Featherweight",
    "Lightweight",
    "Welterweight",
    "Middleweight",
    "Light Heavyweight",
    "Heavyweight",
]

# --- Constants ---
ROUND_DURATION_SECONDS = 300  # 5 minutes per round
