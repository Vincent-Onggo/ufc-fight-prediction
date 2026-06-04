"""Feature configuration and registry."""

# Fight method values that should be excluded from both training labels and
# historical aggregates. These outcomes have unreliable durations (fight
# didn't complete normally) and pollute been_finished_rate / finish_rate.
EXCLUDED_METHODS = ("Overturned", "CNC", "DQ", "NC")

# SQL fragment for injecting into WHERE clauses. Uses COALESCE so NULL
# methods don't get dropped inadvertently.
EXCLUDED_METHODS_SQL = (
    "COALESCE(f.method,'') NOT IN ('Overturned','CNC','DQ','NC')"
)

# Weight class ordinal encoding (heavier = higher, more finishes expected)
WEIGHT_CLASS_ENCODING = {
    "Women's Strawweight": 0,
    "Women's Flyweight": 1,
    "Women's Bantamweight": 2,
    "Women's Featherweight": 3,
    "Flyweight": 4,
    "Bantamweight": 5,
    "Featherweight": 6,
    "Lightweight": 7,
    "Welterweight": 8,
    "Middleweight": 9,
    "Light Heavyweight": 10,
    "Heavyweight": 11,
}

# Stance encoding
STANCE_ENCODING = {
    "Orthodox": 0,
    "Southpaw": 1,
    "Switch": 2,
}

# Stance matchup encoding (some matchups create different dynamics)
STANCE_MATCHUP_ENCODING = {
    ("Orthodox", "Orthodox"): 0,
    ("Orthodox", "Southpaw"): 1,
    ("Orthodox", "Switch"): 2,
    ("Southpaw", "Orthodox"): 1,  # Same as O vs S
    ("Southpaw", "Southpaw"): 3,
    ("Southpaw", "Switch"): 4,
    ("Switch", "Orthodox"): 2,
    ("Switch", "Southpaw"): 4,
    ("Switch", "Switch"): 5,
}

# Features that get computed per fighter (prefixed f1_ and f2_)
FIGHTER_FEATURES = [
    "avg_fight_duration",
    "median_fight_duration",
    "finish_rate",
    "ko_finish_rate",
    "sub_finish_rate",
    "decision_rate",
    "avg_finish_round",
    "early_finish_rate",
    "time_variance",
    "five_round_experience",
    "championship_rounds_reached",
    "recent_form_duration",
    "been_finished_rate",
    "ko_loss_rate",
    "sub_loss_rate",
    "days_since_last_fight",
    "age",
    "num_fights",
    "sig_strikes_per_min",
    "sig_strike_accuracy",
    "takedowns_per_15min",
    "takedown_accuracy",
    "takedown_defense",
    "sub_attempts_per_15min",
    "control_time_per_fight",
    "absorbed_per_min",
    # Recency-weighted rates (last 5 fights, weighted by RECENCY_WEIGHTS)
    "recent_finish_rate",
    "recent_decision_rate",
    "recent_ko_finish_rate",
    "recent_sub_finish_rate",
    "recent_been_finished_rate",
    "recent_early_finish_rate",
    # Recency-weighted striking/grappling
    "recent_sig_strikes_per_min",
    "recent_sig_strike_accuracy",
    "recent_takedowns_per_15min",
    "recent_takedown_accuracy",
    "recent_takedown_defense",
    "recent_absorbed_per_min",
    # Opponent-quality (Elo) features — emitted only when
    # config.USE_ELO_FEATURES=True (default False; ablation 2026-04-26
    # showed null result on WF backtest).
    # "elo", "avg_opp_elo", "avg_opp_elo_finished", "max_opp_elo_finished",
    # "avg_opp_elo_finished_by", "max_opp_elo_finished_by",
    # "quality_adj_finish_rate", "quality_adj_been_finished_rate",
    # "num_finishes_vs_top_opponents",
]

# Fight-level features
FIGHT_FEATURES = [
    "combined_finish_rate",
    "combined_decision_rate",
    "finish_rate_differential",
    "combined_been_finished_rate",
    "combined_recent_finish_rate",
    "combined_recent_decision_rate",
    "scheduled_rounds",
    "weight_class_encoded",
    "reach_differential",
    "stance_matchup",
    "age_differential",
    "avg_age",
    "referee_avg_duration",
    "referee_early_stoppage_rate",
    "referee_decision_rate",
    "referee_total_fights",
    "is_main_event",
    # Cardio features
    "cardio_differential",
    "avg_cardio",
    "cardio_mismatch",
    # Venue features
    "is_small_cage",
    # Opponent-quality (Elo) fight-level features — gated by
    # config.USE_ELO_FEATURES (default False).
    # "elo_differential", "avg_elo", "combined_avg_opp_elo",
    # "combined_quality_adj_finish_rate",
]

# Style vector features (per fighter)
STYLE_FEATURES = [
    "striking_rate",
    "striking_accuracy",
    "head_pct",
    "body_pct",
    "leg_pct",
    "distance_pct",
    "clinch_pct",
    "ground_pct",
    "td_rate",
    "td_accuracy",
    "sub_rate",
    "ctrl_per_fight",
    "kd_rate",
]
