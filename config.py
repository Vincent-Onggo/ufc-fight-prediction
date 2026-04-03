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
TRAIN_CUTOFF = "2023-01-01"  # Train on fights before this date
VAL_CUTOFF = "2024-01-01"    # Validate on fights between TRAIN_CUTOFF and VAL_CUTOFF
# Test on fights after VAL_CUTOFF

# --- Walk-Forward CV Folds ---
CV_FOLDS = [
    {"train_end": "2019-01-01", "val_end": "2020-01-01"},
    {"train_end": "2020-01-01", "val_end": "2021-01-01"},
    {"train_end": "2021-01-01", "val_end": "2022-01-01"},
    {"train_end": "2022-01-01", "val_end": "2023-01-01"},
]

# --- Model Settings ---
EDGE_THRESHOLD = 0.05       # Minimum edge (5%) to recommend a bet
KELLY_FRACTION = 1 / 6      # Sixth-Kelly sizing
OPTUNA_N_TRIALS = 150

# --- Calibration ---
ECE_THRESHOLD = 0.02            # Maximum acceptable ECE for betting (tight)
CALIBRATION_METHOD = "auto"     # "auto", "isotonic", "platt", "temperature"

# --- Bankroll Management ---
MIN_BETS_SIGNIFICANCE = 100     # Minimum bets before trusting backtest ROI
MAX_LINES_PER_FIGHT = 2         # Max correlated bets per fight
MONTE_CARLO_SIMS = 10000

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
