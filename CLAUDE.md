# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

UFC fight duration prediction system. Scrapes historical fight data from UFCStats.com, engineers features with strict temporal filtering (no data leakage), trains ML models (XGBoost/LightGBM), and generates betting recommendations using Kelly Criterion sizing.

## Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Seed database (scrape UFCStats.com)
python -m database.seed                # Full scrape
python -m database.seed --incremental  # Only new events
python -m database.seed --limit 5      # Scrape 5 events (for testing)

# Train models
python -m models.train_duration
python -m models.train_decision
python -m models.train_round
python -m models.train_over_under --target over_2_5_rounds

# Train all over/under lines at once (1.5, 2.5, 3.5, 4.5)
python -m models.train_all_lines
python -m models.train_all_lines --lines 1.5 2.5
python -m models.train_all_lines --tune  # Optuna tuning per line

# Hyperparameter tuning (Optuna)
python -m models.hyperopt --model over_under --target over_2_5_rounds

# Import historical sportsbook odds
python -m database.import_odds --csv data/odds_history.csv
python -m database.import_odds --csv data/odds_history.csv --dry-run

# Generate predictions
python -m predict.score_card --card examples/ufc310.json
python -m predict.score_card --interactive

# Run tests
pytest tests/
pytest tests/test_features.py          # Single test file
pytest tests/test_features.py -k "test_name"  # Single test
```

## Architecture

**Data pipeline**: `scraper/ → database/ → features/ → models/ → predict/`

All modules are run as packages from the project root (e.g., `python -m database.seed`). Imports use the project root as the Python path.

### Key Design Decisions

- **Temporal filtering everywhere**: Feature engineering in `features/engineer.py` only uses data from fights *before* the current fight. This is the core invariant — never break it.
- **Walk-forward CV**: Model validation uses time-based splits defined in `config.py` (`CV_FOLDS`), not random splits. Train/val/test cutoffs are date-based (`TRAIN_CUTOFF`, `VAL_CUTOFF`).
- **4 complementary models**: Duration (regression), Decision (binary), Round (6-class), Over/Under (binary). Each in its own training script under `models/`.
- **Recency weighting**: Fighter features weight recent fights more heavily (`RECENCY_WEIGHTS = [0.4, 0.25, 0.15, 0.1, 0.1]` for last 5 fights). Applied to 12 features: 6 rate features (finish, decision, KO, sub, been_finished, early_finish) + 6 striking/grappling features.
- **Multi-calibration**: Auto-selects best calibration method (isotonic, Platt, temperature scaling) per model. ECE threshold of 0.02 for betting-grade calibration.
- **Real odds backtesting**: Backtest uses sportsbook odds from `odds_rounds` table when available. Fights without odds are skipped (not defaulted to even money).

### Module Roles

- **`config.py`** — All constants, paths, thresholds, and model settings. Central source of truth.
- **`database/`** — SQLite with WAL mode. Schema in `schema.sql`. `db.py` provides connection helpers and query functions. `seed.py` orchestrates scraping into DB.
- **`features/`** — `engineer.py` builds the full feature matrix. `duration_features.py` computes per-fighter and per-fight features. `feature_config.py` defines feature column lists and encodings.
- **`cardio/`** — Per-round performance decay analysis. Computes a 0-100 cardio index from R3/R1 output ratios (striking decay, accuracy decay, absorption spike, TD decay).
- **`styles/`** — K-Means clustering (8 clusters) to assign fighter archetypes. `matchup_matrix.py` computes avg duration/finish rates per archetype pair.
- **`models/`** — Training scripts, Optuna hyperopt, evaluation, calibration. `calibration.py` provides Isotonic/Platt/Temperature calibrators with auto-selection. `train_all_lines.py` trains all 4 over/under lines at once. Trained models saved as pickle files in `models/saved/`.
- **`predict/`** — `score_card.py` loads models and scores fights (single-line or all lines). `kelly.py` implements Kelly Criterion bet sizing. `display.py` renders Rich terminal tables. `bankroll.py` provides BankrollTracker with Sharpe ratio, Monte Carlo simulation, and bootstrap confidence intervals.

### Database

SQLite at `data/ufc.db`. Key tables: `events`, `fighters`, `fights`, `round_stats` (per-round), `fight_stats` (totals), `odds_rounds`, `fighter_styles`. Tests use in-memory SQLite via `sqlite3.connect(":memory:")`.

### Betting Logic

Edge = `model_prob - implied_prob`. Bets recommended when edge > `EDGE_THRESHOLD` (5%). Position sized with sixth-Kelly (`KELLY_FRACTION = 1/6`). Statistical significance checks warn when sample size is too small (~385 bets needed at 55% win rate for 95% confidence).
