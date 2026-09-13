<div align="center">

<img src="docs/logo.png" alt="Fight Edge" width="180">

# UFC Fight Prediction

**A walk-forward research pipeline for UFC fight outcomes: scrape, engineer, train, backtest, and honestly report whether the model beats the closing line.**

[![CI](https://github.com/Vincent-Onggo/ufc-fight-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/Vincent-Onggo/ufc-fight-prediction/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

</div>

---

## What this is

Sports betting markets are close to efficient, so the interesting question is not "can I predict fights" but **"can I predict fights better than the price the market already quotes?"** This repo is built to answer that question without fooling itself.

It scrapes three decades of UFC data, engineers strictly pre-fight features, trains gradient-boosted models for five prediction targets, and evaluates everything on **quarterly walk-forward windows against real historical sportsbook closing lines**. Every feature group has to clear a pre-registered ship gate before it enters a production preset, and the ones that failed are documented alongside the ones that passed.

| | |
|---|---|
| **Dataset** | 8,784 fights, 2,717 fighters, 781 events (1994 to 2026), 41,298 per-round stat rows, 5,085 closing moneylines |
| **Models** | Duration (regression), Decision (binary), Round (6-class), Over/Under (binary, 4 lines), Moneyline (binary) |
| **Validation** | 16 to 21 quarterly walk-forward windows, never a random split |
| **Code** | ~33k lines across 160 modules, 106 tests |

## Headline result

Measured on 16 quarterly walk-forward windows (2022-Q1 to 2026-Q1), 1,950 fights that carry a closing moneyline:

| Model | Brier | log-loss | vs. market |
|---|---:|---:|---|
| Closing line (no-vig market baseline) | 0.20238 | 0.6066 | baseline |
| **Fundamentals model (production preset)** | **0.19915** | **0.5923** | **ΔBrier −0.00323** |
| Kitchen-sink (every feature built) | 0.20557 | 0.6287 | worse than market |

Across 584 recommended bets, the model's chosen side sat **+10.1 percentage points above the closing line's implied probability**, the closest available proxy for closing line value. That proxy was positive in **16 of 16 quarters and 5 of 5 random seeds**.

**What this does not show:** realized ROI was +5.15% at seed 42, but the 95% CI is [−6.7%, +10.3%] and one of five seeds was negative. At n=584 the ROI is inside the noise band, and this README does not claim a profitable system. The full accounting, including the failed experiments, is in [`moneyline/RESULTS.md`](moneyline/RESULTS.md).

## Why the methodology is the point

Most betting-model repos report a backtest ROI and stop. The engineering here is mostly about the things that make that number meaningless if you get them wrong:

**Temporal filtering as a hard invariant.** Every feature in `features/engineer.py` is computed only from fights that happened *before* the fight being predicted. Fighter style clusters are refit per cutoff, Elo is carried forward, and age-decline curves are fit on the pre-cutoff slice only. Six dedicated tests assert this directly, for example `test_style_gmm_input_size_independent_of_post_cutoff` fails if a future fight ever leaks into the clustering input.

**Walk-forward, not cross-validation.** Train/validation cutoffs are dates, not row indices. Results are reported per quarter so a single lucky window cannot carry the aggregate.

**Real odds, no synthetic prices.** Backtests use archived sportsbook prices from the `odds_rounds` and `odds_moneyline` tables. Fights without a recorded price are dropped, never defaulted to even money, which would manufacture edge out of nothing.

**A pre-registered ship gate.** A feature group ships only if walk-forward CLV improves with |z| ≥ 1 *and* the result survives a seed change. Track-record/Elo features, style-mismatch matrices, and cumulative-mileage features were all built, all tested, and all **rejected** for failing that bar. Their builders stay in the tree for ablation, documented as null results.

**Calibration is treated as a first-class output.** `models/calibration.py` auto-selects between isotonic, Platt, and temperature scaling per model against an ECE threshold, because Kelly sizing on a miscalibrated probability is how a positive-edge model still loses money.

## Architecture

```mermaid
flowchart LR
    A["UFCStats.com<br/>BestFightOdds"] -->|scraper/| B[(SQLite<br/>data/ufc.db)]
    B -->|features/<br/>cardio/ styles/| C["Feature matrix<br/>strictly pre-fight"]
    C -->|models/| D["LightGBM / XGBoost<br/>+ calibration"]
    D -->|moneyline/<br/>walk_forward| E["Quarterly<br/>backtest"]
    D -->|predict/| F["Score card<br/>+ Kelly sizing"]
    E --> G["RESULTS.md<br/>ship / no-ship"]
```

## Quickstart

```bash
git clone https://github.com/Vincent-Onggo/ufc-fight-prediction.git
cd ufc-fight-prediction
pip install -r requirements.txt

# Pure-logic tests run immediately, no data needed
pytest tests/                      # 78 passed, 28 skipped

# Build the database (scrapes UFCStats.com, rate-limited, takes a while)
python -m database.seed --limit 5  # smoke test on 5 events
python -m database.seed            # full scrape

pytest tests/                      # 106 passed, DB-backed tier now runs

# Train and score
python -m models.train_all_lines
python -m predict.score_card --card examples/ufc_329.json

# Interactive dashboard
streamlit run dashboard/app.py
```

The scraped database is a generated artifact and is not committed. Tests that need it are marked `@pytest.mark.requires_db` and skip with an actionable message when it is absent (see [`tests/conftest.py`](tests/conftest.py)).

## Repo map

| Path | What lives there |
|---|---|
| `scraper/` | UFCStats and BestFightOdds scrapers, rate-limited with retries |
| `database/` | SQLite schema, seeding, odds import, winner backfill |
| `features/` | Feature engineering. `engineer.py` owns the no-leakage invariant |
| `cardio/` | Per-round decay analysis, 0 to 100 cardio index from R3/R1 output ratios |
| `styles/` | K-Means fighter archetypes and archetype-vs-archetype matchup matrix |
| `models/` | Training, Optuna tuning, calibration, evaluation |
| `moneyline/` | The moneyline research package: orientation, walk-forward, ensembles, [`RESULTS.md`](moneyline/RESULTS.md) |
| `predict/` | Score cards, Kelly sizing, bankroll tracking with Monte Carlo and bootstrap CIs |
| `dashboard/` | Streamlit app over the pipeline |
| `scripts/` | One-off research scripts, A/B probes, and sweeps ([index](scripts/README.md)) |
| `notes/` | Dated research logs and system-state snapshots |

## Honest limitations

- **Sample size.** 584 moneyline bets over five years is well under the ~385-bets-at-55% threshold needed for confidence, and the totals model's over_2_5 line lands at +0.86% ROI with a block-bootstrap CI of [−5.37%, +6.82%]. Directional, not proven.
- **Price-source uncertainty dominates.** A ±1pp shift in the assumed closing price swings totals ROI by 4.01pp, which is larger than any model improvement measured so far. Better odds data is the highest-leverage next step, ahead of any modelling change.
- **CLV proxy is not real CLV.** True CLV needs placement-time prices. The reported gap is model-vs-close at fight time, a directional proxy only. `predict/bet_log.py` plus `scripts/resolve_bet_log.py` compute real CLV going forward on live bets.
- **No line-movement data.** Opening lines, reverse line movement, and late-notice flags are unimplementable until opening prices are scraped prospectively. `moneyline/features/microstructure.py` is a documented no-op rather than a silent gap.

## Tech stack

Python 3.11+, pandas, NumPy, scikit-learn, LightGBM, XGBoost, Optuna, SHAP, SQLite, BeautifulSoup, Streamlit, Plotly, pytest, GitHub Actions. Developed with [Claude Code](https://claude.com/claude-code) as an agentic pair, with the research log kept in `notes/` and the agent's working context in [`CLAUDE.md`](CLAUDE.md).

## License

[MIT](LICENSE). This is a research project. Nothing here is betting advice, and the results above explicitly do not establish a profitable system.
