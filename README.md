<div align="center">

<img src="docs/logo.png" alt="Fight Edge" width="180">

# UFC Fight Prediction

**Can a machine learning model predict UFC fights more accurately than the betting market already does?**

[![CI](https://github.com/Vincent-Onggo/ufc-fight-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/Vincent-Onggo/ufc-fight-prediction/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

</div>

---

## The idea

Predicting UFC fights sounds hard, but there is a dumb baseline that does well: always pick the favorite, and you are right about 69% of the time. So "69% accuracy" means nothing on its own.

The real bar is the betting market. Sportsbooks publish odds that convert directly into a probability, and those odds are set by people who do this for a living. **If your model can't beat that number, it has learned nothing the market didn't already know.**

So that is what this repo measures. It scrapes three decades of UFC data, builds features, trains models, and scores them against the actual historical odds. It turns out to beat the market, but by a small margin, on a sample too small to call it a money-maker. The honest version of that is below, including the ideas that didn't work.

| | |
|---|---|
| **Data** | 8,784 fights, 2,717 fighters, 781 events (1994 to 2026), 41,298 per-round stat rows, 5,085 historical odds |
| **Predicts** | who wins, how long the fight lasts, which round it ends in, whether it goes the distance, over/under on rounds |
| **Stack** | Python, LightGBM / XGBoost, scikit-learn, SQLite, Streamlit, pytest |
| **Size** | ~33k lines, 160 modules, 106 tests, CI on 3.11 and 3.12 |

## The result

Two terms you need first:

- **Brier score** measures how wrong predicted probabilities are, averaged over every fight. If you say 0.70 and it happens, your error is `(1 − 0.70)² = 0.09`. **Lower is better.** It is just mean squared error for probabilities.
- **Closing line** is the final odds before a fight, with the bookmaker's built-in margin stripped out. That gives you the market's own probability for the fight, which is the thing to beat.

Measured over 1,950 fights across 16 quarterly windows (2022 to 2026):

| | Brier score | Better than market? |
|---|---:|---|
| The betting market's closing line | 0.20238 | baseline |
| **This model** | **0.19915** | **yes, by 0.0032** |
| Same model with every feature I built thrown in | 0.20557 | no, worse than the market |

The model's probabilities are measurably more accurate than the market's, over five years of fights. The margin is small, roughly 1.6% relative, which is about what you should expect against a market this efficient. Anyone claiming a huge margin here is either wrong or leaking future data.

The third row is worth as much as the second: throwing every feature at the model made it **worse than doing nothing**. More features is not more signal.

## Does it actually make money?

**Unproven, and the README is not going to pretend otherwise.**

Simulated over 584 bets, it returned +5.15%. But the 95% confidence interval runs from **−6.7% to +10.3%**, and one of five random seeds came out negative. That interval contains zero, so the correct conclusion is "not demonstrated," not "profitable." You would need roughly 385 bets at a 55% win rate before the number means anything, and five years of UFC does not supply enough fights to get there.

The sturdier signal is this: on every bet it recommended, the model's probability sat **10.1 percentage points above** the market's, and that held in **16 of 16 quarters and 5 of 5 random seeds**. Disagreeing with the market consistently in the same direction is what a real edge looks like. Confirming it is a matter of collecting more bets, which is why `predict/bet_log.py` logs live picks going forward.

## The four ways a project like this fools itself

Most of the engineering here exists to avoid these, not to squeeze out accuracy.

**1. Data leakage.** The obvious trap is using information that did not exist yet. A fighter's career win rate *today* includes the fight you are trying to predict. Every feature in `features/engineer.py` is computed only from fights that happened strictly earlier, and the tests enforce it: `test_style_gmm_input_size_independent_of_post_cutoff` fails if a single future fight ever reaches the clustering step. Six tests exist purely to catch leakage.

**2. Random train/test splits.** Shuffling rows lets the model train on 2025 and predict 2019, which is not a situation that will ever happen in reality. Splits here are by **date**: train on everything before a cutoff, predict the next quarter, roll the cutoff forward, repeat 16 times. Results are reported per quarter so one lucky window cannot carry the average.

**3. Fake odds.** If a fight has no recorded historical price and you quietly assume even money, you have invented edge out of nothing. Fights without a real archived price are dropped instead.

**4. Believing your own good news.** Before a feature ships, it has to beat a gate set *in advance*: improve on walk-forward and survive a change of random seed. Elo ratings, fighter-style matchup matrices, and career-mileage features were all built, all tested, and all **rejected** for failing it. The code is still in the tree, documented as null results in [`moneyline/RESULTS.md`](moneyline/RESULTS.md), because "I tried this and it didn't work" is a result.

There is a fifth, quieter one: a model can be accurate on average and still badly overconfident on specific predictions, which matters a lot when bet size scales with confidence. `models/calibration.py` fixes this by fitting a correction curve to the raw probabilities and auto-picking the best of three methods.

## How it fits together

```mermaid
flowchart LR
    A["UFCStats.com<br/>BestFightOdds"] -->|scraper/| B[(SQLite<br/>data/ufc.db)]
    B -->|features/<br/>cardio/ styles/| C["Feature matrix<br/>past fights only"]
    C -->|models/| D["LightGBM / XGBoost<br/>+ calibration"]
    D -->|moneyline/| E["Walk-forward<br/>backtest"]
    D -->|predict/| F["Fight card<br/>+ bet sizing"]
    E --> G["RESULTS.md<br/>ship / don't ship"]
```

## Quickstart

```bash
git clone https://github.com/Vincent-Onggo/ufc-fight-prediction.git
cd ufc-fight-prediction
pip install -r requirements.txt

# Runs immediately, no data needed
pytest                             # 78 passed, 28 skipped

# Build the database (scrapes UFCStats.com, rate-limited, so it takes a while)
python -m database.seed --limit 5  # try 5 events first
python -m database.seed            # the full scrape

pytest                             # 106 passed, the data-backed tests now run

# Train and predict
python -m models.train_all_lines
python -m predict.score_card --card examples/ufc_329.json

# Dashboard
streamlit run dashboard/app.py
```

The scraped database is a generated file and is not committed to git. Tests that need it are marked `@pytest.mark.requires_db` and skip with an explanation when it is missing, so a fresh clone is green rather than a wall of red (see [`tests/conftest.py`](tests/conftest.py)).

## Repo map

| Path | What's in it |
|---|---|
| `scraper/` | Scrapers for UFCStats and BestFightOdds, rate-limited with retries |
| `database/` | SQLite schema, seeding, odds import |
| `features/` | Feature engineering. `engineer.py` owns the no-leakage rule |
| `cardio/` | Fatigue: how much a fighter's output drops from round 1 to round 3 |
| `styles/` | Clusters fighters into archetypes, then scores archetype-vs-archetype matchups |
| `models/` | Training, hyperparameter tuning, calibration, evaluation |
| `moneyline/` | Win/loss model and its walk-forward backtest, plus [`RESULTS.md`](moneyline/RESULTS.md) |
| `predict/` | Scoring a fight card, bet sizing, bankroll simulation |
| `dashboard/` | Streamlit UI over the whole pipeline |
| `scripts/` | One-off experiments and sweeps ([indexed here](scripts/README.md)) |
| `notes/` | Dated research logs |

## Known limitations

- **Not enough bets.** 584 over five years, against the ~385-at-55% needed for confidence in a *different* configuration. Directional, not proven.
- **The odds data is the weak link.** Shifting the assumed price by one percentage point swings simulated returns by four points, which is larger than any modelling improvement measured so far. Better price data beats better models as the next step.
- **No line-movement features.** Detecting where the market moved before a fight needs opening prices, which were never recorded. `moneyline/features/microstructure.py` is an explicit, documented no-op rather than a silent gap.

## Built with

Python 3.11+, pandas, NumPy, scikit-learn, LightGBM, XGBoost, Optuna, SHAP, SQLite, BeautifulSoup, Streamlit, Plotly, pytest, GitHub Actions. Developed alongside [Claude Code](https://claude.com/claude-code), with the research log in `notes/` and the agent's working context in [`CLAUDE.md`](CLAUDE.md).

## License

[MIT](LICENSE). Research project. Not betting advice, and as stated above it does not demonstrate a profitable system.
