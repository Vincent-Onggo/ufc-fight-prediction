-- UFC Fight Duration Prediction Model — Database Schema

CREATE TABLE IF NOT EXISTS events (
    event_id    TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    date        TEXT NOT NULL,  -- ISO format: YYYY-MM-DD
    location    TEXT,
    url         TEXT
);

CREATE TABLE IF NOT EXISTS fighters (
    fighter_id      TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    nickname        TEXT,
    height_inches   REAL,
    reach_inches    REAL,
    stance          TEXT,  -- Orthodox, Southpaw, Switch
    dob             TEXT,  -- ISO format: YYYY-MM-DD
    url             TEXT
);

CREATE TABLE IF NOT EXISTS referees (
    referee_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS fights (
    fight_id            TEXT PRIMARY KEY,
    event_id            TEXT NOT NULL REFERENCES events(event_id),
    fighter1_id         TEXT NOT NULL REFERENCES fighters(fighter_id),
    fighter2_id         TEXT NOT NULL REFERENCES fighters(fighter_id),
    winner_id           TEXT REFERENCES fighters(fighter_id),  -- NULL for draws/NC
    weight_class        TEXT,
    scheduled_rounds    INTEGER NOT NULL DEFAULT 3,
    result              TEXT,      -- W/L/D/NC
    method              TEXT,      -- KO/TKO, Submission, Decision - Unanimous, etc.
    method_detail       TEXT,      -- e.g., "Rear Naked Choke", "Punch"
    finish_round        INTEGER,
    finish_time         TEXT,      -- "M:SS" format as scraped
    finish_time_seconds INTEGER,   -- Time within the finishing round in seconds
    total_time_seconds  INTEGER,   -- Total fight duration: (finish_round-1)*300 + finish_time_seconds
    is_title_fight      INTEGER NOT NULL DEFAULT 0,
    is_main_event       INTEGER NOT NULL DEFAULT 0,
    card_position       INTEGER,   -- Position on the card (1 = first fight)
    referee_id          INTEGER REFERENCES referees(referee_id),
    event_date          TEXT,      -- Denormalized for easy time filtering
    url                 TEXT
);

CREATE TABLE IF NOT EXISTS round_stats (
    fight_id                    TEXT NOT NULL REFERENCES fights(fight_id),
    fighter_id                  TEXT NOT NULL REFERENCES fighters(fighter_id),
    round_num                   INTEGER NOT NULL,
    knockdowns                  INTEGER DEFAULT 0,
    sig_strikes_landed          INTEGER DEFAULT 0,
    sig_strikes_attempted       INTEGER DEFAULT 0,
    total_strikes_landed        INTEGER DEFAULT 0,
    total_strikes_attempted     INTEGER DEFAULT 0,
    takedowns_landed            INTEGER DEFAULT 0,
    takedowns_attempted         INTEGER DEFAULT 0,
    submission_attempts         INTEGER DEFAULT 0,
    reversals                   INTEGER DEFAULT 0,
    control_time_seconds        INTEGER DEFAULT 0,
    head_strikes_landed         INTEGER DEFAULT 0,
    head_strikes_attempted      INTEGER DEFAULT 0,
    body_strikes_landed         INTEGER DEFAULT 0,
    body_strikes_attempted      INTEGER DEFAULT 0,
    leg_strikes_landed          INTEGER DEFAULT 0,
    leg_strikes_attempted       INTEGER DEFAULT 0,
    distance_strikes_landed     INTEGER DEFAULT 0,
    distance_strikes_attempted  INTEGER DEFAULT 0,
    clinch_strikes_landed       INTEGER DEFAULT 0,
    clinch_strikes_attempted    INTEGER DEFAULT 0,
    ground_strikes_landed       INTEGER DEFAULT 0,
    ground_strikes_attempted    INTEGER DEFAULT 0,
    PRIMARY KEY (fight_id, fighter_id, round_num)
);

CREATE TABLE IF NOT EXISTS fight_stats (
    fight_id                    TEXT NOT NULL REFERENCES fights(fight_id),
    fighter_id                  TEXT NOT NULL REFERENCES fighters(fighter_id),
    knockdowns                  INTEGER DEFAULT 0,
    sig_strikes_landed          INTEGER DEFAULT 0,
    sig_strikes_attempted       INTEGER DEFAULT 0,
    sig_strike_pct              REAL,
    total_strikes_landed        INTEGER DEFAULT 0,
    total_strikes_attempted     INTEGER DEFAULT 0,
    takedowns_landed            INTEGER DEFAULT 0,
    takedowns_attempted         INTEGER DEFAULT 0,
    takedown_pct                REAL,
    submission_attempts         INTEGER DEFAULT 0,
    reversals                   INTEGER DEFAULT 0,
    control_time_seconds        INTEGER DEFAULT 0,
    head_strikes_landed         INTEGER DEFAULT 0,
    head_strikes_attempted      INTEGER DEFAULT 0,
    body_strikes_landed         INTEGER DEFAULT 0,
    body_strikes_attempted      INTEGER DEFAULT 0,
    leg_strikes_landed          INTEGER DEFAULT 0,
    leg_strikes_attempted       INTEGER DEFAULT 0,
    distance_strikes_landed     INTEGER DEFAULT 0,
    distance_strikes_attempted  INTEGER DEFAULT 0,
    clinch_strikes_landed       INTEGER DEFAULT 0,
    clinch_strikes_attempted    INTEGER DEFAULT 0,
    ground_strikes_landed       INTEGER DEFAULT 0,
    ground_strikes_attempted    INTEGER DEFAULT 0,
    PRIMARY KEY (fight_id, fighter_id)
);

CREATE TABLE IF NOT EXISTS odds_rounds (
    fight_id            TEXT NOT NULL REFERENCES fights(fight_id),
    line_type           TEXT NOT NULL,  -- e.g., "over_under_1.5", "over_under_2.5", "goes_distance"
    over_odds           INTEGER,       -- American odds (e.g., -150, +120)
    under_odds          INTEGER,
    source              TEXT,
    scraped_at          TEXT,          -- ISO timestamp
    PRIMARY KEY (fight_id, line_type, source)
);

-- Head-to-head moneyline odds. Stored separately from odds_rounds because
-- the over/under semantics don't apply: a moneyline market has two
-- *fighter* sides, not two threshold sides. Orientation is canonical to
-- the fights row: fighter1_odds is the price on fights.fighter1_id and
-- fighter2_odds is the price on fights.fighter2_id (NOT the BFO row order).
-- Closing-line snapshots only — opening lines are not archived.
CREATE TABLE IF NOT EXISTS odds_moneyline (
    fight_id        TEXT NOT NULL REFERENCES fights(fight_id),
    fighter1_id     TEXT NOT NULL REFERENCES fighters(fighter_id),
    fighter2_id     TEXT NOT NULL REFERENCES fighters(fighter_id),
    fighter1_odds   INTEGER,
    fighter2_odds   INTEGER,
    source          TEXT,
    scraped_at      TEXT,
    PRIMARY KEY (fight_id, source)
);

CREATE TABLE IF NOT EXISTS fighter_styles (
    fighter_id      TEXT NOT NULL REFERENCES fighters(fighter_id),
    as_of_date      TEXT NOT NULL,    -- Styles computed using fights before this date
    cluster_id      INTEGER,
    cluster_label   TEXT,             -- Human-readable archetype name
    style_vector    TEXT,             -- JSON blob of normalized style stats
    cluster_probs   TEXT,             -- JSON blob of probabilities across all clusters
    PRIMARY KEY (fighter_id, as_of_date)
);

-- Indexes for common query patterns
CREATE INDEX IF NOT EXISTS idx_fights_event_date ON fights(event_date);
CREATE INDEX IF NOT EXISTS idx_fights_fighter1 ON fights(fighter1_id);
CREATE INDEX IF NOT EXISTS idx_fights_fighter2 ON fights(fighter2_id);
CREATE INDEX IF NOT EXISTS idx_fights_event ON fights(event_id);
CREATE INDEX IF NOT EXISTS idx_round_stats_fight ON round_stats(fight_id);
CREATE INDEX IF NOT EXISTS idx_round_stats_fighter ON round_stats(fighter_id);
CREATE INDEX IF NOT EXISTS idx_fight_stats_fighter ON fight_stats(fighter_id);
