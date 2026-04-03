"""Database connection and helper functions for the UFC model."""

import os
import sqlite3
from typing import Any, Optional

import config


def get_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """Get a SQLite connection with row factory enabled."""
    path = db_path or config.DB_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db(conn: Optional[sqlite3.Connection] = None) -> None:
    """Initialize the database schema."""
    should_close = False
    if conn is None:
        conn = get_connection()
        should_close = True

    schema_path = os.path.join(os.path.dirname(__file__), "schema.sql")
    with open(schema_path) as f:
        conn.executescript(f.read())
    conn.commit()

    if should_close:
        conn.close()


def upsert_event(conn: sqlite3.Connection, event: dict[str, Any]) -> None:
    """Insert or replace an event."""
    conn.execute(
        """INSERT OR REPLACE INTO events (event_id, name, date, location, url)
           VALUES (:event_id, :name, :date, :location, :url)""",
        event,
    )


def upsert_fighter(conn: sqlite3.Connection, fighter: dict[str, Any]) -> None:
    """Insert or replace a fighter."""
    conn.execute(
        """INSERT OR REPLACE INTO fighters
           (fighter_id, name, nickname, height_inches, reach_inches, stance, dob, url)
           VALUES (:fighter_id, :name, :nickname, :height_inches, :reach_inches,
                   :stance, :dob, :url)""",
        fighter,
    )


def upsert_referee(conn: sqlite3.Connection, name: str) -> int:
    """Insert a referee if not exists, return referee_id."""
    conn.execute(
        "INSERT OR IGNORE INTO referees (name) VALUES (?)", (name,)
    )
    row = conn.execute(
        "SELECT referee_id FROM referees WHERE name = ?", (name,)
    ).fetchone()
    return row["referee_id"]


def upsert_fight(conn: sqlite3.Connection, fight: dict[str, Any]) -> None:
    """Insert or replace a fight."""
    conn.execute(
        """INSERT OR REPLACE INTO fights
           (fight_id, event_id, fighter1_id, fighter2_id, winner_id,
            weight_class, scheduled_rounds, result, method, method_detail,
            finish_round, finish_time, finish_time_seconds, total_time_seconds,
            is_title_fight, is_main_event, card_position, referee_id, event_date, url)
           VALUES (:fight_id, :event_id, :fighter1_id, :fighter2_id, :winner_id,
                   :weight_class, :scheduled_rounds, :result, :method, :method_detail,
                   :finish_round, :finish_time, :finish_time_seconds, :total_time_seconds,
                   :is_title_fight, :is_main_event, :card_position, :referee_id,
                   :event_date, :url)""",
        fight,
    )


def upsert_round_stats(conn: sqlite3.Connection, stats: dict[str, Any]) -> None:
    """Insert or replace round stats for a fighter in a fight."""
    conn.execute(
        """INSERT OR REPLACE INTO round_stats
           (fight_id, fighter_id, round_num, knockdowns,
            sig_strikes_landed, sig_strikes_attempted,
            total_strikes_landed, total_strikes_attempted,
            takedowns_landed, takedowns_attempted,
            submission_attempts, reversals, control_time_seconds,
            head_strikes_landed, head_strikes_attempted,
            body_strikes_landed, body_strikes_attempted,
            leg_strikes_landed, leg_strikes_attempted,
            distance_strikes_landed, distance_strikes_attempted,
            clinch_strikes_landed, clinch_strikes_attempted,
            ground_strikes_landed, ground_strikes_attempted)
           VALUES (:fight_id, :fighter_id, :round_num, :knockdowns,
                   :sig_strikes_landed, :sig_strikes_attempted,
                   :total_strikes_landed, :total_strikes_attempted,
                   :takedowns_landed, :takedowns_attempted,
                   :submission_attempts, :reversals, :control_time_seconds,
                   :head_strikes_landed, :head_strikes_attempted,
                   :body_strikes_landed, :body_strikes_attempted,
                   :leg_strikes_landed, :leg_strikes_attempted,
                   :distance_strikes_landed, :distance_strikes_attempted,
                   :clinch_strikes_landed, :clinch_strikes_attempted,
                   :ground_strikes_landed, :ground_strikes_attempted)""",
        stats,
    )


def upsert_fight_stats(conn: sqlite3.Connection, stats: dict[str, Any]) -> None:
    """Insert or replace total fight stats for a fighter in a fight."""
    conn.execute(
        """INSERT OR REPLACE INTO fight_stats
           (fight_id, fighter_id, knockdowns,
            sig_strikes_landed, sig_strikes_attempted, sig_strike_pct,
            total_strikes_landed, total_strikes_attempted,
            takedowns_landed, takedowns_attempted, takedown_pct,
            submission_attempts, reversals, control_time_seconds,
            head_strikes_landed, head_strikes_attempted,
            body_strikes_landed, body_strikes_attempted,
            leg_strikes_landed, leg_strikes_attempted,
            distance_strikes_landed, distance_strikes_attempted,
            clinch_strikes_landed, clinch_strikes_attempted,
            ground_strikes_landed, ground_strikes_attempted)
           VALUES (:fight_id, :fighter_id, :knockdowns,
                   :sig_strikes_landed, :sig_strikes_attempted, :sig_strike_pct,
                   :total_strikes_landed, :total_strikes_attempted,
                   :takedowns_landed, :takedowns_attempted, :takedown_pct,
                   :submission_attempts, :reversals, :control_time_seconds,
                   :head_strikes_landed, :head_strikes_attempted,
                   :body_strikes_landed, :body_strikes_attempted,
                   :leg_strikes_landed, :leg_strikes_attempted,
                   :distance_strikes_landed, :distance_strikes_attempted,
                   :clinch_strikes_landed, :clinch_strikes_attempted,
                   :ground_strikes_landed, :ground_strikes_attempted)""",
        stats,
    )


def get_latest_event_date(conn: sqlite3.Connection) -> Optional[str]:
    """Get the date of the most recent event in the database."""
    row = conn.execute("SELECT MAX(date) as max_date FROM events").fetchone()
    return row["max_date"] if row else None


def get_fighter_fights_before(
    conn: sqlite3.Connection, fighter_id: str, before_date: str
) -> list[sqlite3.Row]:
    """Get all fights for a fighter before a given date."""
    return conn.execute(
        """SELECT * FROM fights
           WHERE (fighter1_id = ? OR fighter2_id = ?)
             AND event_date < ?
           ORDER BY event_date DESC""",
        (fighter_id, fighter_id, before_date),
    ).fetchall()


def get_fighter_round_stats_before(
    conn: sqlite3.Connection, fighter_id: str, before_date: str
) -> list[sqlite3.Row]:
    """Get all round stats for a fighter from fights before a given date."""
    return conn.execute(
        """SELECT rs.* FROM round_stats rs
           JOIN fights f ON rs.fight_id = f.fight_id
           WHERE rs.fighter_id = ?
             AND f.event_date < ?
           ORDER BY f.event_date DESC, rs.round_num ASC""",
        (fighter_id, before_date),
    ).fetchall()


def get_all_fights(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Get all fights ordered by date."""
    return conn.execute(
        "SELECT * FROM fights ORDER BY event_date ASC"
    ).fetchall()


def upsert_odds(conn: sqlite3.Connection, odds_list: list[dict[str, Any]]) -> int:
    """Bulk insert or replace odds records.

    Each dict should have: fight_id, line_type, over_odds, under_odds, source.
    Returns the number of rows inserted.
    """
    inserted = 0
    for odds in odds_list:
        conn.execute(
            """INSERT OR REPLACE INTO odds_rounds
               (fight_id, line_type, over_odds, under_odds, source, scraped_at)
               VALUES (:fight_id, :line_type, :over_odds, :under_odds,
                       :source, datetime('now'))""",
            odds,
        )
        inserted += 1
    return inserted


def get_odds_for_fight(
    conn: sqlite3.Connection, fight_id: str, line_type: str
) -> Optional[sqlite3.Row]:
    """Get odds for a specific fight and line type. Returns None if not found."""
    return conn.execute(
        """SELECT * FROM odds_rounds
           WHERE fight_id = ? AND line_type = ?
           LIMIT 1""",
        (fight_id, line_type),
    ).fetchone()


def get_all_odds(
    conn: sqlite3.Connection, line_type: Optional[str] = None
) -> list[sqlite3.Row]:
    """Get all odds, optionally filtered by line type.

    Returns rows joined with fight event_date for backtest ordering.
    """
    if line_type:
        return conn.execute(
            """SELECT f.fight_id, f.event_date, o.line_type,
                      o.over_odds, o.under_odds, o.source
               FROM fights f
               JOIN odds_rounds o ON f.fight_id = o.fight_id
               WHERE o.line_type = ?
               ORDER BY f.event_date ASC""",
            (line_type,),
        ).fetchall()
    return conn.execute(
        """SELECT f.fight_id, f.event_date, o.line_type,
                  o.over_odds, o.under_odds, o.source
           FROM fights f
           JOIN odds_rounds o ON f.fight_id = o.fight_id
           ORDER BY f.event_date ASC""",
    ).fetchall()


def get_odds_map(
    conn: sqlite3.Connection, line_type: str
) -> dict[str, dict[str, Any]]:
    """Build a fight_id -> odds dict for fast lookup in backtests.

    Returns dict mapping fight_id to {over_odds, under_odds, over_implied, under_implied}.
    """
    from predict.kelly import implied_probability

    rows = get_all_odds(conn, line_type)
    odds_map = {}
    for r in rows:
        r = dict(r)
        over_imp = implied_probability(r["over_odds"]) if r["over_odds"] else None
        under_imp = implied_probability(r["under_odds"]) if r["under_odds"] else None
        odds_map[r["fight_id"]] = {
            "over_odds": r["over_odds"],
            "under_odds": r["under_odds"],
            "over_implied": over_imp,
            "under_implied": under_imp,
        }
    return odds_map


def get_referee_stats_before(
    conn: sqlite3.Connection, referee_id: int, before_date: str
) -> dict[str, Any]:
    """Compute referee aggregate stats from fights before a given date."""
    row = conn.execute(
        """SELECT
               COUNT(*) as total_fights,
               AVG(total_time_seconds) as avg_duration,
               SUM(CASE WHEN finish_round = 1 AND method LIKE '%KO%' THEN 1 ELSE 0 END) * 1.0
                   / NULLIF(COUNT(*), 0) as early_stoppage_rate,
               SUM(CASE WHEN method LIKE '%Decision%' THEN 1 ELSE 0 END) * 1.0
                   / NULLIF(COUNT(*), 0) as decision_rate
           FROM fights
           WHERE referee_id = ? AND event_date < ?""",
        (referee_id, before_date),
    ).fetchone()
    return dict(row) if row else {}
