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

    Optional ``snapshot_type`` (e.g., ``"open"`` / ``"close"``) is folded
    into ``source`` as ``f"{source}_{snapshot_type}"`` so that open+close
    snapshots land in separate PK rows (PK = fight_id, line_type, source).
    This lets a future scraper capture opening lines alongside today's
    closing lines without a schema change. Existing callers that omit
    snapshot_type get identical behavior.

    Returns the number of rows inserted.
    """
    inserted = 0
    for odds in odds_list:
        payload = dict(odds)
        snap = payload.pop("snapshot_type", None)
        if snap:
            payload["source"] = f"{payload.get('source') or 'unknown'}_{snap}"
        conn.execute(
            """INSERT OR REPLACE INTO odds_rounds
               (fight_id, line_type, over_odds, under_odds, source, scraped_at)
               VALUES (:fight_id, :line_type, :over_odds, :under_odds,
                       :source, datetime('now'))""",
            payload,
        )
        inserted += 1
    return inserted


def upsert_moneyline_odds(
    conn: sqlite3.Connection, odds_list: list[dict[str, Any]]
) -> int:
    """Bulk insert or replace head-to-head moneyline odds.

    Each dict must have: fight_id, fighter1_id, fighter2_id, fighter1_odds,
    fighter2_odds, source. Orientation is canonical to fights.fighter1_id /
    fighter2_id — the caller must align BFO row order to DB fighter order
    before calling.

    Optional ``snapshot_type`` (``"open"`` / ``"close"``) is folded into
    ``source`` as ``f"{source}_{snapshot_type}"`` so that open and close
    snapshots co-exist in separate PK rows. The PK is (fight_id, source),
    so a daily fight-week scraper writing ``snapshot_type='open'`` and
    a fight-day scraper writing ``snapshot_type='close'`` will not
    collide.

    Returns the number of rows written.
    """
    inserted = 0
    for odds in odds_list:
        payload = dict(odds)
        snap = payload.pop("snapshot_type", None)
        if snap:
            payload["source"] = f"{payload.get('source') or 'unknown'}_{snap}"
        conn.execute(
            """INSERT OR REPLACE INTO odds_moneyline
               (fight_id, fighter1_id, fighter2_id, fighter1_odds,
                fighter2_odds, source, scraped_at)
               VALUES (:fight_id, :fighter1_id, :fighter2_id,
                       :fighter1_odds, :fighter2_odds, :source,
                       datetime('now'))""",
            payload,
        )
        inserted += 1
    return inserted


def get_moneyline_open_close(
    conn: sqlite3.Connection,
) -> dict[str, dict[str, Any]]:
    """Return fight_id → {open: {...}, close: {...}} when both snapshots exist.

    The plain ``get_moneyline_odds_map`` mixes opens and closes (it just
    iterates rows). This helper teases them apart by inspecting the
    `source` suffix written by ``snapshot_type``. Useful for future
    line-movement features (opening implied prob vs closing).

    Rows whose source has neither suffix are treated as ``close`` (the
    historical default — pre-snapshot scraper).
    """
    from predict.kelly import no_vig_probabilities

    rows = conn.execute(
        """SELECT fight_id, fighter1_id, fighter2_id,
                  fighter1_odds, fighter2_odds, source, scraped_at
             FROM odds_moneyline"""
    ).fetchall()
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        r = dict(r)
        if r["fighter1_odds"] is None or r["fighter2_odds"] is None:
            continue
        src = (r["source"] or "").lower()
        if src.endswith("_open"):
            kind = "open"
        elif src.endswith("_t24h"):
            kind = "t24h"
        elif src.endswith("_close"):
            kind = "close"
        else:
            kind = "close"  # pre-snapshot historical rows
        p1, p2 = no_vig_probabilities(r["fighter1_odds"], r["fighter2_odds"])
        rec = {
            "fighter1_id": r["fighter1_id"],
            "fighter2_id": r["fighter2_id"],
            "fighter1_odds": r["fighter1_odds"],
            "fighter2_odds": r["fighter2_odds"],
            "p1_no_vig": p1, "p2_no_vig": p2,
            "scraped_at": r.get("scraped_at"),
            "source": r.get("source"),
        }
        out.setdefault(r["fight_id"], {})[kind] = rec
    return out


def get_moneyline_odds_map(
    conn: sqlite3.Connection,
) -> dict[str, dict[str, Any]]:
    """Build fight_id -> moneyline dict for fast lookup in backtests.

    Returns dict mapping fight_id to ``{fighter1_id, fighter2_id,
    fighter1_odds, fighter2_odds, p1_no_vig, p2_no_vig}``. ``p1_no_vig``
    is the de-vigged probability that fighter1 wins; same for p2. Skips
    fights where either side is missing (can't de-vig a one-sided market).
    """
    from predict.kelly import no_vig_probabilities

    rows = conn.execute(
        """SELECT fight_id, fighter1_id, fighter2_id,
                  fighter1_odds, fighter2_odds, source
             FROM odds_moneyline"""
    ).fetchall()
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        r = dict(r)
        f1o = r["fighter1_odds"]
        f2o = r["fighter2_odds"]
        if f1o is None or f2o is None:
            continue
        # `no_vig_probabilities(over, under)` is symmetric — pass in
        # fighter1_odds as the "over" leg and fighter2_odds as the "under"
        # leg. The math is the same: normalize raw implied probs to sum
        # to 1.
        p1_nv, p2_nv = no_vig_probabilities(f1o, f2o)
        out[r["fight_id"]] = {
            "fighter1_id": r["fighter1_id"],
            "fighter2_id": r["fighter2_id"],
            "fighter1_odds": f1o,
            "fighter2_odds": f2o,
            "p1_no_vig": p1_nv,
            "p2_no_vig": p2_nv,
            "source": r["source"],
        }
    return out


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

    Returns dict mapping fight_id to
    ``{over_odds, under_odds, over_implied, under_implied}``
    where the ``_implied`` values are **de-vigged** (sum to 1.0).
    """
    from predict.kelly import implied_probability, no_vig_probabilities

    rows = get_all_odds(conn, line_type)
    odds_map = {}
    for r in rows:
        r = dict(r)
        over_odds = r["over_odds"]
        under_odds = r["under_odds"]
        if over_odds and under_odds:
            over_imp, under_imp = no_vig_probabilities(over_odds, under_odds)
        else:
            # Fallback when only one side is known — raw implied, no devig possible.
            over_imp = implied_probability(over_odds) if over_odds else None
            under_imp = implied_probability(under_odds) if under_odds else None
        odds_map[r["fight_id"]] = {
            "over_odds": over_odds,
            "under_odds": under_odds,
            "over_implied": over_imp,
            "under_implied": under_imp,
        }
    return odds_map


def get_referee_stats_before(
    conn: sqlite3.Connection,
    referee_id: int,
    before_date: str,
    weight_class: str | None = None,
) -> dict[str, Any]:
    """Compute referee aggregate stats from fights before a given date.

    Excludes NC/DQ/Overturned — those outcomes skew avg duration and
    decision rate in ways that aren't predictive of future fights.

    Returns both agnostic and per-weight-class rates. The weight-class
    decision rate falls back to the agnostic rate when the ref has fewer
    than 5 fights at that weight class.
    """
    # Actual method strings in this DB are 'U-DEC', 'S-DEC', 'M-DEC'; the
    # previous LIKE '%Decision%' never matched, so decision_rate was
    # structurally zero. Same logic applies to KO/TKO matching: stored as
    # 'KO/TKO', so LIKE '%KO%' still works — kept as-is.
    row = conn.execute(
        """SELECT
               COUNT(*) as total_fights,
               AVG(total_time_seconds) as avg_duration,
               SUM(CASE WHEN finish_round = 1 AND method LIKE '%KO%' THEN 1 ELSE 0 END) * 1.0
                   / NULLIF(COUNT(*), 0) as early_stoppage_rate,
               SUM(CASE WHEN finish_round >= 3 AND method LIKE '%KO%' THEN 1 ELSE 0 END) * 1.0
                   / NULLIF(COUNT(*), 0) as late_stoppage_rate,
               SUM(CASE WHEN method IN ('U-DEC','S-DEC','M-DEC') THEN 1 ELSE 0 END) * 1.0
                   / NULLIF(COUNT(*), 0) as decision_rate
           FROM fights
           WHERE referee_id = ? AND event_date < ?
             AND COALESCE(method,'') NOT IN ('Overturned','CNC','DQ','NC')""",
        (referee_id, before_date),
    ).fetchone()
    out = dict(row) if row else {}

    # Weight-class-specific decision rate. Falls back to the agnostic rate
    # when n < 5 at that class — otherwise tiny samples inject noise.
    out["decision_rate_wc"] = out.get("decision_rate")
    if weight_class:
        wc_row = conn.execute(
            """SELECT
                   COUNT(*) as n,
                   SUM(CASE WHEN method IN ('U-DEC','S-DEC','M-DEC') THEN 1 ELSE 0 END) * 1.0
                       / NULLIF(COUNT(*), 0) as decision_rate
               FROM fights
               WHERE referee_id = ? AND event_date < ?
                 AND weight_class = ?
                 AND COALESCE(method,'') NOT IN ('Overturned','CNC','DQ','NC')""",
            (referee_id, before_date, weight_class),
        ).fetchone()
        if wc_row and wc_row["n"] and wc_row["n"] >= 5:
            out["decision_rate_wc"] = wc_row["decision_rate"]
    return out
