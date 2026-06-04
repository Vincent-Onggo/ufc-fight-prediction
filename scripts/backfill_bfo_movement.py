"""Backfill historical opener / T-24h / close moneyline odds from BFO.

Walks the cached BFO event-URL map, scrapes matchup IDs from each event
page, fetches the line-movement timeseries per matchup, and persists
three snapshot rows per fight to ``odds_moneyline`` using the
``snapshot_type`` source-suffix convention already supported by
``upsert_moneyline_odds``.

Resumable: skips events that already have all three snapshot suffixes
populated for at least one of their fights.

Usage:
    python -m scripts.backfill_bfo_movement                       # full
    python -m scripts.backfill_bfo_movement --start-date 2024-01-01
    python -m scripts.backfill_bfo_movement --max-events 20       # smoke
    python -m scripts.backfill_bfo_movement --dry-run             # no DB writes
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)

import config
from database.db import get_connection, upsert_moneyline_odds
from scraper.bfo_movement import (
    extract_matchup_ids,
    fetch_matchup_history,
)
from scraper.scrape_bfo_odds import (
    _match_moneyline_to_fights,  # name-match logic, reused
)

console = Console()
BFO_CACHE_DIR = Path("data/bfo_cache")
EVENT_URL_CACHE = BFO_CACHE_DIR / "event_urls.json"
PROGRESS_LOG = BFO_CACHE_DIR / "movement_progress.json"


def _decimal_to_american(d: float) -> int:
    """Convert decimal odds to American."""
    if d >= 2.0:
        return int(round((d - 1) * 100))
    return int(round(-100 / (d - 1)))


def _load_progress() -> dict[str, Any]:
    if PROGRESS_LOG.exists():
        try:
            return json.loads(PROGRESS_LOG.read_text())
        except json.JSONDecodeError:
            pass
    return {"completed_event_ids": [], "stats": {}}


def _save_progress(p: dict[str, Any]) -> None:
    PROGRESS_LOG.parent.mkdir(parents=True, exist_ok=True)
    PROGRESS_LOG.write_text(json.dumps(p, indent=2))


def _persist_snapshots(
    conn,
    matched_open: list[dict],
    matched_t24h: list[dict],
    matched_close: list[dict],
    dry_run: bool,
) -> int:
    """Write opener / T-24h / close rows. Returns total rows written."""
    n = 0
    for rows, suffix in (
        (matched_open, "open"),
        (matched_t24h, "t24h"),
        (matched_close, "close"),
    ):
        if not rows:
            continue
        if dry_run:
            n += len(rows)
            continue
        payloads = [
            {**r, "source": "bestfightodds", "snapshot_type": suffix}
            for r in rows
        ]
        upsert_moneyline_odds(conn, payloads)
        conn.commit()
        n += len(payloads)
    return n


def backfill(
    start_date: str = "2018-01-01",
    max_events: int | None = None,
    dry_run: bool = False,
    delay_event: float = 3.0,
    delay_api: float = 2.0,
    skip_completed: bool = True,
) -> dict[str, int]:
    if not EVENT_URL_CACHE.exists():
        console.print(
            f"[red]No event URL cache at {EVENT_URL_CACHE}. "
            "Run scrape_bfo_odds discovery first.[/]"
        )
        return {}

    event_urls: dict[str, str] = json.loads(EVENT_URL_CACHE.read_text())
    progress_state = _load_progress()
    done_ids = set(progress_state.get("completed_event_ids", []))

    conn = get_connection()
    try:
        ev_rows = conn.execute(
            "SELECT event_id, name, date FROM events "
            "WHERE date >= ? ORDER BY date DESC",
            (start_date,),
        ).fetchall()
        events = [dict(e) for e in ev_rows if e["event_id"] in event_urls]

        fighter_rows = conn.execute(
            "SELECT fighter_id, name FROM fighters"
        ).fetchall()
        db_fighters = {r["fighter_id"]: r["name"] for r in fighter_rows}

        if skip_completed:
            events = [e for e in events if e["event_id"] not in done_ids]
        if max_events:
            events = events[:max_events]

        console.print(
            f"Backfilling {len(events)} events "
            f"(skipping {len(done_ids)} already done)."
        )

        sess = requests.Session()
        stats = {
            "events": 0, "matchups": 0, "histories": 0,
            "rows_written": 0, "skipped_no_matchup": 0,
            "failed_history": 0, "match_failed": 0,
        }

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=console,
        ) as prog:
            task = prog.add_task("events", total=len(events))

            for ev in events:
                event_url = event_urls[ev["event_id"]]
                db_fights = [
                    dict(r) for r in conn.execute(
                        "SELECT * FROM fights WHERE event_id = ?",
                        (ev["event_id"],),
                    ).fetchall()
                ]
                if not db_fights:
                    prog.update(task, advance=1)
                    continue

                matchups = extract_matchup_ids(
                    event_url, delay=delay_event, session=sess
                )
                if not matchups:
                    stats["skipped_no_matchup"] += 1
                    prog.update(task, advance=1)
                    continue

                # Per-snapshot moneyline lists, in BFO orientation.
                ml_open: list[dict] = []
                ml_t24h: list[dict] = []
                ml_close: list[dict] = []

                for m in matchups:
                    hist = fetch_matchup_history(
                        m["matchup_id"],
                        referer=event_url,
                        delay=delay_api,
                        session=sess,
                    )
                    if hist is None:
                        stats["failed_history"] += 1
                        continue
                    f1, f2 = hist["f1"], hist["f2"]
                    base = {
                        "fighter1_name": m["fighter1_name"],
                        "fighter2_name": m["fighter2_name"],
                    }
                    ml_open.append({
                        **base,
                        "fighter1_odds": _decimal_to_american(f1["open_decimal"]),
                        "fighter2_odds": _decimal_to_american(f2["open_decimal"]),
                    })
                    ml_t24h.append({
                        **base,
                        "fighter1_odds": _decimal_to_american(f1["t24h_decimal"]),
                        "fighter2_odds": _decimal_to_american(f2["t24h_decimal"]),
                    })
                    ml_close.append({
                        **base,
                        "fighter1_odds": _decimal_to_american(f1["close_decimal"]),
                        "fighter2_odds": _decimal_to_american(f2["close_decimal"]),
                    })
                    stats["histories"] += 1

                stats["matchups"] += len(matchups)

                # Map BFO names → DB fight orientation. Same fuzzy matcher
                # the existing scraper uses; reused for consistency.
                matched_open = _match_moneyline_to_fights(
                    ml_open, db_fights, db_fighters
                )
                matched_t24h = _match_moneyline_to_fights(
                    ml_t24h, db_fights, db_fighters
                )
                matched_close = _match_moneyline_to_fights(
                    ml_close, db_fights, db_fighters
                )

                stats["match_failed"] += (
                    len(ml_open) - len(matched_open)
                )

                stats["rows_written"] += _persist_snapshots(
                    conn, matched_open, matched_t24h, matched_close, dry_run
                )

                stats["events"] += 1
                done_ids.add(ev["event_id"])

                # Persist progress every event so killing the script is safe.
                progress_state["completed_event_ids"] = sorted(done_ids)
                progress_state["stats"] = stats
                _save_progress(progress_state)
                prog.update(task, advance=1)

        return stats
    finally:
        conn.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start-date", default="2018-01-01")
    ap.add_argument("--max-events", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--delay-event", type=float, default=3.0)
    ap.add_argument("--delay-api", type=float, default=2.0)
    ap.add_argument(
        "--no-skip-completed", action="store_true",
        help="Re-scrape even events already in the progress log.",
    )
    args = ap.parse_args()

    stats = backfill(
        start_date=args.start_date,
        max_events=args.max_events,
        dry_run=args.dry_run,
        delay_event=args.delay_event,
        delay_api=args.delay_api,
        skip_completed=not args.no_skip_completed,
    )
    console.print(stats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
