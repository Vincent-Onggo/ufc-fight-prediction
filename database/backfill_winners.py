"""Backfill winner_id for all fights by re-scraping event pages.

Usage:
    python -m database.backfill_winners
"""

import sqlite3
import time

from database.db import get_connection
from scraper.ufcstats_scraper import scrape_event_fights
from scraper.utils import clean_text


def backfill_winners() -> None:
    conn = get_connection()

    # Get all events with URLs
    events = conn.execute(
        "SELECT event_id, url, date FROM events WHERE url IS NOT NULL ORDER BY date"
    ).fetchall()

    total_updated = 0
    total_events = len(events)

    for i, event in enumerate(events):
        event_url = event["url"]
        event_date = event["date"] or ""

        try:
            fights = scrape_event_fights(event_url, event_date)
        except Exception as e:
            print(f"[{i+1}/{total_events}] Error scraping {event_url}: {e}")
            continue

        updated = 0
        for fight in fights:
            if fight["winner_id"]:
                conn.execute(
                    "UPDATE fights SET winner_id = ? WHERE fight_id = ?",
                    (fight["winner_id"], fight["fight_id"]),
                )
                if conn.total_changes:
                    updated += 1

        conn.commit()
        total_updated += updated

        if (i + 1) % 50 == 0:
            print(f"[{i+1}/{total_events}] Processed... {total_updated} winners updated so far")

        # Rate limit
        time.sleep(0.3)

    # Summary
    null_count = conn.execute("SELECT COUNT(*) as c FROM fights WHERE winner_id IS NULL").fetchone()["c"]
    total_fights = conn.execute("SELECT COUNT(*) as c FROM fights").fetchone()["c"]
    print(f"\nDone. Updated {total_updated} fights.")
    print(f"Fights with winner: {total_fights - null_count}/{total_fights}")
    print(f"Fights without winner (draws/NC): {null_count}")

    conn.close()


if __name__ == "__main__":
    backfill_winners()
