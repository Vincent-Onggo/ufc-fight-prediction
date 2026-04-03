"""Seed the database by scraping UFCStats.com.

Usage:
    python -m database.seed              # Full scrape
    python -m database.seed --incremental  # Only new events
    python -m database.seed --limit 5      # Scrape only 5 events (for testing)
"""

import argparse
import sys
import traceback
from typing import Optional

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, MofNCompleteColumn

from database.db import (
    get_connection,
    init_db,
    upsert_event,
    upsert_fight,
    upsert_fight_stats,
    upsert_fighter,
    upsert_referee,
    upsert_round_stats,
    get_latest_event_date,
)
from scraper.ufcstats_scraper import (
    scrape_all_events,
    scrape_event_fights,
    scrape_fight_details,
    scrape_fighter_details,
)

console = Console()


def seed_database(incremental: bool = False, limit: Optional[int] = None) -> None:
    """Main entry point to scrape and seed the database."""
    conn = get_connection()
    init_db(conn)

    # --- Step 1: Scrape event list ---
    console.print("[bold blue]Step 1/4:[/] Scraping event list...")
    events = scrape_all_events()
    console.print(f"  Found {len(events)} events")

    if incremental:
        latest_date = get_latest_event_date(conn)
        if latest_date:
            events = [e for e in events if e["date"] > latest_date]
            console.print(f"  Incremental mode: {len(events)} new events since {latest_date}")

    if limit:
        events = events[:limit]
        console.print(f"  Limited to {limit} events")

    if not events:
        console.print("[green]No new events to scrape. Database is up to date.")
        conn.close()
        return

    # Insert events
    for event in events:
        upsert_event(conn, event)
    conn.commit()

    # --- Step 2: Scrape fights for each event ---
    console.print(f"\n[bold blue]Step 2/4:[/] Scraping fights from {len(events)} events...")
    all_fights = []
    fighter_urls: dict[str, str] = {}  # fighter_id -> url
    errors: list[str] = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Events", total=len(events))
        for event in events:
            try:
                fights = scrape_event_fights(event["url"], event["date"])
                for fight in fights:
                    fight["event_id"] = event["event_id"]

                    # Collect fighter URLs for later
                    fighter_urls[fight["fighter1_id"]] = fight.pop("fighter1_url")
                    fighter_urls[fight["fighter2_id"]] = fight.pop("fighter2_url")
                    fight.pop("fighter1_name", None)
                    fight.pop("fighter2_name", None)

                all_fights.extend(fights)
            except Exception as e:
                errors.append(f"Event {event['name']}: {e}")
            progress.update(task, advance=1)

    console.print(f"  Found {len(all_fights)} fights, {len(fighter_urls)} unique fighters")
    if errors:
        console.print(f"  [yellow]{len(errors)} errors during event scraping[/]")

    # --- Step 3: Scrape fighter details ---
    console.print(f"\n[bold blue]Step 3/4:[/] Scraping fighter details...")

    # Check which fighters we already have
    existing_fighters = set()
    for row in conn.execute("SELECT fighter_id FROM fighters").fetchall():
        existing_fighters.add(row["fighter_id"])

    new_fighter_urls = {
        fid: url for fid, url in fighter_urls.items() if fid not in existing_fighters
    }
    console.print(f"  {len(new_fighter_urls)} new fighters to scrape ({len(existing_fighters)} already in DB)")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Fighters", total=len(new_fighter_urls))
        for fighter_id, fighter_url in new_fighter_urls.items():
            try:
                fighter_info = scrape_fighter_details(fighter_url)
                upsert_fighter(conn, fighter_info)
            except Exception as e:
                # Insert minimal fighter record so FK constraints don't fail
                upsert_fighter(conn, {
                    "fighter_id": fighter_id,
                    "name": fighter_id,
                    "nickname": None,
                    "height_inches": None,
                    "reach_inches": None,
                    "stance": None,
                    "dob": None,
                    "url": fighter_url,
                })
                errors.append(f"Fighter {fighter_id}: {e}")
            progress.update(task, advance=1)

            # Commit periodically
            if progress.tasks[task].completed % 50 == 0:
                conn.commit()

    conn.commit()

    # --- Step 4: Scrape fight details (round stats + referee) ---
    console.print(f"\n[bold blue]Step 4/4:[/] Scraping fight details (round stats)...")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Fight details", total=len(all_fights))
        for fight in all_fights:
            try:
                details = scrape_fight_details(fight["url"])

                # Referee
                referee_id = None
                if details["referee"]:
                    referee_id = upsert_referee(conn, details["referee"])
                fight["referee_id"] = referee_id
                fight["method_detail"] = details.get("method_detail")
                fight["result"] = _infer_result(fight["method"])

                # Update scheduled rounds from fight detail page (authoritative)
                if details.get("scheduled_rounds"):
                    fight["scheduled_rounds"] = details["scheduled_rounds"]

                upsert_fight(conn, fight)

                # Fight totals
                f1_id = fight["fighter1_id"]
                f2_id = fight["fighter2_id"]
                for idx, total_stats in enumerate(details.get("totals", [])):
                    fighter_id = f1_id if idx == 0 else f2_id
                    total_stats["fight_id"] = fight["fight_id"]
                    total_stats["fighter_id"] = fighter_id
                    # Fill missing keys with defaults
                    _fill_stat_defaults(total_stats)
                    upsert_fight_stats(conn, total_stats)

                # Per-round stats
                for round_stat in details.get("rounds", []):
                    fighter_id = f1_id if round_stat["fighter_idx"] == 0 else f2_id
                    round_stat["fight_id"] = fight["fight_id"]
                    round_stat["fighter_id"] = fighter_id
                    round_stat.pop("fighter_idx", None)
                    _fill_stat_defaults(round_stat)
                    upsert_round_stats(conn, round_stat)

            except Exception as e:
                # Still insert the fight even if details fail
                fight.setdefault("referee_id", None)
                fight.setdefault("method_detail", None)
                fight["result"] = _infer_result(fight.get("method", ""))
                try:
                    upsert_fight(conn, fight)
                except Exception:
                    pass
                errors.append(f"Fight detail {fight['fight_id']}: {e}")
            progress.update(task, advance=1)

            # Commit periodically
            if progress.tasks[task].completed % 20 == 0:
                conn.commit()

    conn.commit()
    conn.close()

    # --- Summary ---
    console.print(f"\n[bold green]Seeding complete![/]")
    console.print(f"  Events: {len(events)}")
    console.print(f"  Fights: {len(all_fights)}")
    console.print(f"  Fighters: {len(fighter_urls)}")
    if errors:
        console.print(f"  [yellow]Errors: {len(errors)}[/]")
        for err in errors[:10]:
            console.print(f"    [dim]{err}[/]")
        if len(errors) > 10:
            console.print(f"    [dim]... and {len(errors) - 10} more[/]")


def _infer_result(method: str) -> str:
    """Infer result type from method string."""
    method = (method or "").lower()
    if "decision" in method:
        return "Decision"
    elif "ko" in method or "tko" in method:
        return "KO/TKO"
    elif "sub" in method:
        return "Submission"
    elif "draw" in method:
        return "Draw"
    elif "nc" in method or "no contest" in method:
        return "NC"
    elif "dq" in method or "disqualification" in method:
        return "DQ"
    return method


def _fill_stat_defaults(stats: dict) -> None:
    """Fill missing stat keys with zeros."""
    int_keys = [
        "knockdowns", "sig_strikes_landed", "sig_strikes_attempted",
        "total_strikes_landed", "total_strikes_attempted",
        "takedowns_landed", "takedowns_attempted",
        "submission_attempts", "reversals", "control_time_seconds",
        "head_strikes_landed", "head_strikes_attempted",
        "body_strikes_landed", "body_strikes_attempted",
        "leg_strikes_landed", "leg_strikes_attempted",
        "distance_strikes_landed", "distance_strikes_attempted",
        "clinch_strikes_landed", "clinch_strikes_attempted",
        "ground_strikes_landed", "ground_strikes_attempted",
    ]
    for key in int_keys:
        stats.setdefault(key, 0)

    # Optional float keys
    stats.setdefault("sig_strike_pct", None)
    stats.setdefault("takedown_pct", None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seed UFC database from UFCStats.com")
    parser.add_argument("--incremental", action="store_true", help="Only scrape new events")
    parser.add_argument("--limit", type=int, help="Limit number of events to scrape")
    args = parser.parse_args()

    try:
        seed_database(incremental=args.incremental, limit=args.limit)
    except KeyboardInterrupt:
        console.print("\n[red]Interrupted by user[/]")
        sys.exit(1)
    except Exception:
        console.print_exception()
        sys.exit(1)
