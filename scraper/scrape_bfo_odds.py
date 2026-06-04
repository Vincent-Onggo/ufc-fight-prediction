"""Bulk scraper for BestFightOdds.com historical over/under odds.

Discovery strategy: BFO uses unpredictable event slugs, so we discover
event URLs via fighter pages. Each fighter page lists their past events
with links. By fetching pages for fighters in our DB, we build a
mapping from BFO event URLs to our DB events by date proximity.

Usage:
    python -m scraper.scrape_bfo_odds
    python -m scraper.scrape_bfo_odds --start-date 2022-01-01
    python -m scraper.scrape_bfo_odds --dry-run
    python -m scraper.scrape_bfo_odds --generate-csv data/odds_template.csv
    python -m scraper.scrape_bfo_odds --discover-only
"""

import argparse
import csv
import json
import re
import time
from datetime import datetime, timedelta
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Optional

import requests
from bs4 import BeautifulSoup
from rich.console import Console
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    BarColumn,
    MofNCompleteColumn,
)

import config
from database.db import get_connection, upsert_odds, upsert_moneyline_odds

console = Console()

BFO_BASE_URL = "https://www.bestfightodds.com"
BFO_CACHE_DIR = Path("data/bfo_cache")


# ---------------------------------------------------------------------------
# Low-level HTTP
# ---------------------------------------------------------------------------

_last_request_time: float = 0.0


def _fetch(url: str, delay: float = 2.0) -> Optional[BeautifulSoup]:
    """Fetch a BFO page with rate-limiting. Returns None on failure."""
    global _last_request_time
    elapsed = time.time() - _last_request_time
    if elapsed < delay:
        time.sleep(delay - elapsed)

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
    }
    try:
        resp = requests.get(url, headers=headers, timeout=15)
        _last_request_time = time.time()
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return BeautifulSoup(resp.text, "lxml")
    except requests.RequestException:
        return None


def _clean(text: str) -> str:
    return " ".join(text.split()).strip()


# ---------------------------------------------------------------------------
# BFO Event Discovery via Fighter Pages
# ---------------------------------------------------------------------------


def _search_bfo_fighter(name: str) -> Optional[str]:
    """Search BFO for a fighter, return their profile URL or None."""
    query = name.replace(" ", "+")
    soup = _fetch(f"{BFO_BASE_URL}/search?query={query}", delay=2.0)
    if soup is None:
        return None

    # Find fighter links
    for link in soup.select("a[href*='/fighters/']"):
        link_name = _clean(link.get_text()).lower()
        search_name = name.lower()
        # Exact or close match
        if link_name == search_name or SequenceMatcher(None, link_name, search_name).ratio() > 0.85:
            href = link.get("href", "")
            return href if href.startswith("http") else BFO_BASE_URL + href
    return None


def _scrape_fighter_events(fighter_url: str) -> list[dict]:
    """Scrape a fighter's BFO page to get their event history.

    Returns list of {url, date_str, name} for each event.
    """
    soup = _fetch(fighter_url, delay=2.0)
    if soup is None:
        return []

    events = []
    # BFO fighter pages list events with links and dates
    for link in soup.select("a[href*='/events/']"):
        href = link.get("href", "")
        name = _clean(link.get_text())
        if not href or not name:
            continue
        full_url = href if href.startswith("http") else BFO_BASE_URL + href

        # Extract date from nearby text (BFO shows "Event Name - Jan 18th 2025")
        parent_text = _clean(link.parent.get_text()) if link.parent else ""
        date_str = _extract_date_from_text(parent_text)

        events.append({"url": full_url, "name": name, "date_str": date_str})

    # Deduplicate by URL
    seen = set()
    unique = []
    for e in events:
        if e["url"] not in seen:
            seen.add(e["url"])
            unique.append(e)
    return unique


def _extract_date_from_text(text: str) -> Optional[str]:
    """Extract a date string from BFO text like 'Dec 8th 2024'."""
    # Pattern: Month Day(st/nd/rd/th) Year
    match = re.search(
        r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\s+"
        r"(\d{1,2})(?:st|nd|rd|th)?\s*,?\s*(\d{4})",
        text,
    )
    if match:
        month_str, day, year = match.group(1), match.group(2), match.group(3)
        months = {
            "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
            "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
        }
        month = months.get(month_str[:3], 0)
        if month:
            return f"{year}-{month:02d}-{int(day):02d}"
    return None


def discover_events_via_fighters(
    db_events: list[dict],
    conn,
    max_fighters: int = 80,
    start_date: str = "2020-01-01",
) -> dict[str, str]:
    """Discover BFO event URLs by scraping fighter pages.

    Strategy:
    1. Pick fighters from un-covered events (one per event)
    2. Search BFO for each fighter → get fighter page URL
    3. Scrape fighter page → get list of event URLs + dates
    4. Match BFO events to DB events by date

    Returns: {db_event_id: bfo_event_url}
    """
    # Load existing cache
    cache = _load_event_cache()
    already_mapped = set(cache.keys())

    # Get events that need mapping
    unmapped_events = [
        e for e in db_events
        if e["event_id"] not in already_mapped and e["date"] >= start_date
    ]

    if not unmapped_events:
        console.print(f"All {len(cache)} events already cached")
        return cache

    console.print(f"{len(unmapped_events)} events need BFO URL discovery")

    # Pick one fighter per unmapped event
    fighters_to_search = []
    events_by_fighter = {}

    for event in unmapped_events:
        # Get a main-card fighter for this event (prefer main event fighters)
        fights = conn.execute(
            """SELECT f.fighter1_id, f.fighter2_id, fi1.name as f1_name, fi2.name as f2_name
               FROM fights f
               JOIN fighters fi1 ON f.fighter1_id = fi1.fighter_id
               JOIN fighters fi2 ON f.fighter2_id = fi2.fighter_id
               WHERE f.event_id = ?
               ORDER BY f.fight_id
               LIMIT 1""",
            (event["event_id"],),
        ).fetchone()

        if fights:
            # Use fighter1 name for search
            name = fights["f1_name"]
            if name not in events_by_fighter:
                fighters_to_search.append(name)
                events_by_fighter[name] = []
            events_by_fighter[name].append(event)

    # Limit number of searches
    fighters_to_search = fighters_to_search[:max_fighters]

    console.print(f"Searching BFO for {len(fighters_to_search)} fighters...")

    # Build date → event_id lookup for matching
    date_to_events = {}
    for e in db_events:
        date_to_events.setdefault(e["date"], []).append(e)

    new_matches = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Discovering events", total=len(fighters_to_search))

        for fighter_name in fighters_to_search:
            # Step 1: Search for fighter on BFO
            fighter_url = _search_bfo_fighter(fighter_name)
            if not fighter_url:
                progress.update(task, advance=1)
                continue

            # Step 2: Scrape fighter's event history
            bfo_events = _scrape_fighter_events(fighter_url)

            # Step 3: Match BFO events to DB events by date
            for bfo_ev in bfo_events:
                if not bfo_ev.get("date_str"):
                    continue

                # Only match UFC events (skip PFL, ONE, etc.)
                bfo_name = bfo_ev.get("name", "").lower()
                bfo_url = bfo_ev.get("url", "").lower()
                if "ufc" not in bfo_name and "/events/ufc" not in bfo_url:
                    continue

                # Find DB events within ±2 days of BFO date
                bfo_date = bfo_ev["date_str"]
                matched_db_events = _find_events_near_date(
                    bfo_date, date_to_events, tolerance_days=2
                )

                for db_ev in matched_db_events:
                    if db_ev["event_id"] not in cache:
                        cache[db_ev["event_id"]] = bfo_ev["url"]
                        new_matches += 1
                        progress.console.print(
                            f"  [green]Mapped:[/] {db_ev['name']} → {bfo_ev['url']}"
                        )

            progress.update(task, advance=1)

    # Save updated cache
    _save_event_cache(cache)
    console.print(f"\nDiscovery complete: {new_matches} new mappings, {len(cache)} total")
    return cache


def _find_events_near_date(
    date_str: str, date_to_events: dict, tolerance_days: int = 2
) -> list[dict]:
    """Find DB events within tolerance_days of the given date."""
    try:
        target = datetime.strptime(date_str, "%Y-%m-%d")
    except ValueError:
        return []

    results = []
    for delta in range(-tolerance_days, tolerance_days + 1):
        check_date = (target + timedelta(days=delta)).strftime("%Y-%m-%d")
        results.extend(date_to_events.get(check_date, []))
    return results


def _load_event_cache() -> dict[str, str]:
    """Load event_id → BFO URL cache."""
    cache_file = BFO_CACHE_DIR / "event_urls.json"
    if cache_file.exists():
        with open(cache_file) as f:
            return json.load(f)
    return {}


def _save_event_cache(cache: dict[str, str]) -> None:
    """Save event_id → BFO URL cache."""
    BFO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = BFO_CACHE_DIR / "event_urls.json"
    with open(cache_file, "w") as f:
        json.dump(cache, f, indent=2)


# ---------------------------------------------------------------------------
# Fight-level odds scraping (BFO event page)
# ---------------------------------------------------------------------------


def _scrape_event_odds(event_url: str) -> dict[str, list[dict[str, Any]]]:
    """Scrape over/under round props AND H2H moneylines from a BFO event page.

    BFO uses two parallel tables with matching row counts:
    - Table 0 (class: odds-table-responsive-header): labels (fighter names, prop names)
    - Table 1 (class: odds-table): odds values across sportsbook columns

    Rows match by index. Fighter rows have <a href="/fighters/..."> links and
    the matching odds row carries the fighter's H2H moneyline. Prop rows
    follow with text like "Over 1½ rounds" / "Under 1½ rounds" plus method
    props (KO/TKO, Submission, Decision) which we ignore here.

    Returns ``{"round_props": [...], "moneyline": [...]}``:
        round_props : {fighter1_name, fighter2_name, line_type, over_odds, under_odds}
        moneyline   : {fighter1_name, fighter2_name, fighter1_odds, fighter2_odds}
    Moneyline rows are emitted *once per fight* the moment we see fighter2's
    name (because both prices have been collected by then).
    """
    soup = _fetch(event_url, delay=3.0)
    if soup is None:
        console.print(f"[red]Failed to fetch {event_url}[/]")
        return {"round_props": [], "moneyline": []}

    tables = soup.select("table.odds-table")
    if len(tables) < 2:
        return {"round_props": [], "moneyline": []}

    label_table = tables[0]  # Fighter names + prop labels
    odds_table = tables[1]   # Odds values

    label_rows = label_table.select("tr")
    odds_rows = odds_table.select("tr")

    if len(label_rows) != len(odds_rows):
        console.print(f"[yellow]Row mismatch: {len(label_rows)} labels vs {len(odds_rows)} odds[/]")

    round_props: list[dict[str, Any]] = []
    moneyline: list[dict[str, Any]] = []
    current_f1 = None
    current_f2 = None
    current_f1_odds: int | None = None
    current_f2_odds: int | None = None
    pending_overs: dict[str, int] = {}

    def _commit_moneyline_if_ready() -> None:
        if (
            current_f1
            and current_f2
            and current_f1_odds is not None
            and current_f2_odds is not None
        ):
            moneyline.append({
                "fighter1_name": current_f1,
                "fighter2_name": current_f2,
                "fighter1_odds": current_f1_odds,
                "fighter2_odds": current_f2_odds,
            })

    for i in range(min(len(label_rows), len(odds_rows))):
        label_row = label_rows[i]
        odds_row = odds_rows[i]

        # Fighter name rows carry the H2H moneyline in the matching odds row.
        fighter_link = label_row.select_one("a[href*='/fighters/']")
        if fighter_link:
            name = _clean(fighter_link.get_text())
            if not name or len(name) <= 1:
                continue
            ml_odds = _extract_best_odds(odds_row)

            if current_f1 is None:
                current_f1 = name
                current_f1_odds = ml_odds
            elif current_f2 is None and name != current_f1:
                current_f2 = name
                current_f2_odds = ml_odds
                _commit_moneyline_if_ready()
            elif name != current_f1 and name != current_f2:
                # New fight — reset and start over with this fighter as f1.
                current_f1 = name
                current_f1_odds = ml_odds
                current_f2 = None
                current_f2_odds = None
                pending_overs = {}
            continue

        # Round-prop rows.
        label_text = _clean(label_row.get_text())
        over_match = re.match(r"^Over\s+(\d+)½\s+rounds?$", label_text, re.I)
        under_match = re.match(r"^Under\s+(\d+)½\s+rounds?$", label_text, re.I)

        if over_match:
            line_val = over_match.group(1) + ".5"
            odds_val = _extract_best_odds(odds_row)
            if odds_val is not None:
                pending_overs[line_val] = odds_val

        elif under_match and current_f1 and current_f2:
            line_val = under_match.group(1) + ".5"
            under_odds = _extract_best_odds(odds_row)
            if under_odds is not None and line_val in pending_overs:
                round_props.append({
                    "fighter1_name": current_f1,
                    "fighter2_name": current_f2,
                    "line_type": f"over_under_{line_val}",
                    "over_odds": pending_overs[line_val],
                    "under_odds": under_odds,
                })

    return {"round_props": round_props, "moneyline": moneyline}


# Back-compat shim — the old name returned only round props as a flat list.
def _scrape_event_round_props(event_url: str) -> list[dict[str, Any]]:
    return _scrape_event_odds(event_url)["round_props"]


def _extract_best_odds(odds_row) -> Optional[int]:
    """Extract the best (first available) American odds from an odds row.

    BFO shows multiple sportsbook columns. We take the first valid odds value,
    which is typically the consensus/best available line.
    """
    for cell in odds_row.select("td"):
        text = _clean(cell.get_text())
        text = re.sub(r"[▲▼↑↓]", "", text).strip()
        if not text or text == "n/a":
            continue
        # Match American odds: +150, -200, etc.
        match = re.match(r"^([+-]?\d+)$", text)
        if match:
            val = int(match.group(1))
            if abs(val) >= 100:
                return val
    return None


# ---------------------------------------------------------------------------
# Match fighters to DB
# ---------------------------------------------------------------------------


def _match_odds_to_fights(
    odds_data: list[dict],
    db_fights: list[dict],
    db_fighters: dict[str, str],
) -> list[dict]:
    """Match scraped O/U odds to database fights. Returns list for upsert_odds()."""
    matched = []

    for odds in odds_data:
        f1 = odds["fighter1_name"]
        f2 = odds["fighter2_name"]

        for fight in db_fights:
            db_f1 = db_fighters.get(fight["fighter1_id"], "")
            db_f2 = db_fighters.get(fight["fighter2_id"], "")

            f1_match = _name_match(f1, db_f1) or _name_match(f1, db_f2)
            f2_match = _name_match(f2, db_f1) or _name_match(f2, db_f2)

            if f1_match and f2_match:
                matched.append({
                    "fight_id": fight["fight_id"],
                    "line_type": odds["line_type"],
                    "over_odds": odds["over_odds"],
                    "under_odds": odds["under_odds"],
                    "source": "bestfightodds",
                })
                break

    return matched


def _match_moneyline_to_fights(
    moneyline_data: list[dict],
    db_fights: list[dict],
    db_fighters: dict[str, str],
) -> list[dict]:
    """Match scraped moneyline odds to DB fights, canonicalizing orientation.

    Returns list ready for upsert_moneyline_odds(). The output's
    ``fighter1_id`` / ``fighter1_odds`` always refer to ``fights.fighter1_id``
    (the DB orientation), regardless of which row BFO listed first. We work
    out which BFO name maps to db_f1 vs db_f2 via the existing fuzzy match.
    """
    matched = []
    for ml in moneyline_data:
        bfo_n1 = ml["fighter1_name"]
        bfo_n2 = ml["fighter2_name"]
        bfo_o1 = ml["fighter1_odds"]
        bfo_o2 = ml["fighter2_odds"]

        for fight in db_fights:
            db_f1_id = fight["fighter1_id"]
            db_f2_id = fight["fighter2_id"]
            db_n1 = db_fighters.get(db_f1_id, "")
            db_n2 = db_fighters.get(db_f2_id, "")

            # bfo_n1 corresponds to which DB fighter?
            bfo1_is_db1 = _name_match(bfo_n1, db_n1) and not _name_match(bfo_n1, db_n2)
            bfo1_is_db2 = _name_match(bfo_n1, db_n2) and not _name_match(bfo_n1, db_n1)
            bfo2_is_db1 = _name_match(bfo_n2, db_n1) and not _name_match(bfo_n2, db_n2)
            bfo2_is_db2 = _name_match(bfo_n2, db_n2) and not _name_match(bfo_n2, db_n1)

            if bfo1_is_db1 and bfo2_is_db2:
                f1_odds, f2_odds = bfo_o1, bfo_o2
            elif bfo1_is_db2 and bfo2_is_db1:
                f1_odds, f2_odds = bfo_o2, bfo_o1
            else:
                # Ambiguous (e.g. both BFO names fuzzy-match both DB names —
                # can happen for siblings or near-identical strings). Fall
                # back to looser symmetric match: if both pairs match in
                # *some* direction, take the assignment that has a unique
                # winner per side via similarity ratio.
                from difflib import SequenceMatcher
                a11 = SequenceMatcher(None, bfo_n1.lower(), db_n1.lower()).ratio()
                a12 = SequenceMatcher(None, bfo_n1.lower(), db_n2.lower()).ratio()
                a21 = SequenceMatcher(None, bfo_n2.lower(), db_n1.lower()).ratio()
                a22 = SequenceMatcher(None, bfo_n2.lower(), db_n2.lower()).ratio()
                straight = a11 + a22  # bfo1->db1, bfo2->db2
                swapped = a12 + a21   # bfo1->db2, bfo2->db1
                if straight >= 1.6 and straight >= swapped:
                    f1_odds, f2_odds = bfo_o1, bfo_o2
                elif swapped >= 1.6:
                    f1_odds, f2_odds = bfo_o2, bfo_o1
                else:
                    continue  # No confident match — skip this fight.

            matched.append({
                "fight_id": fight["fight_id"],
                "fighter1_id": db_f1_id,
                "fighter2_id": db_f2_id,
                "fighter1_odds": f1_odds,
                "fighter2_odds": f2_odds,
                "source": "bestfightodds",
            })
            break

    return matched


def _name_match(name1: str, name2: str, threshold: float = 0.75) -> bool:
    """Check if two fighter names match."""
    n1 = name1.lower().strip()
    n2 = name2.lower().strip()
    if n1 == n2 or n1 in n2 or n2 in n1:
        return True
    parts1 = n1.split()
    parts2 = n2.split()
    if parts1 and parts2 and parts1[-1] == parts2[-1]:
        return True
    return SequenceMatcher(None, n1, n2).ratio() >= threshold


# ---------------------------------------------------------------------------
# CSV Template Generation
# ---------------------------------------------------------------------------


def generate_csv_template(output_path: str, start_date: str = "2020-01-01") -> None:
    """Generate a CSV template with all fights that need odds data."""
    conn = get_connection()
    fights = conn.execute(
        """SELECT f.fight_id, f.event_date, e.name as event_name,
                  fi1.name as fighter1, fi2.name as fighter2,
                  f.scheduled_rounds
           FROM fights f
           JOIN events e ON f.event_id = e.event_id
           JOIN fighters fi1 ON f.fighter1_id = fi1.fighter_id
           JOIN fighters fi2 ON f.fighter2_id = fi2.fighter_id
           WHERE f.event_date >= ?
           ORDER BY f.event_date DESC""",
        (start_date,),
    ).fetchall()

    existing = set()
    for row in conn.execute("SELECT fight_id, line_type FROM odds_rounds").fetchall():
        existing.add((row["fight_id"], row["line_type"]))
    conn.close()

    rows_written = 0
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "event_date", "event_name", "fighter1", "fighter2",
            "line_type", "over_odds", "under_odds",
        ])
        for fight in fights:
            fight = dict(fight)
            if fight["scheduled_rounds"] == 5:
                lines = [
                    "over_under_1.5", "over_under_2.5",
                    "over_under_3.5", "over_under_4.5",
                ]
            else:
                lines = ["over_under_1.5", "over_under_2.5"]

            for line in lines:
                if (fight["fight_id"], line) not in existing:
                    writer.writerow([
                        fight["event_date"], fight["event_name"],
                        fight["fighter1"], fight["fighter2"],
                        line, "", "",
                    ])
                    rows_written += 1

    console.print(f"CSV template written to {output_path} ({rows_written} rows to fill)")
    console.print("Fill in over_odds and under_odds columns (American format: -110, +120)")
    console.print(f"Then import: python -m database.import_odds --csv {output_path}")


# ---------------------------------------------------------------------------
# Main bulk scraper
# ---------------------------------------------------------------------------


def scrape_historical_odds(
    start_date: str = "2020-01-01",
    dry_run: bool = False,
    max_fighters: int = 80,
    snapshot_type: str | None = None,
) -> dict[str, int]:
    """Scrape historical odds from BFO for all events since start_date.

    Steps:
    1. Discover BFO event URLs via fighter pages
    2. For each discovered event, scrape O/U round props + moneylines
    3. Match scraped odds to DB fights
    4. Insert into odds_rounds + odds_moneyline

    ``snapshot_type``: when set to ``"open"`` or ``"close"``, every row
    written has the suffix folded into its source so that open and close
    snapshots can coexist (different PK). When None, behavior is the
    historical default — write to base source ``bestfightodds`` only,
    overwriting any prior row.

    Suggested usage going forward:
      * Daily cron 7 days before each event:  --snapshot-type open
      * Fight-day cron a few hours before:   --snapshot-type close
    Both populate `odds_moneyline` rows that ``get_moneyline_open_close``
    teases apart for line-movement features.
    """
    conn = get_connection()

    db_events = conn.execute(
        "SELECT event_id, name, date FROM events WHERE date >= ? ORDER BY date DESC",
        (start_date,),
    ).fetchall()
    db_events = [dict(e) for e in db_events]
    console.print(f"DB has {len(db_events)} events since {start_date}")

    fighter_rows = conn.execute("SELECT fighter_id, name FROM fighters").fetchall()
    db_fighters = {r["fighter_id"]: r["name"] for r in fighter_rows}

    # Step 1: Discover BFO event URLs
    event_url_map = discover_events_via_fighters(
        db_events, conn, max_fighters=max_fighters, start_date=start_date
    )

    if not event_url_map:
        console.print("[yellow]No BFO events discovered. Generating CSV template.[/]")
        generate_csv_template("data/odds_template.csv", start_date)
        conn.close()
        return {"events_scraped": 0, "odds_imported": 0}

    # Filter to events we have URLs for
    events_to_scrape = [
        e for e in db_events if e["event_id"] in event_url_map
    ]

    stats = {
        "events_discovered": len(event_url_map),
        "events_scraped": 0,
        "odds_found": 0,
        "odds_matched": 0,
        "odds_imported": 0,
        "ml_found": 0,
        "ml_matched": 0,
        "ml_imported": 0,
    }

    # Step 2-3: Scrape each event
    all_odds: list[dict] = []
    all_moneyline: list[dict] = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Scraping odds", total=len(events_to_scrape))

        for db_ev in events_to_scrape:
            bfo_url = event_url_map[db_ev["event_id"]]

            event_fights = conn.execute(
                "SELECT * FROM fights WHERE event_id = ?", (db_ev["event_id"],)
            ).fetchall()
            event_fights = [dict(f) for f in event_fights]

            scraped = _scrape_event_odds(bfo_url)
            odds_data = scraped["round_props"]
            ml_data = scraped["moneyline"]
            stats["events_scraped"] += 1
            stats["odds_found"] += len(odds_data)
            stats["ml_found"] += len(ml_data)

            if odds_data or ml_data:
                progress.console.print(
                    f"  {db_ev['name']}: {len(odds_data)} prop lines, "
                    f"{len(ml_data)} moneylines"
                )

            matched = _match_odds_to_fights(odds_data, event_fights, db_fighters)
            stats["odds_matched"] += len(matched)
            all_odds.extend(matched)

            ml_matched = _match_moneyline_to_fights(
                ml_data, event_fights, db_fighters
            )
            stats["ml_matched"] += len(ml_matched)
            all_moneyline.extend(ml_matched)

            progress.update(task, advance=1)

    # Step 4: Insert. Tag every row with snapshot_type if requested so
    # the source field carries `_open` / `_close` suffixes.
    if snapshot_type:
        for o in all_odds:
            o["snapshot_type"] = snapshot_type
        for o in all_moneyline:
            o["snapshot_type"] = snapshot_type
    if not dry_run:
        if all_odds:
            inserted = upsert_odds(conn, all_odds)
            stats["odds_imported"] = inserted
        if all_moneyline:
            ml_inserted = upsert_moneyline_odds(conn, all_moneyline)
            stats["ml_imported"] = ml_inserted
        conn.commit()
    else:
        stats["odds_imported"] = len(all_odds)
        stats["ml_imported"] = len(all_moneyline)

    conn.close()

    # Report
    console.print(f"\n[bold]Scraping Summary {'(DRY RUN)' if dry_run else ''}:[/]")
    for key, val in stats.items():
        console.print(f"  {key:20s}: {val}")

    if stats["odds_found"] > 0:
        rate = stats["odds_matched"] / stats["odds_found"] * 100
        console.print(f"  {'match_rate':20s}: {rate:.0f}%")

    return stats


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Scrape historical UFC odds from BestFightOdds.com"
    )
    parser.add_argument(
        "--start-date", default="2020-01-01",
        help="Only scrape events after this date (default: 2020-01-01)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Scrape and report without inserting into database.",
    )
    parser.add_argument(
        "--generate-csv", type=str, default=None,
        help="Generate a CSV template for manual odds entry.",
    )
    parser.add_argument(
        "--discover-only", action="store_true",
        help="Only discover BFO event URLs, don't scrape odds.",
    )
    parser.add_argument(
        "--max-fighters", type=int, default=80,
        help="Max fighters to search on BFO for event discovery (default: 80).",
    )
    parser.add_argument(
        "--snapshot-type", choices=("open", "close"), default=None,
        help=(
            "Tag scraped rows with this snapshot type. Source becomes "
            "'bestfightodds_open' / 'bestfightodds_close' so multiple "
            "snapshots per fight coexist (different PKs). Recommended "
            "use: --snapshot-type open in a fight-week cron, "
            "--snapshot-type close in a fight-day cron. Omit on the "
            "historical backfill to preserve existing source='bestfightodds' "
            "rows."
        ),
    )
    args = parser.parse_args()

    if args.generate_csv:
        generate_csv_template(args.generate_csv, args.start_date)
    elif args.discover_only:
        conn = get_connection()
        db_events = conn.execute(
            "SELECT event_id, name, date FROM events WHERE date >= ? ORDER BY date DESC",
            (args.start_date,),
        ).fetchall()
        db_events = [dict(e) for e in db_events]
        cache = discover_events_via_fighters(
            db_events, conn, max_fighters=args.max_fighters, start_date=args.start_date
        )
        conn.close()
        console.print(f"\n[bold]Discovered {len(cache)} event URLs:[/]")
        for eid, url in sorted(cache.items()):
            console.print(f"  {eid}: {url}")
    else:
        scrape_historical_odds(
            start_date=args.start_date,
            dry_run=args.dry_run,
            max_fighters=args.max_fighters,
            snapshot_type=args.snapshot_type,
        )


if __name__ == "__main__":
    main()
