"""Scraper for BestFightOdds.com — historical over/under and round prop odds.

NOTE: BestFightOdds may have anti-scraping measures. This scraper uses
polite delays and proper headers. If blocked, use the manual CSV import
fallback via import_odds_csv().
"""

import csv
import re
from difflib import SequenceMatcher
from typing import Any, Optional

from rich.console import Console

import config
from database.db import get_connection, get_all_fights
from scraper.utils import fetch_page, clean_text

console = Console()

BFO_BASE_URL = "https://www.bestfightodds.com"


def scrape_event_odds(event_url: str) -> list[dict[str, Any]]:
    """Scrape over/under and round prop odds from a BFO event page.

    Returns list of dicts with keys:
        - fighter1_name, fighter2_name
        - line_type: e.g., "over_under_1.5", "over_under_2.5", "goes_distance"
        - over_odds: American odds for over
        - under_odds: American odds for under
    """
    soup = fetch_page(event_url, delay=3.0)
    odds_data = []

    # BFO event pages have tables with fight matchups
    # Each fight has rows for various prop bets
    fight_sections = soup.select("div.table-outer-wrapper")

    for section in fight_sections:
        # Extract fighter names from the header
        names = section.select("th.oppo a, span.t-b-fcc a")
        if len(names) < 2:
            continue

        f1_name = clean_text(names[0].get_text())
        f2_name = clean_text(names[1].get_text())

        # Look for over/under rows
        rows = section.select("tr")
        for row in rows:
            label_el = row.select_one("th, td.oppo")
            if not label_el:
                continue
            label = clean_text(label_el.get_text()).lower()

            odds_cells = row.select("td.odds, td.bestbet")

            if "over" in label and "under" not in label:
                # This is an over line
                line_match = re.search(r"over\s+(\d+\.?\d*)", label)
                if line_match and odds_cells:
                    line_val = line_match.group(1)
                    over_odds = _parse_odds_cell(odds_cells[0]) if odds_cells else None
                    if over_odds:
                        odds_data.append({
                            "fighter1_name": f1_name,
                            "fighter2_name": f2_name,
                            "line_type": f"over_under_{line_val}",
                            "over_odds": over_odds,
                            "under_odds": None,
                        })

            elif "under" in label and "over" not in label:
                line_match = re.search(r"under\s+(\d+\.?\d*)", label)
                if line_match and odds_cells:
                    line_val = line_match.group(1)
                    under_odds = _parse_odds_cell(odds_cells[0]) if odds_cells else None
                    # Try to match with existing over entry
                    for entry in odds_data:
                        if (entry["fighter1_name"] == f1_name and
                            entry["line_type"] == f"over_under_{line_val}" and
                            entry["under_odds"] is None):
                            entry["under_odds"] = under_odds
                            break

            elif "distance" in label:
                if "yes" in label or "goes" in label:
                    if odds_cells:
                        yes_odds = _parse_odds_cell(odds_cells[0])
                        odds_data.append({
                            "fighter1_name": f1_name,
                            "fighter2_name": f2_name,
                            "line_type": "goes_distance",
                            "over_odds": yes_odds,
                            "under_odds": None,
                        })

    return odds_data


def _parse_odds_cell(cell) -> Optional[int]:
    """Parse an odds cell to American odds integer."""
    text = clean_text(cell.get_text())
    match = re.search(r"([+-]?\d+)", text)
    if match:
        return int(match.group(1))
    return None


# ---------------------------------------------------------------------------
# Name matching
# ---------------------------------------------------------------------------

# Manual alias table for problematic fighter names
FIGHTER_ALIASES = {
    "charles oliveira": "charles oliveira",
    "do bronx": "charles oliveira",
    "amanda nunes": "amanda nunes",
    "valentina shevchenko": "valentina shevchenko",
    "zhang weili": "weili zhang",
    "yan xiaonan": "xiaonan yan",
    "song yadong": "yadong song",
}


def fuzzy_match_fighter(
    name: str, candidates: list[str], threshold: float = 0.75
) -> Optional[str]:
    """Fuzzy match a fighter name against a list of candidates.

    Returns the best match above the threshold, or None.
    """
    name_lower = name.lower().strip()

    # Check aliases first
    if name_lower in FIGHTER_ALIASES:
        name_lower = FIGHTER_ALIASES[name_lower]

    best_match = None
    best_score = 0.0

    for candidate in candidates:
        candidate_lower = candidate.lower().strip()
        score = SequenceMatcher(None, name_lower, candidate_lower).ratio()
        if score > best_score:
            best_score = score
            best_match = candidate

    if best_score >= threshold:
        return best_match
    return None


# ---------------------------------------------------------------------------
# CSV Import Fallback
# ---------------------------------------------------------------------------

def _normalize_csv_columns(row: dict[str, str]) -> dict[str, str]:
    """Normalize CSV column names to our expected format.

    Handles variations like 'over' vs 'over_odds', 'date' vs 'event_date', etc.
    """
    aliases = {
        "fighter_1": "fighter1",
        "fighter 1": "fighter1",
        "f1": "fighter1",
        "fighter_2": "fighter2",
        "fighter 2": "fighter2",
        "f2": "fighter2",
        "date": "event_date",
        "event date": "event_date",
        "over": "over_odds",
        "under": "under_odds",
        "line": "line_type",
        "type": "line_type",
        "prop": "line_type",
    }
    normalized = {}
    for key, value in row.items():
        clean_key = key.lower().strip()
        normalized_key = aliases.get(clean_key, clean_key)
        normalized[normalized_key] = value
    return normalized


def _build_fight_lookup(conn) -> tuple[dict[tuple, str], dict[str, list[str]]]:
    """Build lookups for matching CSV rows to fight_ids.

    Returns:
        fight_lookup: (date, name1_lower, name2_lower) -> fight_id
        date_fighters: date -> list of fighter names for fuzzy matching
    """
    fights = get_all_fights(conn)
    fight_lookup: dict[tuple, str] = {}
    date_fighters: dict[str, list[tuple[str, str, str]]] = {}

    for f in fights:
        f = dict(f)
        f1_row = conn.execute(
            "SELECT name FROM fighters WHERE fighter_id = ?", (f["fighter1_id"],)
        ).fetchone()
        f2_row = conn.execute(
            "SELECT name FROM fighters WHERE fighter_id = ?", (f["fighter2_id"],)
        ).fetchone()
        if f1_row and f2_row:
            f1_name = f1_row["name"].lower()
            f2_name = f2_row["name"].lower()
            fight_lookup[(f["event_date"], f1_name, f2_name)] = f["fight_id"]
            fight_lookup[(f["event_date"], f2_name, f1_name)] = f["fight_id"]
            date_fighters.setdefault(f["event_date"], []).append(
                (f1_name, f2_name, f["fight_id"])
            )

    return fight_lookup, date_fighters


def import_odds_csv(
    csv_path: str,
    dry_run: bool = False,
) -> dict[str, int]:
    """Import odds data from a CSV file (fallback if scraping is blocked).

    Expected CSV columns: fighter1, fighter2, event_date, line_type,
                          over_odds, under_odds
    Also accepts common variations (see _normalize_csv_columns).

    Args:
        csv_path: Path to CSV file.
        dry_run: If True, report match rates without inserting.

    Returns:
        Stats dict with keys: total, matched, unmatched, fuzzy_matched.
    """
    conn = get_connection()
    fight_lookup, date_fighters = _build_fight_lookup(conn)

    stats = {"total": 0, "matched": 0, "unmatched": 0, "fuzzy_matched": 0}
    unmatched_rows: list[dict] = []
    odds_to_insert: list[dict] = []

    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for raw_row in reader:
            row = _normalize_csv_columns(raw_row)
            stats["total"] += 1

            date = row.get("event_date", "").strip()
            f1 = row.get("fighter1", "").lower().strip()
            f2 = row.get("fighter2", "").lower().strip()

            # Exact match first
            fight_id = fight_lookup.get((date, f1, f2))

            # Fuzzy match fallback
            if not fight_id and date in date_fighters:
                for db_f1, db_f2, fid in date_fighters[date]:
                    f1_match = fuzzy_match_fighter(f1, [db_f1, db_f2])
                    f2_match = fuzzy_match_fighter(f2, [db_f1, db_f2])
                    if f1_match and f2_match and f1_match != f2_match:
                        fight_id = fid
                        stats["fuzzy_matched"] += 1
                        break

            if fight_id:
                stats["matched"] += 1
                over_val = row.get("over_odds", "0") or "0"
                under_val = row.get("under_odds", "0") or "0"
                odds_to_insert.append({
                    "fight_id": fight_id,
                    "line_type": row.get("line_type", ""),
                    "over_odds": int(float(over_val)),
                    "under_odds": int(float(under_val)),
                    "source": "csv_import",
                })
            else:
                stats["unmatched"] += 1
                unmatched_rows.append({"date": date, "f1": f1, "f2": f2})

    if not dry_run and odds_to_insert:
        from database.db import upsert_odds
        upsert_odds(conn, odds_to_insert)
        conn.commit()

    conn.close()

    # Report
    console.print(f"\n[bold]Odds Import {'(DRY RUN) ' if dry_run else ''}Summary:[/]")
    console.print(f"  Total rows:    {stats['total']}")
    console.print(f"  Matched:       {stats['matched']} ({stats['matched']/max(stats['total'],1)*100:.1f}%)")
    console.print(f"  Fuzzy matched: {stats['fuzzy_matched']}")
    console.print(f"  Unmatched:     {stats['unmatched']}")

    if unmatched_rows and len(unmatched_rows) <= 20:
        console.print("\n[yellow]Unmatched rows:[/]")
        for r in unmatched_rows:
            console.print(f"  {r['date']} — {r['f1']} vs {r['f2']}")

    return stats
