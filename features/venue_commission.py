"""Venue / commission features.

Different athletic commissions have systematically different judging
tendencies and stoppage thresholds — Nevada and California have a
reputation for swing-round-heavy scorecards; Brazil and some international
commissions stop fights later. Venue altitude / climate also plausibly
influences pace, though that's a weaker signal.

All features are strictly temporal — aggregates are computed from fights
that occurred *before* the current fight's date. When coverage is thin
(n < MIN_VENUE_FIGHTS / MIN_COMMISSION_FIGHTS), NaN is emitted so the
tree ensemble routes via the missing-value branch rather than learning
from a two-fight mean.
"""

import sqlite3
from collections import Counter
from typing import Any, Optional

import numpy as np

from features.feature_config import EXCLUDED_METHODS_SQL


VENUE_FEATURE_COLUMNS = [
    "venue_avg_duration",
    "commission_decision_rate",
    "is_international_card",
]

MIN_VENUE_FIGHTS = 10
MIN_COMMISSION_FIGHTS = 20


# Static mapping: events.location substrings → commission bucket.
# Keys match against the ", ..., ..." location string. For USA locations
# we key on the state name; internationally we key on the country.
# Unmatched locations fall through to None and are logged by
# log_unmatched_locations.
_USA_STATE_TO_COMMISSION = {
    "Nevada": "NSAC",
    "California": "CSAC",
    "New Jersey": "NJSACB",
    "New York": "NYSAC",
    "Texas": "TDLR",
    "Florida": "FSBC",
    "Massachusetts": "MA",
    "Illinois": "IL",
    "Georgia": "GA",
    "Louisiana": "LA",
    "Tennessee": "TN",
    "Colorado": "CO",
    "Arizona": "AZ",
    "Washington": "WA",
    "Pennsylvania": "PA",
    "Connecticut": "CT",
    "North Carolina": "NC",
    "South Carolina": "SC",
    "Ohio": "OH",
    "Virginia": "VA",
    "Michigan": "MI",
    "Minnesota": "MN",
    "Missouri": "MO",
    "Oklahoma": "OK",
    "Kansas": "KS",
    "Utah": "UT",
    "Oregon": "OR",
    "Nebraska": "NE",
    "Kentucky": "KY",
    "Alabama": "AL",
    "Mississippi": "MS",
    "Maine": "ME",
    "New Mexico": "NM",
    "Idaho": "ID",
    "Wyoming": "WY",
    "South Dakota": "SD",
    "Iowa": "IA",
    "Maryland": "MD",
    "Indiana": "IN",
    "Wisconsin": "WI",
    "DC": "DC",
}

_COUNTRY_TO_COMMISSION = {
    "United Arab Emirates": "UAE",
    "United Kingdom": "BBBofC",
    "Canada": "CAN",
    "Australia": "AUS",
    "Brazil": "BR",
    "Mexico": "MX",
    "Sweden": "SWE",
    "Japan": "JP",
    "Singapore": "SG",
    "China": "CN",
    "South Korea": "KR",
    "Germany": "DE",
    "Russia": "RU",
    "Poland": "PL",
    "Philippines": "PH",
    "Argentina": "AR",
    "Chile": "CL",
    "Uruguay": "UY",
    "Croatia": "HR",
    "Czech Republic": "CZ",
    "Denmark": "DK",
    "Qatar": "QA",
    "Azerbaijan": "AZ_INTL",
    "Puerto Rico": "PR",
    "Northern Ireland": "UK_NI",
    "England": "BBBofC",
    "Saudi Arabia": "SA",
    "France": "FR",
    "New Zealand": "NZ",
    "Ireland": "IE",
    "Netherlands": "NL",
}


def location_to_commission(location: Optional[str]) -> Optional[str]:
    """Map a raw ``events.location`` string to a commission bucket.

    Returns ``None`` when no mapping hits — caller should treat the
    resulting features as NaN and is expected to log the miss.
    """
    if not location:
        return None
    # USA path: "City, State, USA" — key on the middle part.
    parts = [p.strip() for p in location.split(",")]
    if parts and parts[-1] == "USA":
        if len(parts) >= 2:
            state = parts[-2]
            return _USA_STATE_TO_COMMISSION.get(state)
        return None
    # International path: match country (last part), then any earlier part
    # (covers "London, England, United Kingdom" style entries).
    for candidate in reversed(parts):
        hit = _COUNTRY_TO_COMMISSION.get(candidate)
        if hit:
            return hit
    return None


def is_international(commission: Optional[str], location: Optional[str]) -> int:
    """1 if the card is outside the USA, 0 otherwise, -1 if unknown."""
    if not location:
        return 0
    if "USA" in location:
        return 0
    return 1


def compute_venue_commission_features(
    conn: sqlite3.Connection,
    event_date: str,
    location: Optional[str],
) -> dict[str, Any]:
    """Temporal venue + commission aggregates for a single fight."""
    out: dict[str, Any] = {c: np.nan for c in VENUE_FEATURE_COLUMNS}

    if not location or not event_date:
        return out

    out["is_international_card"] = is_international(None, location)

    # Venue-level (exact location string match): average total fight time.
    venue_rows = conn.execute(
        f"""SELECT f.total_time_seconds
              FROM fights f
              JOIN events e ON e.event_id = f.event_id
             WHERE e.location = ?
               AND f.event_date < ?
               AND f.total_time_seconds IS NOT NULL
               AND {EXCLUDED_METHODS_SQL.replace('f.method', 'f.method')}""",
        (location, event_date),
    ).fetchall()
    if len(venue_rows) >= MIN_VENUE_FIGHTS:
        durations = [r[0] for r in venue_rows if r[0] is not None]
        if durations:
            out["venue_avg_duration"] = float(np.mean(durations))

    # Commission-level: decision rate across prior fights in same
    # commission bucket. Pull all prior fights + locations, map each to a
    # commission, aggregate in Python (simpler than SQL with a case map).
    commission = location_to_commission(location)
    if commission is not None:
        rows = conn.execute(
            f"""SELECT f.method, e.location
                  FROM fights f
                  JOIN events e ON e.event_id = f.event_id
                 WHERE f.event_date < ?
                   AND {EXCLUDED_METHODS_SQL}""",
            (event_date,),
        ).fetchall()
        total = 0
        decisions = 0
        decision_methods = {"U-DEC", "S-DEC", "M-DEC"}
        for method, loc in rows:
            if location_to_commission(loc) != commission:
                continue
            total += 1
            if (method or "").upper() in decision_methods:
                decisions += 1
        if total >= MIN_COMMISSION_FIGHTS:
            out["commission_decision_rate"] = decisions / total

    return out


def get_venue_commission_feature_columns() -> list[str]:
    """Return feature names (used by imputer's NaN-preserve set)."""
    return list(VENUE_FEATURE_COLUMNS)


def log_unmatched_locations(conn: sqlite3.Connection) -> dict[str, Any]:
    """Scan events.location, report coverage vs ``LOCATION_TO_COMMISSION``.

    Returns a dict with ``matched_events``, ``total_events``, ``coverage``,
    and a ``unmatched`` list of (location, count) tuples sorted by count
    descending. Also prints a warning to stdout so the user sees coverage
    before trusting the feature.
    """
    rows = conn.execute("SELECT location FROM events").fetchall()
    counts: Counter[str] = Counter()
    matched_events = 0
    total_events = 0
    for (loc,) in rows:
        total_events += 1
        if loc and location_to_commission(loc) is not None:
            matched_events += 1
        else:
            counts[loc or "<NULL>"] += 1

    coverage = matched_events / total_events if total_events else 0.0
    unmatched = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)

    print(
        f"[venue_commission] coverage={coverage:.1%} "
        f"({matched_events}/{total_events} events). "
        f"Unmatched location buckets: {len(unmatched)}"
    )
    if coverage < 0.90:
        print(
            f"[venue_commission] WARNING: coverage below 90% floor — "
            f"top-10 unmatched:"
        )
        for loc, n in unmatched[:10]:
            print(f"  {n:4d}  {loc}")

    return {
        "matched_events": matched_events,
        "total_events": total_events,
        "coverage": coverage,
        "unmatched": unmatched,
    }
