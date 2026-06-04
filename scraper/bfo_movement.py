"""Fetch historical line-movement data for BFO matchups.

BFO renders a movement chart per fight via an obfuscated API:

    GET /api/ggd?m=<MATCHUP_ID>&p=<PROP_ID>

PROP_ID is 1 for fighter1's H2H moneyline, 2 for fighter2's. The
response is a Caesar-shifted base64-UTF-8 JSON payload (see ``_decode``)
containing one or more Highcharts series. The "Mean" series carries the
cross-book consensus history as ``[{x: ts_ms, y: decimal_odds}, ...]``.

Public API:
    * :func:`fetch_matchup_history(matchup_id)` -> dict with open/close per side
    * :func:`extract_matchup_ids(event_url)` -> list of (f1_name, f2_name, matchup_id)
"""

from __future__ import annotations

import base64
import json
import re
import time
from typing import Any, Optional

import requests
from bs4 import BeautifulSoup

BFO_BASE_URL = "https://www.bestfightodds.com"

# Substitution alphabet from BFO's notIn() decoder.
_G = '!"#$%&\'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~'
_HALF = len(_G) // 2

_LAST_REQ_TIME: float = 0.0


def _rate_limit(delay: float) -> None:
    global _LAST_REQ_TIME
    elapsed = time.time() - _LAST_REQ_TIME
    if elapsed < delay:
        time.sleep(delay - elapsed)
    _LAST_REQ_TIME = time.time()


def _decode(payload: str) -> str:
    """Reverse BFO's notIn(): base64 then Caesar-shift on _G alphabet."""
    cleaned = "".join(c for c in payload if c.isalnum() or c in "+/=")
    raw = base64.b64decode(cleaned + "===").decode("utf-8", errors="replace")
    out: list[str] = []
    for ch in raw:
        i = _G.find(ch)
        if i >= 0:
            out.append(_G[(i + _HALF) % len(_G)])
        else:
            out.append(ch)
    return "".join(out)


def _decimal_to_american(d: float) -> int:
    """Convert decimal odds to American. Symmetric around 2.0."""
    if d >= 2.0:
        return int(round((d - 1) * 100))
    return int(round(-100 / (d - 1)))


def fetch_matchup_history(
    matchup_id: int | str,
    referer: str | None = None,
    delay: float = 2.5,
    session: requests.Session | None = None,
) -> Optional[dict[str, Any]]:
    """Fetch open + close decimal odds (Mean series) for both fighters.

    Returns a dict like::

        {
            "matchup_id": 41536,
            "f1": {"open_decimal": 3.10, "close_decimal": 2.30,
                    "open_ts": 1770068764, "close_ts": 1773850465},
            "f2": {...},
        }

    Returns None if either side's history is unavailable.
    """
    sess = session or requests
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
        "X-Requested-With": "XMLHttpRequest",
    }
    if referer:
        headers["Referer"] = referer

    out: dict[str, Any] = {"matchup_id": int(matchup_id)}
    for prop_id, side in ((1, "f1"), (2, "f2")):
        _rate_limit(delay)
        url = f"{BFO_BASE_URL}/api/ggd?m={matchup_id}&p={prop_id}"
        try:
            r = sess.get(url, headers=headers, timeout=15)
            if r.status_code != 200 or not r.text:
                return None
            data = json.loads(_decode(r.text))
        except (requests.RequestException, json.JSONDecodeError, ValueError):
            return None

        # Pick the Mean series; fall back to the first series if absent.
        mean_series = next(
            (s for s in data if s.get("name", "").lower() == "mean"), None
        )
        if mean_series is None and data:
            mean_series = data[0]
        points = mean_series.get("data") if mean_series else None
        if not points:
            return None

        # Highcharts series: x in ms, y in decimal odds.
        first, last = points[0], points[-1]
        close_ts_ms = int(last["x"])
        # T-24h: nearest point on or before (close - 24h). Falls back to
        # opener if the entire series is shorter than 24h.
        target_ms = close_ts_ms - 86_400_000
        t24h_pt = first
        for p in points:
            if int(p["x"]) <= target_ms:
                t24h_pt = p
            else:
                break
        out[side] = {
            "open_decimal": float(first["y"]),
            "close_decimal": float(last["y"]),
            "t24h_decimal": float(t24h_pt["y"]),
            "open_ts": int(first["x"]) // 1000,
            "close_ts": close_ts_ms // 1000,
            "t24h_ts": int(t24h_pt["x"]) // 1000,
            "n_points": len(points),
        }
    return out


# ---------------------------------------------------------------------------
# Matchup-ID extraction from event pages
# ---------------------------------------------------------------------------


def extract_matchup_ids(
    event_url: str,
    delay: float = 2.5,
    session: requests.Session | None = None,
) -> list[dict[str, Any]]:
    """Scrape an event page and return [{f1_name, f2_name, matchup_id}, ...].

    Uses the same dual-table layout that scrape_bfo_odds parses, but only
    needs to walk the label table to find the matchup_id (sits inside the
    ``/cnadm/matchups/<id>`` admin link or as ``data-mu`` on the prop
    expander cell).
    """
    sess = session or requests
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
    }
    _rate_limit(delay)
    try:
        r = sess.get(event_url, headers=headers, timeout=20)
        if r.status_code != 200:
            return []
    except requests.RequestException:
        return []
    soup = BeautifulSoup(r.text, "lxml")

    tables = soup.select("table.odds-table")
    if len(tables) < 2:
        return []
    label_rows = tables[0].select("tr")

    out: list[dict[str, Any]] = []
    pending_f1: Optional[str] = None
    pending_mid: Optional[int] = None

    for row in label_rows:
        link = row.select_one("a[href*='/fighters/']")
        if not link:
            continue
        name = " ".join(link.get_text().split()).strip()
        if not name:
            continue

        # Matchup id appears either on the admin edit link or as data-mu
        # on the prop button cell. Prefer the admin link (always present).
        mid: Optional[int] = None
        admin = row.select_one("a[href*='/cnadm/matchups/']")
        if admin and admin.get("href"):
            m = re.search(r"/cnadm/matchups/(\d+)", admin["href"])
            if m:
                mid = int(m.group(1))
        if mid is None:
            data_mu = row.select_one("[data-mu]")
            if data_mu and data_mu.get("data-mu"):
                try:
                    mid = int(data_mu["data-mu"])
                except ValueError:
                    pass

        if pending_f1 is None:
            pending_f1 = name
            pending_mid = mid
        else:
            # second fighter of this fight
            out.append({
                "fighter1_name": pending_f1,
                "fighter2_name": name,
                "matchup_id": pending_mid or mid,
            })
            pending_f1 = None
            pending_mid = None

    return [r for r in out if r.get("matchup_id")]
