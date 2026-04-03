"""Scraper utilities: HTTP fetching, parsing helpers, rate limiting."""

import re
import time
from typing import Optional

import requests
from bs4 import BeautifulSoup

import config


_last_request_time: float = 0.0


def fetch_page(url: str, delay: Optional[float] = None) -> BeautifulSoup:
    """Fetch a URL with rate limiting and retries, return parsed BeautifulSoup."""
    global _last_request_time

    delay = delay or config.SCRAPER_DELAY_SECONDS

    # Rate limiting
    elapsed = time.time() - _last_request_time
    if elapsed < delay:
        time.sleep(delay - elapsed)

    headers = {"User-Agent": config.SCRAPER_USER_AGENT}

    for attempt in range(config.SCRAPER_MAX_RETRIES):
        try:
            resp = requests.get(url, headers=headers, timeout=config.SCRAPER_TIMEOUT)
            _last_request_time = time.time()
            resp.raise_for_status()
            return BeautifulSoup(resp.text, "lxml")
        except requests.RequestException as e:
            if attempt < config.SCRAPER_MAX_RETRIES - 1:
                wait = (attempt + 1) * 5
                time.sleep(wait)
            else:
                raise RuntimeError(f"Failed to fetch {url} after {config.SCRAPER_MAX_RETRIES} attempts: {e}")


def parse_time_to_seconds(time_str: str) -> int:
    """Convert 'M:SS' format to total seconds. e.g., '4:32' -> 272."""
    time_str = time_str.strip()
    if not time_str or time_str == "--":
        return 0
    parts = time_str.split(":")
    if len(parts) == 2:
        return int(parts[0]) * 60 + int(parts[1])
    return 0


def parse_height_to_inches(height_str: str) -> Optional[float]:
    """Convert height string like '5\\' 11\"' or '5\\'11\"' to inches."""
    if not height_str or height_str.strip() == "--":
        return None
    match = re.search(r"(\d+)'\s*(\d+)\"", height_str)
    if match:
        feet = int(match.group(1))
        inches = int(match.group(2))
        return feet * 12.0 + inches
    return None


def parse_reach_to_inches(reach_str: str) -> Optional[float]:
    """Convert reach string like '72\"' or '72' to inches."""
    if not reach_str or reach_str.strip() == "--":
        return None
    match = re.search(r"(\d+\.?\d*)", reach_str)
    if match:
        return float(match.group(1))
    return None


def parse_control_time(ctrl_str: str) -> int:
    """Convert control time string 'M:SS' to seconds."""
    return parse_time_to_seconds(ctrl_str)


def parse_stat_pair(stat_str: str) -> tuple[int, int]:
    """Parse 'X of Y' format into (landed, attempted). e.g., '15 of 30' -> (15, 30)."""
    stat_str = stat_str.strip()
    if not stat_str or stat_str == "--":
        return (0, 0)
    match = re.match(r"(\d+)\s+of\s+(\d+)", stat_str)
    if match:
        return (int(match.group(1)), int(match.group(2)))
    return (0, 0)


def parse_pct(pct_str: str) -> Optional[float]:
    """Parse percentage string like '50%' to 0.50."""
    if not pct_str or pct_str.strip() in ("--", ""):
        return None
    match = re.search(r"(\d+)%", pct_str)
    if match:
        return int(match.group(1)) / 100.0
    return None


def extract_id_from_url(url: str) -> str:
    """Extract the hex ID from a UFCStats URL path.
    e.g., 'http://www.ufcstats.com/fight-details/abc123' -> 'abc123'
    """
    return url.strip().rstrip("/").split("/")[-1]


def clean_text(text: str) -> str:
    """Clean whitespace from scraped text."""
    return " ".join(text.split()).strip()
