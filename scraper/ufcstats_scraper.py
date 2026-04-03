"""Scraper for UFCStats.com — events, fights, round stats, and fighter data."""

import re
from typing import Any, Optional

from bs4 import BeautifulSoup, Tag

import config
from scraper.utils import (
    clean_text,
    extract_id_from_url,
    fetch_page,
    parse_control_time,
    parse_height_to_inches,
    parse_pct,
    parse_reach_to_inches,
    parse_stat_pair,
    parse_time_to_seconds,
)


# ---------------------------------------------------------------------------
# Event List
# ---------------------------------------------------------------------------

def scrape_all_events() -> list[dict[str, Any]]:
    """Scrape the complete list of UFC events from UFCStats.

    Returns list of dicts with keys: event_id, name, date, location, url
    """
    soup = fetch_page(config.UFCSTATS_EVENTS_URL)
    events = []

    rows = soup.select("tr.b-statistics__table-row")
    for row in rows:
        link = row.select_one("a.b-link.b-link_style_black")
        if not link or not link.get("href"):
            continue

        url = link["href"].strip()
        event_id = extract_id_from_url(url)
        name = clean_text(link.get_text())

        date_el = row.select_one("span.b-statistics__date")
        date_str = clean_text(date_el.get_text()) if date_el else ""
        # Parse "Month DD, YYYY" to ISO format
        iso_date = _parse_event_date(date_str)

        location_el = row.select_one("td.b-statistics__table-col_type_second")
        if not location_el:
            # Try second td
            tds = row.select("td")
            location_el = tds[1] if len(tds) > 1 else None
        location = clean_text(location_el.get_text()) if location_el else ""

        if name and iso_date:
            events.append({
                "event_id": event_id,
                "name": name,
                "date": iso_date,
                "location": location,
                "url": url,
            })

    return events


def _parse_event_date(date_str: str) -> str:
    """Parse 'Month DD, YYYY' or similar format to 'YYYY-MM-DD'."""
    import datetime
    date_str = date_str.strip()
    for fmt in ("%B %d, %Y", "%b %d, %Y", "%B %d %Y"):
        try:
            dt = datetime.datetime.strptime(date_str, fmt)
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            continue
    return date_str


# ---------------------------------------------------------------------------
# Event Detail — Fight List
# ---------------------------------------------------------------------------

def scrape_event_fights(event_url: str, event_date: str = "") -> list[dict[str, Any]]:
    """Scrape all fights from an event detail page.

    Returns list of dicts with fight metadata (not full round stats yet).
    """
    soup = fetch_page(event_url)
    fights = []

    # Fight rows are in the main table body
    fight_rows = soup.select("tr.b-fight-details__table-row.b-fight-details__table-row__hover.js-fight-details-click")
    if not fight_rows:
        fight_rows = soup.select("tr.b-fight-details__table-row[data-link]")

    for position, row in enumerate(reversed(fight_rows), start=1):
        fight_data = _parse_fight_row(row, event_date, position)
        if fight_data:
            fights.append(fight_data)

    # Determine main event (last fight on card = highest position)
    if fights:
        fights[-1]["is_main_event"] = 1

    return fights


def _parse_fight_row(row: Tag, event_date: str, position: int) -> Optional[dict[str, Any]]:
    """Parse a single fight row from the event detail page."""
    # Fight URL from data-link attribute or from a link within
    fight_url = row.get("data-link", "")
    if not fight_url:
        link = row.select_one("a")
        fight_url = link["href"] if link and link.get("href") else ""

    if not fight_url:
        return None

    fight_id = extract_id_from_url(fight_url)
    cols = row.select("td")
    if len(cols) < 10:
        return None

    # Column layout on UFCStats event detail:
    # 0: W/L indicators (win/loss per fighter)
    # 1: Fighter names (two <p> tags with <a> links)
    # 2: KD
    # 3: STR
    # 4: TD
    # 5: SUB
    # 6: Weight class
    # 7: Method
    # 8: Round
    # 9: Time

    # Fighter names and IDs
    fighter_links = cols[1].select("a")
    if len(fighter_links) < 2:
        return None

    fighter1_url = fighter_links[0]["href"].strip()
    fighter2_url = fighter_links[1]["href"].strip()
    fighter1_id = extract_id_from_url(fighter1_url)
    fighter2_id = extract_id_from_url(fighter2_url)
    fighter1_name = clean_text(fighter_links[0].get_text())
    fighter2_name = clean_text(fighter_links[1].get_text())

    # Win/Loss — first column has a green flag link for the winner.
    # UFCStats always lists the winner as fighter1 (first link in col 1).
    # The flag is: <a class="b-flag b-flag_style_green"><i class="b-flag__inner">...win...</i></a>
    # Draws/NC have no flag — winner_id stays None.
    winner_id = None
    win_flag = cols[0].select_one("a.b-flag_style_green")
    if win_flag and "win" in clean_text(win_flag.get_text()).lower():
        winner_id = fighter1_id

    # Weight class
    weight_class = clean_text(cols[6].get_text()) if len(cols) > 6 else ""

    # Method
    method_text = clean_text(cols[7].get_text()) if len(cols) > 7 else ""

    # Round
    finish_round_text = clean_text(cols[8].get_text()) if len(cols) > 8 else ""
    try:
        finish_round = int(finish_round_text)
    except (ValueError, TypeError):
        finish_round = None

    # Time
    finish_time = clean_text(cols[9].get_text()) if len(cols) > 9 else ""
    finish_time_secs = parse_time_to_seconds(finish_time)

    # Compute total fight time
    total_time_seconds = None
    if finish_round and finish_time_secs is not None:
        total_time_seconds = (finish_round - 1) * config.ROUND_DURATION_SECONDS + finish_time_secs

    # Detect title fight from weight class text or method
    is_title_fight = 0
    if weight_class and ("title" in weight_class.lower() or "championship" in weight_class.lower()):
        is_title_fight = 1
        # Clean the weight class
        weight_class = re.sub(r"\b(title|bout|championship|interim)\b", "", weight_class, flags=re.IGNORECASE).strip()
        weight_class = " ".join(weight_class.split())

    # Scheduled rounds: 5 for title fights, default 3
    scheduled_rounds = 5 if is_title_fight else 3

    return {
        "fight_id": fight_id,
        "fighter1_id": fighter1_id,
        "fighter2_id": fighter2_id,
        "fighter1_name": fighter1_name,
        "fighter2_name": fighter2_name,
        "fighter1_url": fighter1_url,
        "fighter2_url": fighter2_url,
        "winner_id": winner_id,
        "weight_class": weight_class,
        "scheduled_rounds": scheduled_rounds,
        "method": method_text,
        "finish_round": finish_round,
        "finish_time": finish_time,
        "finish_time_seconds": finish_time_secs,
        "total_time_seconds": total_time_seconds,
        "is_title_fight": is_title_fight,
        "is_main_event": 0,
        "card_position": position,
        "event_date": event_date,
        "url": fight_url,
    }


# ---------------------------------------------------------------------------
# Fight Detail — Round Stats + Referee
# ---------------------------------------------------------------------------

def scrape_fight_details(fight_url: str) -> dict[str, Any]:
    """Scrape detailed fight stats including per-round data and referee.

    Returns dict with keys:
        - referee: str
        - method_detail: str
        - fighter1_id, fighter2_id: str (from the detail page)
        - totals: list of 2 dicts (one per fighter) with fight total stats
        - rounds: list of dicts with per-round stats for each fighter
    """
    soup = fetch_page(fight_url)
    result: dict[str, Any] = {
        "referee": None,
        "method_detail": None,
        "scheduled_rounds": None,
        "fighter1_id": None,
        "fighter2_id": None,
        "totals": [],
        "rounds": [],
    }

    # --- Fighter IDs from the detail page ---
    fighter_links = soup.select("a.b-fight-details__person-link")
    if len(fighter_links) >= 2:
        result["fighter1_id"] = extract_id_from_url(fighter_links[0]["href"])
        result["fighter2_id"] = extract_id_from_url(fighter_links[1]["href"])

    # --- Method detail, referee, and scheduled rounds ---
    detail_items = soup.select("i.b-fight-details__text-item")
    for item in detail_items:
        text = clean_text(item.get_text())
        if "Method:" in text:
            result["method_detail"] = text.replace("Method:", "").strip()
        elif "Referee:" in text:
            result["referee"] = text.replace("Referee:", "").strip()
        elif "Time format:" in text:
            # e.g., "Time format: 3 Rnd (5-5-5)" or "5 Rnd (5-5-5-5-5)"
            fmt_text = text.replace("Time format:", "").strip()
            rnd_match = re.search(r"(\d+)\s*Rnd", fmt_text)
            if rnd_match:
                result["scheduled_rounds"] = int(rnd_match.group(1))

    # Also check the method detail section
    if not result["method_detail"]:
        method_el = soup.select_one("i.b-fight-details__text-item_first")
        if method_el:
            parts = method_el.select("i")
            texts = [clean_text(p.get_text()) for p in parts if clean_text(p.get_text())]
            if texts:
                result["method_detail"] = " ".join(texts)

    # --- Parse stats tables ---
    # UFCStats page has 4 tables in this order:
    #   Table 0 (no class): Fight totals (10 cols)
    #   Table 1 (class js-fight-table): Per-round totals (10 cols)
    #   Table 2 (no class): Sig strikes totals (9 cols)
    #   Table 3 (class js-fight-table): Per-round sig strikes (9 cols)
    all_tables = soup.select("table")
    totals_tables = []      # Tables without js-fight-table class (fight totals)
    per_round_tables = []   # Tables with js-fight-table class (per-round)

    for table in all_tables:
        classes = table.get("class", [])
        tbody = table.select_one("tbody")
        if not tbody:
            continue
        if "js-fight-table" in classes:
            per_round_tables.append(tbody)
        else:
            totals_tables.append(tbody)

    # Parse fight totals (Table 0 = totals, Table 2 = sig strikes breakdown)
    if len(totals_tables) >= 1:
        totals_rows = totals_tables[0].select("tr")
        sig_totals_rows = totals_tables[1].select("tr") if len(totals_tables) > 1 else []
        result["totals"] = _parse_totals_table(totals_rows, sig_totals_rows)

    # Parse per-round stats (Table 1 = round totals, Table 3 = round sig strikes)
    if len(per_round_tables) >= 1:
        round_totals_rows = per_round_tables[0].select("tr")
        round_sig_rows = per_round_tables[1].select("tr") if len(per_round_tables) > 1 else []
        result["rounds"] = _parse_round_tables(round_totals_rows, round_sig_rows)

    return result


def _parse_totals_table(
    totals_rows: list[Tag], sig_rows: list[Tag]
) -> list[dict[str, Any]]:
    """Parse the fight totals tables (Totals + Significant Strikes).

    Totals columns: Fighter, KD, Sig.Str., Sig.Str.%, Total Str., TD, TD%, Sub.Att, Rev., Ctrl
    Sig Strikes columns: Fighter, Sig.Str, Sig.Str.%, Head, Body, Leg, Distance, Clinch, Ground
    """
    fighters_stats = []

    # Process the totals table — each row has 2 <p> tags per cell (one per fighter)
    if not totals_rows:
        return fighters_stats

    # Find the data row (skip header)
    data_row = None
    for row in totals_rows:
        cols = row.select("td")
        if len(cols) >= 9:
            data_row = row
            break

    if not data_row:
        return fighters_stats

    cols = data_row.select("td")
    # Each td has 2 <p> tags (one per fighter)
    for fighter_idx in range(2):
        stats: dict[str, Any] = {}

        def _get_col_text(col_idx: int) -> str:
            if col_idx >= len(cols):
                return ""
            paragraphs = cols[col_idx].select("p")
            if fighter_idx < len(paragraphs):
                return clean_text(paragraphs[fighter_idx].get_text())
            return ""

        # Col 0: Fighter name (skip)
        # Col 1: KD
        kd_text = _get_col_text(1)
        stats["knockdowns"] = int(kd_text) if kd_text.isdigit() else 0

        # Col 2: Sig. Str. (X of Y)
        sig_str = _get_col_text(2)
        stats["sig_strikes_landed"], stats["sig_strikes_attempted"] = parse_stat_pair(sig_str)

        # Col 3: Sig. Str. %
        stats["sig_strike_pct"] = parse_pct(_get_col_text(3))

        # Col 4: Total Str. (X of Y)
        total_str = _get_col_text(4)
        stats["total_strikes_landed"], stats["total_strikes_attempted"] = parse_stat_pair(total_str)

        # Col 5: TD (X of Y)
        td_str = _get_col_text(5)
        stats["takedowns_landed"], stats["takedowns_attempted"] = parse_stat_pair(td_str)

        # Col 6: TD %
        stats["takedown_pct"] = parse_pct(_get_col_text(6))

        # Col 7: Sub. Att.
        sub_text = _get_col_text(7)
        stats["submission_attempts"] = int(sub_text) if sub_text.isdigit() else 0

        # Col 8: Rev.
        rev_text = _get_col_text(8)
        stats["reversals"] = int(rev_text) if rev_text.isdigit() else 0

        # Col 9: Ctrl
        ctrl_text = _get_col_text(9)
        stats["control_time_seconds"] = parse_control_time(ctrl_text)

        fighters_stats.append(stats)

    # Now merge significant strikes breakdown
    if sig_rows:
        sig_data_row = None
        for row in sig_rows:
            cols = row.select("td")
            if len(cols) >= 9:
                sig_data_row = row
                break

        if sig_data_row:
            sig_cols = sig_data_row.select("td")
            for fighter_idx in range(2):
                if fighter_idx >= len(fighters_stats):
                    break

                def _get_sig_col_text(col_idx: int) -> str:
                    if col_idx >= len(sig_cols):
                        return ""
                    paragraphs = sig_cols[col_idx].select("p")
                    if fighter_idx < len(paragraphs):
                        return clean_text(paragraphs[fighter_idx].get_text())
                    return ""

                # Col 3: Head (X of Y)
                h = parse_stat_pair(_get_sig_col_text(3))
                fighters_stats[fighter_idx]["head_strikes_landed"] = h[0]
                fighters_stats[fighter_idx]["head_strikes_attempted"] = h[1]

                # Col 4: Body
                b = parse_stat_pair(_get_sig_col_text(4))
                fighters_stats[fighter_idx]["body_strikes_landed"] = b[0]
                fighters_stats[fighter_idx]["body_strikes_attempted"] = b[1]

                # Col 5: Leg
                lg = parse_stat_pair(_get_sig_col_text(5))
                fighters_stats[fighter_idx]["leg_strikes_landed"] = lg[0]
                fighters_stats[fighter_idx]["leg_strikes_attempted"] = lg[1]

                # Col 6: Distance
                d = parse_stat_pair(_get_sig_col_text(6))
                fighters_stats[fighter_idx]["distance_strikes_landed"] = d[0]
                fighters_stats[fighter_idx]["distance_strikes_attempted"] = d[1]

                # Col 7: Clinch
                c = parse_stat_pair(_get_sig_col_text(7))
                fighters_stats[fighter_idx]["clinch_strikes_landed"] = c[0]
                fighters_stats[fighter_idx]["clinch_strikes_attempted"] = c[1]

                # Col 8: Ground
                g = parse_stat_pair(_get_sig_col_text(8))
                fighters_stats[fighter_idx]["ground_strikes_landed"] = g[0]
                fighters_stats[fighter_idx]["ground_strikes_attempted"] = g[1]

    return fighters_stats


def _parse_round_tables(
    round_totals_rows: list[Tag], round_sig_rows: list[Tag]
) -> list[dict[str, Any]]:
    """Parse per-round stats tables.

    Each round is a separate row with the same column structure as totals.
    Returns list of dicts with fighter_idx and round_num.
    """
    rounds = []

    # Skip header row, each subsequent row = one round
    data_rows = [r for r in round_totals_rows if len(r.select("td")) >= 9]

    sig_data_rows = []
    if round_sig_rows:
        sig_data_rows = [r for r in round_sig_rows if len(r.select("td")) >= 9]

    for round_idx, row in enumerate(data_rows):
        round_num = round_idx + 1
        cols = row.select("td")

        for fighter_idx in range(2):
            stats: dict[str, Any] = {"round_num": round_num, "fighter_idx": fighter_idx}

            def _get_col_text(col_idx: int) -> str:
                if col_idx >= len(cols):
                    return ""
                paragraphs = cols[col_idx].select("p")
                if fighter_idx < len(paragraphs):
                    return clean_text(paragraphs[fighter_idx].get_text())
                return ""

            kd_text = _get_col_text(1)
            stats["knockdowns"] = int(kd_text) if kd_text.isdigit() else 0

            sig_str = _get_col_text(2)
            stats["sig_strikes_landed"], stats["sig_strikes_attempted"] = parse_stat_pair(sig_str)

            total_str = _get_col_text(4)
            stats["total_strikes_landed"], stats["total_strikes_attempted"] = parse_stat_pair(total_str)

            td_str = _get_col_text(5)
            stats["takedowns_landed"], stats["takedowns_attempted"] = parse_stat_pair(td_str)

            sub_text = _get_col_text(7)
            stats["submission_attempts"] = int(sub_text) if sub_text.isdigit() else 0

            rev_text = _get_col_text(8)
            stats["reversals"] = int(rev_text) if rev_text.isdigit() else 0

            ctrl_text = _get_col_text(9)
            stats["control_time_seconds"] = parse_control_time(ctrl_text)

            # Defaults for sig strikes breakdown (will be filled from sig table)
            for key in ("head_strikes_landed", "head_strikes_attempted",
                        "body_strikes_landed", "body_strikes_attempted",
                        "leg_strikes_landed", "leg_strikes_attempted",
                        "distance_strikes_landed", "distance_strikes_attempted",
                        "clinch_strikes_landed", "clinch_strikes_attempted",
                        "ground_strikes_landed", "ground_strikes_attempted"):
                stats[key] = 0

            rounds.append(stats)

    # Merge significant strikes per round
    for round_idx, row in enumerate(sig_data_rows):
        sig_cols = row.select("td")
        for fighter_idx in range(2):
            # Find matching round entry
            match_idx = round_idx * 2 + fighter_idx
            if match_idx >= len(rounds):
                break

            def _get_sig_col_text(col_idx: int) -> str:
                if col_idx >= len(sig_cols):
                    return ""
                paragraphs = sig_cols[col_idx].select("p")
                if fighter_idx < len(paragraphs):
                    return clean_text(paragraphs[fighter_idx].get_text())
                return ""

            h = parse_stat_pair(_get_sig_col_text(3))
            rounds[match_idx]["head_strikes_landed"] = h[0]
            rounds[match_idx]["head_strikes_attempted"] = h[1]

            b = parse_stat_pair(_get_sig_col_text(4))
            rounds[match_idx]["body_strikes_landed"] = b[0]
            rounds[match_idx]["body_strikes_attempted"] = b[1]

            lg = parse_stat_pair(_get_sig_col_text(5))
            rounds[match_idx]["leg_strikes_landed"] = lg[0]
            rounds[match_idx]["leg_strikes_attempted"] = lg[1]

            d = parse_stat_pair(_get_sig_col_text(6))
            rounds[match_idx]["distance_strikes_landed"] = d[0]
            rounds[match_idx]["distance_strikes_attempted"] = d[1]

            c = parse_stat_pair(_get_sig_col_text(7))
            rounds[match_idx]["clinch_strikes_landed"] = c[0]
            rounds[match_idx]["clinch_strikes_attempted"] = c[1]

            g = parse_stat_pair(_get_sig_col_text(8))
            rounds[match_idx]["ground_strikes_landed"] = g[0]
            rounds[match_idx]["ground_strikes_attempted"] = g[1]

    return rounds


# ---------------------------------------------------------------------------
# Fighter Detail
# ---------------------------------------------------------------------------

def scrape_fighter_details(fighter_url: str) -> dict[str, Any]:
    """Scrape physical stats for a fighter from their detail page."""
    soup = fetch_page(fighter_url)

    fighter_id = extract_id_from_url(fighter_url)
    name_el = soup.select_one("span.b-content__title-highlight")
    name = clean_text(name_el.get_text()) if name_el else ""

    nickname_el = soup.select_one("p.b-content__Nickname")
    nickname = clean_text(nickname_el.get_text()) if nickname_el else None
    if nickname and nickname == '""':
        nickname = None

    info: dict[str, Any] = {
        "fighter_id": fighter_id,
        "name": name,
        "nickname": nickname,
        "height_inches": None,
        "reach_inches": None,
        "stance": None,
        "dob": None,
        "url": fighter_url,
    }

    # Physical stats are in <li> items within the info box
    info_items = soup.select("li.b-list__box-list-item")
    for item in info_items:
        text = clean_text(item.get_text())
        if "Height:" in text:
            val = text.split("Height:")[-1].strip()
            info["height_inches"] = parse_height_to_inches(val)
        elif "Reach:" in text:
            val = text.split("Reach:")[-1].strip()
            info["reach_inches"] = parse_reach_to_inches(val)
        elif "STANCE:" in text.upper():
            val = text.split(":")[-1].strip()
            if val and val != "--":
                info["stance"] = val
        elif "DOB:" in text.upper():
            val = text.split(":")[-1].strip()
            if val and val != "--":
                info["dob"] = _parse_fighter_dob(val)

    return info


def _parse_fighter_dob(dob_str: str) -> Optional[str]:
    """Parse fighter DOB to ISO format."""
    import datetime
    dob_str = dob_str.strip()
    for fmt in ("%b %d, %Y", "%B %d, %Y"):
        try:
            dt = datetime.datetime.strptime(dob_str, fmt)
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None
