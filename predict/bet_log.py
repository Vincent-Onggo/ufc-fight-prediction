"""Persistent log of recommended bets, deduped across re-scores.

A bet's identity is (event, fight, side, line) — odds-agnostic. Re-scoring the
same card with updated odds appends to the bet's history rather than creating
a duplicate entry.
"""

import json
import os
from datetime import datetime
from typing import Any

import config
from predict.kelly import compute_edge, no_vig_probabilities


def _bet_key(event: str, fight: str, side: str, line: str) -> str:
    return f"{event}|{fight}|{side}|{line}"


def _extract_bets(event_name: str, predictions: list[dict]) -> list[dict]:
    bets = []
    for pred in predictions:
        pred_over = pred.get("pred_over_prob", 0.5)
        book_over_odds = pred.get("book_over_odds")
        book_under_odds = pred.get("book_under_odds")
        # No odds → no bet. Defaulting to -110/-110 would fabricate a
        # 0.5/0.5 no-vig prior and manufacture phantom edges.
        if book_over_odds is None or book_under_odds is None:
            continue
        p_over_nv, p_under_nv = no_vig_probabilities(book_over_odds, book_under_odds)

        over_edge = compute_edge(pred_over, p_over_nv)
        under_edge = compute_edge(1 - pred_over, p_under_nv)

        line = pred.get("book_line", "O/U 2.5").replace("O/U ", "")

        if over_edge > config.EDGE_THRESHOLD:
            bets.append({
                "event": event_name,
                "fight": pred["fight"],
                "side": "OVER",
                "line": line,
                "odds": book_over_odds,
                "book_over_odds": book_over_odds,
                "book_under_odds": book_under_odds,
                "placement_no_vig_prob": round(float(p_over_nv), 6),
                "edge": round(float(over_edge), 4),
                "model_prob": round(float(pred_over), 4),
            })
        elif under_edge > config.EDGE_THRESHOLD:
            bets.append({
                "event": event_name,
                "fight": pred["fight"],
                "side": "UNDER",
                "line": line,
                "odds": book_under_odds,
                "book_over_odds": book_over_odds,
                "book_under_odds": book_under_odds,
                "placement_no_vig_prob": round(float(p_under_nv), 6),
                "edge": round(float(under_edge), 4),
                "model_prob": round(float(1 - pred_over), 4),
            })
    return bets


def record_bets(event_name: str, predictions: list[dict], log_path: str | None = None) -> dict:
    """Upsert recommended bets into the persistent log.

    Returns a summary dict: {"new": N, "updated": M, "log_path": path}.
    """
    if log_path is None:
        log_path = os.path.join(config.DATA_DIR, "bet_log.json")

    if os.path.exists(log_path):
        with open(log_path) as f:
            log = json.load(f)
    else:
        log = {"bets": {}}

    # Backwards-compatibility: convert list-form to dict-form keyed by bet_key
    if isinstance(log.get("bets"), list):
        log = {"bets": {b["key"]: b for b in log["bets"]}}

    bets_by_key: dict[str, Any] = log["bets"]

    new_bets = _extract_bets(event_name, predictions)
    now = datetime.now().isoformat(timespec="seconds")

    new_count = 0
    updated_count = 0

    for bet in new_bets:
        key = _bet_key(bet["event"], bet["fight"], bet["side"], bet["line"])
        history_entry = {
            "timestamp": now,
            "odds": bet["odds"],
            "book_over_odds": bet["book_over_odds"],
            "book_under_odds": bet["book_under_odds"],
            "placement_no_vig_prob": bet["placement_no_vig_prob"],
            "edge": bet["edge"],
            "model_prob": bet["model_prob"],
        }

        if key in bets_by_key:
            entry = bets_by_key[key]
            entry["last_seen"] = now
            entry["current_odds"] = bet["odds"]
            entry["current_edge"] = bet["edge"]
            entry["current_model_prob"] = bet["model_prob"]
            # Keep latest both-side odds + no-vig prob accessible at top level.
            entry["current_book_over_odds"] = bet["book_over_odds"]
            entry["current_book_under_odds"] = bet["book_under_odds"]
            entry["current_no_vig_prob"] = bet["placement_no_vig_prob"]
            entry.setdefault("history", []).append(history_entry)
            updated_count += 1
        else:
            bets_by_key[key] = {
                "key": key,
                "event": bet["event"],
                "fight": bet["fight"],
                "side": bet["side"],
                "line": bet["line"],
                "first_seen": now,
                "last_seen": now,
                "current_odds": bet["odds"],
                "current_book_over_odds": bet["book_over_odds"],
                "current_book_under_odds": bet["book_under_odds"],
                "current_no_vig_prob": bet["placement_no_vig_prob"],
                "current_edge": bet["edge"],
                "current_model_prob": bet["model_prob"],
                "result": None,
                "history": [history_entry],
            }
            new_count += 1

    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)

    return {"new": new_count, "updated": updated_count, "log_path": log_path}
