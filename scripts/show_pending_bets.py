"""Print a one-line summary of open bets as a Claude Code hook system message.

Reads ``data/bet_log.json`` and emits JSON to stdout in the shape Claude
Code expects from a SessionStart hook (``{"systemMessage": "..."}``).
Silent when no log exists or all bets are resolved.
"""

from __future__ import annotations

import json
import os
import sys


def main() -> int:
    log_path = os.path.join(os.getcwd(), "data", "bet_log.json")
    if not os.path.exists(log_path):
        return 0  # No log → silent

    try:
        with open(log_path) as f:
            log = json.load(f)
    except (OSError, json.JSONDecodeError):
        return 0  # Don't break sessions over a broken log

    bets = log.get("bets", {})
    pending = [b for b in bets.values() if b.get("result") is None]
    total = len(bets)

    if not pending:
        if total > 0:
            print(json.dumps({
                "systemMessage": f"📋 Bet log: all {total} bets resolved."
            }))
        return 0

    # Build a compact summary, capped to 10 entries so the banner stays
    # scannable on cards with lots of pending plays.
    lines: list[str] = []
    for b in pending[:10]:
        event = b.get("event", "?")
        fight = b.get("fight", "?")
        side = b.get("side", "?")
        line = b.get("line", "")
        odds = b.get("current_odds", "?")
        lines.append(f"  • {event} — {fight}: {side} {line} @ {odds}")
    if len(pending) > 10:
        lines.append(f"  • … and {len(pending) - 10} more")

    msg = f"📋 {len(pending)} of {total} bets pending:\n" + "\n".join(lines)
    print(json.dumps({"systemMessage": msg}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
