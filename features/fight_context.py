"""Fight-context features: card position, main event, gender, title-fight proxy.

Emits a small set of features that describe the *context* of a fight on the
card, not the fighters themselves. These proxy for how much hype / stakes /
training camp a fight had, which turns out to meaningfully shift duration
distributions:

    - 5-round main events on numbered PPVs are typically 20-30 % longer
      than 3-round prelims even after controlling for fighter stats.
    - Women's fights have different finish-rate distributions than men's.
    - Later card positions (higher-profile fights) skew toward longer bouts.

The DB column ``fights.is_title_fight`` is 100 % zero (scraper never fires),
so we derive a heuristic ``is_title_fight_proxy`` from event naming and
structural features instead.

Callers supply a per-event context dict (``fights_on_card``, ``event_name``)
so the fight-level builder can avoid a DB round-trip per row.
"""

from __future__ import annotations

import re
from typing import Any


FEATURE_COLUMNS = [
    "is_5_round",
    "is_womens",
    "card_position",
    "card_position_pct",
    "fights_on_card",
    "is_numbered_ppv",
    "is_title_fight_proxy",
]


def get_fight_context_feature_columns() -> list[str]:
    return list(FEATURE_COLUMNS)


_NUMBERED_RE = re.compile(r"^UFC\s+\d+\b")


def compute_fight_context_features(
    fight: dict,
    event_name: str | None,
    fights_on_card: int | None,
) -> dict[str, Any]:
    """Compute context features for a single fight.

    Args:
        fight: Fight row dict from the DB (must contain ``scheduled_rounds``,
            ``is_main_event``, ``card_position``, ``weight_class``).
        event_name: The event's display name (for numbered-PPV detection).
        fights_on_card: Total fights on the event's card.

    Returns:
        Dict of feature name → value. Missing inputs produce ``None`` / 0
        so tree models route missingness natively.
    """
    scheduled_rounds = fight.get("scheduled_rounds") or 3
    weight_class = (fight.get("weight_class") or "").strip()
    is_main_event = int(fight.get("is_main_event") or 0)
    card_position = fight.get("card_position")

    is_5_round = 1 if int(scheduled_rounds) == 5 else 0
    is_womens = 1 if weight_class.lower().startswith("women") else 0
    is_numbered_ppv = 1 if (event_name and _NUMBERED_RE.match(event_name)) else 0

    # Heuristic: UFCStats' is_title_fight column is empty. Title fights are
    # approximately = main event of a numbered UFC PPV with 5 rounds
    # scheduled. This catches title-fight main events and misses co-main
    # titles (~10 % false negatives), but is far cleaner than leaving the
    # signal unused.
    is_title_fight_proxy = (
        1 if (is_main_event and is_5_round and is_numbered_ppv) else 0
    )

    if fights_on_card and card_position is not None:
        card_position_pct = float(card_position) / float(fights_on_card)
    else:
        card_position_pct = None

    return {
        "is_5_round": is_5_round,
        "is_womens": is_womens,
        "card_position": int(card_position) if card_position is not None else None,
        "card_position_pct": card_position_pct,
        "fights_on_card": int(fights_on_card) if fights_on_card else None,
        "is_numbered_ppv": is_numbered_ppv,
        "is_title_fight_proxy": is_title_fight_proxy,
    }
