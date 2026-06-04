"""Market (sportsbook) features for the O/U model.

Pulls per-fight over/under odds from ``odds_rounds`` and emits de-vigged
market-implied probabilities plus derived features. The market is the
single strongest external signal for a prediction model — closing prices
aggregate the views of sharp money, and are usually hard to beat without
explicitly modeling them as inputs.

All features are prefixed ``market_`` so imputation logic can treat them
as optional — fights with no odds should emit NaN (XGBoost/LightGBM
handle missing values natively) rather than being silently filled with
weight-class means, which would fabricate a "book thinks it's 50/50"
signal for every historical fight that lacks odds.
"""

import sqlite3
from typing import Any

from predict.kelly import no_vig_probabilities


LINE_TYPE_TO_THRESHOLD = {
    "over_under_1.5": 1.5,
    "over_under_2.5": 2.5,
    "over_under_3.5": 3.5,
    "over_under_4.5": 4.5,
}


def compute_market_features(
    conn: sqlite3.Connection, fight_id: str
) -> dict[str, Any]:
    """Return market-derived features for a fight.

    Features (all ``market_*`` prefix, all ``None`` when no odds exist):

    * ``market_p_over_{line}`` — de-vigged P(over the line).
    * ``market_has_any_odds`` — 1 if any O/U line exists for this fight.
    * ``market_main_line`` — the 2.5 line's de-vigged P(over), replicated
      for convenience (this is the most-populated line).
    * ``market_line_count`` — how many O/U lines exist for this fight.
    """
    rows = conn.execute(
        """SELECT line_type, over_odds, under_odds
             FROM odds_rounds
            WHERE fight_id = ?""",
        (fight_id,),
    ).fetchall()

    out: dict[str, Any] = {
        "market_p_over_1_5": None,
        "market_p_over_2_5": None,
        "market_p_over_3_5": None,
        "market_p_over_4_5": None,
        "market_has_any_odds": 0,
        "market_line_count": 0,
    }

    if not rows:
        return out

    out["market_has_any_odds"] = 1
    out["market_line_count"] = len(rows)

    for r in rows:
        r = dict(r)
        line_type = r["line_type"]
        threshold = LINE_TYPE_TO_THRESHOLD.get(line_type)
        if threshold is None:
            continue
        over = r["over_odds"]
        under = r["under_odds"]
        if over is None or under is None:
            continue
        p_over, _ = no_vig_probabilities(over, under)
        key = f"market_p_over_{str(threshold).replace('.', '_')}"
        out[key] = p_over

    return out


def get_market_feature_columns() -> list[str]:
    """Return the list of market feature column names.

    Used by training / imputation code to identify which columns should
    be exempt from weight-class mean-filling.
    """
    return [
        "market_p_over_1_5",
        "market_p_over_2_5",
        "market_p_over_3_5",
        "market_p_over_4_5",
        "market_has_any_odds",
        "market_line_count",
    ]
