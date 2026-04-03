"""Composite cardio index score (0-100) for each fighter."""

from typing import Any, Optional

import numpy as np

from cardio.per_round_decay import compute_round_decay_curves


def compute_cardio_index(
    conn: Any,
    fighter_id: str,
    before_date: str,
) -> Optional[float]:
    """Compute a composite cardio index (0-100) for a fighter.

    Higher = better cardio (maintains output across rounds).
    Lower = fades badly in later rounds.

    Components (weighted):
        - Striking output decay rate (40%): R3/R1 ratio
        - Accuracy decay rate (20%): maintains accuracy
        - Absorption spike (20%): getting hit more = fading
        - TD output decay (20%): stops wrestling = gassed

    All components are clipped to [0.5, 1.5] then scaled to [0, 100].
    A value of 1.0 (no decay) = 50. Above 1.0 = improves in later rounds.
    """
    curves = compute_round_decay_curves(conn, fighter_id, before_date)
    if curves is None:
        return None

    striking_decay = np.clip(curves.get("striking_decay_rate", 1.0), 0.3, 1.5)
    accuracy_decay = np.clip(curves.get("accuracy_decay_rate", 1.0), 0.3, 1.5)

    # Absorption spike is inverted (higher = worse)
    absorption = curves.get("absorption_spike", 1.0)
    absorption_score = np.clip(2.0 - absorption, 0.3, 1.5)

    # TD decay
    td_rounds = curves.get("td_per_round", [])
    if len(td_rounds) >= 2 and td_rounds[0] > 0:
        td_decay = np.clip(td_rounds[-1] / td_rounds[0], 0.3, 1.5)
    else:
        td_decay = 1.0

    # Weighted composite
    composite = (
        0.40 * striking_decay
        + 0.20 * accuracy_decay
        + 0.20 * absorption_score
        + 0.20 * td_decay
    )

    # Scale from [0.3, 1.5] to [0, 100]
    index = (composite - 0.3) / (1.5 - 0.3) * 100
    return np.clip(index, 0, 100)
