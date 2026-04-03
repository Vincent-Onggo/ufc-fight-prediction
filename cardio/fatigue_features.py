"""Cardio mismatch features for fight-level feature engineering."""

from typing import Any, Optional

from cardio.cardio_index import compute_cardio_index


def compute_cardio_features(
    conn: Any,
    fighter1_id: str,
    fighter2_id: str,
    before_date: str,
) -> dict[str, Optional[float]]:
    """Compute cardio-related features for a fight.

    Returns:
        Dict with:
            - f1_cardio_index: Fighter 1's cardio score (0-100)
            - f2_cardio_index: Fighter 2's cardio score (0-100)
            - cardio_differential: f1 - f2 (positive = f1 has better cardio)
            - avg_cardio: average of both
            - cardio_mismatch: abs(differential) — large = one fighter fades
    """
    f1_cardio = compute_cardio_index(conn, fighter1_id, before_date)
    f2_cardio = compute_cardio_index(conn, fighter2_id, before_date)

    features: dict[str, Optional[float]] = {
        "f1_cardio_index": f1_cardio,
        "f2_cardio_index": f2_cardio,
    }

    if f1_cardio is not None and f2_cardio is not None:
        features["cardio_differential"] = f1_cardio - f2_cardio
        features["avg_cardio"] = (f1_cardio + f2_cardio) / 2
        features["cardio_mismatch"] = abs(f1_cardio - f2_cardio)
    else:
        features["cardio_differential"] = None
        features["avg_cardio"] = None
        features["cardio_mismatch"] = None

    return features
