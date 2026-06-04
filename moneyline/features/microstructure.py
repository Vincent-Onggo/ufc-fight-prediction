"""Market microstructure features for moneyline modeling.

Backed by the historical opener / T-24h / close snapshots written to
``odds_moneyline`` by ``scripts.backfill_bfo_movement``. Per fight we
expose:

    * open_to_close_drift_fav  — Δ no-vig P(favorite) from open to close
    * t24h_to_close_drift_fav  — Δ no-vig P(favorite) from T-24h to close
    * line_movement_magnitude  — |open_to_close_drift_fav|
    * has_movement_data        — 1 / 0 indicator (so trees can route the
                                  no-data branch without dropping rows)

Sign convention: positive drift means the *closing* favorite became more
favored over time (line steam toward the fav). Negative drift means the
underdog gained ground.

Open or T-24h missing → drift = 0, has_movement_data = 0. We do not
NaN-poison the column because the caller blends with non-microstructure
features and we want those rows to stay in the matrix.

NULL RESULT — DO NOT ADD TO PRODUCTION PRESET (2026-05-09):
    WF A/B (`scripts/wf_drift_features_ab.py`, 9 quarterly windows from
    2024-01-01, 925/1970 rows with movement data, results archived in
    `data/wf_drift_ab.json`):

        fundamentals       : Brier 0.2025  log-loss 0.5929  ECE 0.1095
        fundamentals+drift : Brier 0.2058  log-loss 0.6001  ECE 0.0958

        Paired Brier delta = +0.0034 (B worse), |z| = 1.83 in the wrong
        direction. B beat A in only 2/9 windows.

    Likely reason: ``p_fav_no_vig`` (close) already encodes the
    destination of the line move; the path getting there carries no
    additional Brier-relevant information once the destination is
    known. ECE marginally improved (−1.4 pp) — the features carry some
    calibration signal — but not enough to overcome the Brier hit.

    Same pattern as the elo (2026-04-26) and fight-context (2026-04-22)
    ablations: features that fail the WF Brier-improvement bar do not
    earn a place in production presets even if they look promising on
    test-set or calibration metrics. The ``full`` preset retains these
    columns so future ablations / sharper-book reruns can re-test
    without restructuring callers, but the production model in
    ``train_moneyline.py`` should stay on ``fundamentals``.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from database.db import get_connection, get_moneyline_open_close


_FEATURE_COLS = [
    "open_to_close_drift_fav",
    "t24h_to_close_drift_fav",
    "line_movement_magnitude",
    "has_movement_data",
]


def feature_columns() -> list[str]:
    """Microstructure feature columns provided by this module."""
    return list(_FEATURE_COLS)


def _load_snapshot_map(conn) -> dict[str, dict[str, Any]]:
    """Return fight_id -> {open: {...}, t24h: {...}, close: {...}}."""
    return get_moneyline_open_close(conn)


def _drift_for_fight(
    fav_id: str,
    fight_snaps: dict[str, Any],
    open_key: str,
) -> tuple[float, int]:
    """Return (Δ p_fav from `open_key` to close, 1 if both present else 0).

    Sign convention: positive = closing-favorite gained probability mass
    between the ``open_key`` snapshot and the close.
    """
    snap_a = fight_snaps.get(open_key)
    snap_c = fight_snaps.get("close")
    if snap_a is None or snap_c is None:
        return 0.0, 0

    def _p_fav(snap: dict[str, Any]) -> float | None:
        if snap["fighter1_id"] == fav_id:
            return snap["p1_no_vig"]
        if snap["fighter2_id"] == fav_id:
            return snap["p2_no_vig"]
        return None

    p_a = _p_fav(snap_a)
    p_c = _p_fav(snap_c)
    if p_a is None or p_c is None:
        return 0.0, 0
    return float(p_c - p_a), 1


def add_microstructure_features(oriented: pd.DataFrame) -> pd.DataFrame:
    """Attach drift features to the oriented frame.

    ``oriented`` must already have ``fight_id`` and ``favorite_id``
    columns (the standard output of ``moneyline.orientation``).
    """
    conn = get_connection()
    try:
        snap_map = _load_snapshot_map(conn)
    finally:
        conn.close()

    open_drift: list[float] = []
    t24h_drift: list[float] = []
    has_data: list[int] = []

    for fight_id, fav_id in zip(
        oriented["fight_id"].to_list(),
        oriented["favorite_id"].to_list(),
    ):
        snaps = snap_map.get(fight_id, {})
        d_open, has_open = _drift_for_fight(fav_id, snaps, "open")
        d_t24h, has_t24h = _drift_for_fight(fav_id, snaps, "t24h")
        open_drift.append(d_open)
        # If T-24h is unavailable, fall back to the open-to-close drift
        # so the column still carries some signal rather than zero.
        t24h_drift.append(d_t24h if has_t24h else d_open)
        has_data.append(int(has_open))

    out = oriented.copy()
    out["open_to_close_drift_fav"] = open_drift
    out["t24h_to_close_drift_fav"] = t24h_drift
    out["line_movement_magnitude"] = [abs(d) for d in open_drift]
    out["has_movement_data"] = has_data
    return out
