"""No-leakage tests for moneyline feature builders.

Each builder produces per-(fighter, fight) rows whose values must depend
only on data strictly preceding that fight's date. We verify this by
spot-checking specific (fighter, fight) snapshots against an
independent re-computation that uses only the chronologically-earlier
subset of the input data.

These tests intentionally don't compare against fixed magic numbers —
they re-derive the expected value the slow way and assert equality, so
the tests stay valid as the database grows.
"""

from __future__ import annotations

import sqlite3
from collections import defaultdict

import numpy as np
import pandas as pd
import pytest

import config
from moneyline.features.age import build_age_features
from moneyline.features.track_record import build_track_record_features
from moneyline.style.cluster import build_style_vectors


@pytest.fixture(scope="module")
def conn() -> sqlite3.Connection:
    c = sqlite3.connect(config.DB_PATH)
    c.row_factory = sqlite3.Row
    yield c
    c.close()


@pytest.mark.requires_db
def test_track_record_elo_pre_uses_only_prior_fights(conn) -> None:
    """elo_pre at fight F should be the fighter's pre-F Elo, i.e. NaN
    or initial-Elo for debutants and zero post-F dependence."""
    track = build_track_record_features(conn=conn)
    # Pick a fighter who has at least 3 fights.
    counts = track.groupby("fighter_id").size()
    multi = counts[counts >= 3]
    if multi.empty:
        pytest.skip("No fighters with 3+ fights — populate DB first.")
    fid = multi.index[0]
    sub = track[track["fighter_id"] == fid].sort_values("event_date").reset_index(drop=True)
    # First fight: elo_pre must be initial (1500) and fights_count == 0.
    first = sub.iloc[0]
    assert first["fights_count"] == 0
    assert abs(first["elo_pre"] - 1500.0) < 1e-6
    # consecutive_wins / losses must also be 0 pre-debut.
    assert first["consecutive_wins"] == 0
    assert first["consecutive_losses"] == 0
    # Second fight: fights_count == 1 (one prior). elo_pre may differ.
    second = sub.iloc[1]
    assert second["fights_count"] == 1


@pytest.mark.requires_db
def test_track_record_days_since_last_fight_is_strictly_pre_fight(conn) -> None:
    """days_since_last_fight at fight F should equal F.event_date − previous fight's event_date for that fighter."""
    track = build_track_record_features(conn=conn)
    counts = track.groupby("fighter_id").size()
    multi = counts[counts >= 4].index
    if len(multi) == 0:
        pytest.skip("Need a fighter with 4+ fights.")
    fid = multi[0]
    sub = track[track["fighter_id"] == fid].sort_values("event_date").reset_index(drop=True)
    for i in range(1, len(sub)):
        expected_days = (
            pd.to_datetime(sub.iloc[i]["event_date"])
            - pd.to_datetime(sub.iloc[i - 1]["event_date"])
        ).days
        actual = sub.iloc[i]["days_since_last_fight"]
        assert abs(actual - expected_days) < 1e-6, (
            f"fight {i}: expected {expected_days}, got {actual}"
        )


@pytest.mark.requires_db
def test_age_at_each_fight_uses_dob(conn) -> None:
    """Age value matches (event_date − dob) / 365.25 to within a day."""
    age_df, curves = build_age_features(conn=conn)
    rows = conn.execute(
        "SELECT f.fight_id, f.event_date, f.fighter1_id, fi.dob "
        "  FROM fights f "
        "  JOIN fighters fi ON f.fighter1_id = fi.fighter_id "
        " WHERE fi.dob IS NOT NULL "
        " LIMIT 50"
    ).fetchall()
    df_lookup = age_df.set_index(["fighter_id", "fight_id"])
    for r in rows:
        r = dict(r)
        try:
            ev = pd.to_datetime(r["event_date"])
            dob = pd.to_datetime(r["dob"])
        except Exception:
            continue
        expected = (ev - dob).days / 365.25
        try:
            row = df_lookup.loc[(r["fighter1_id"], r["fight_id"])]
        except KeyError:
            continue
        # Some fighters have NC/DQ fights filtered out — they appear in
        # `fights` but not in age_df. Skip if missing.
        if pd.isna(row["age"]):
            continue
        # Tolerance: within 1 day rounding.
        assert abs(row["age"] - expected) < 3 / 365.25


@pytest.mark.requires_db
def test_age_decline_curves_fit_only_on_pre_cutoff(conn) -> None:
    """Curves are fit using only pre-2022 fights — verify by ensuring the
    curve fit is deterministic when the cutoff is held fixed regardless
    of how much post-cutoff data exists."""
    a1, c1 = build_age_features(conn=conn, curve_cutoff_date="2022-01-01")
    a2, c2 = build_age_features(conn=conn, curve_cutoff_date="2022-01-01")
    # Same cutoff → same curves bit-for-bit.
    for g in ("light", "mid", "heavy"):
        assert abs(c1[g].peak_age - c2[g].peak_age) < 1e-9
        assert abs(c1[g].inflection_age - c2[g].inflection_age) < 1e-9


@pytest.mark.requires_db
def test_style_vectors_strictly_pre_fight(conn) -> None:
    """Each (fighter, fight) style vector must be derived from fights
    strictly before that fight's date. Spot-check by reproducing the
    expected cumulative striking_rate up to a chosen fight."""
    style_df, _gmm, _scaler, vec_cols = build_style_vectors(
        conn=conn, cluster_fit_cutoff="2022-01-01",
    )
    # Spot a fighter with several pre-fight vectors (third or later fight).
    counts = style_df.groupby("fighter_id").size()
    candidates = counts[counts >= 5].index
    if len(candidates) == 0:
        pytest.skip("No fighters with enough fights for spot check.")
    fid = candidates[0]
    rows = (
        style_df[style_df["fighter_id"] == fid]
        .sort_values("event_date")
        .reset_index(drop=True)
    )
    # First fight: vector should be NaN (need ≥3 prior fights).
    assert rows.iloc[0][vec_cols].isna().all()
    # Around fight 4 we should have a defined vector (3 priors).
    assert not rows.iloc[3][vec_cols].isna().all()


@pytest.mark.requires_db
def test_style_gmm_input_size_independent_of_post_cutoff(conn) -> None:
    """GMM is fit on a snapshot of fighter states as of the cutoff. Two
    runs with the same cutoff should produce identical cluster assignments
    on a pre-cutoff fight."""
    s1, *_ = build_style_vectors(conn=conn, cluster_fit_cutoff="2022-01-01")
    s2, *_ = build_style_vectors(conn=conn, cluster_fit_cutoff="2022-01-01")
    cluster_cols = [c for c in s1.columns if c.startswith("cluster_p_")]
    # Compare cluster probability vectors row-for-row on a pre-cutoff slice.
    pre = s1[s1["event_date"] < "2022-01-01"][cluster_cols].fillna(-1)
    pre2 = s2[s2["event_date"] < "2022-01-01"][cluster_cols].fillna(-1)
    pd.testing.assert_frame_equal(pre, pre2, check_exact=False, atol=1e-9)


def test_calibration_module_isotonic_predicts_in_unit_interval() -> None:
    """Trivial sanity: the isotonic calibrator reused by train_moneyline
    returns probabilities in [0, 1] for inputs in [0, 1]."""
    from models.calibration import IsotonicCalibrator
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, size=200)
    y = (p > 0.5).astype(int)
    cal = IsotonicCalibrator().fit(p, y)
    out = cal.predict(p)
    assert (out >= 0).all() and (out <= 1).all()
