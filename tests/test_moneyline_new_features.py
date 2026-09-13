"""Sanity + leakage tests for the post-V1 feature additions.

These modules are documented as null results in production but the
builders are real infrastructure (used by the A/B grid in
``scripts/ab_new_features.py`` and by future experiments). The tests
pin the invariants:

    * EB shrinkage produces values within [0,1] and converges to the
      population prior at n=0 and to the raw rate at n>>κ.
    * Recent-form snapshots are strictly pre-fight (first row per
      fighter has last3_n=0).
    * 5-round interaction column equals zero whenever scheduled_rounds
      != 5 and equals age_above_inflection_<side> otherwise.
    * Last-3 winrate at debutants converges to the prior 0.5.
"""

from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd
import pytest

import config
from moneyline.features.method import (
    EB_PRIORS, EB_PRIOR_STRENGTH, _eb_shrink, build_method_features,
)
from moneyline.features.recent_form import (
    EB_LAST3_PRIOR_MEAN, build_recent_form_features,
)


# ---------- EB shrinkage --------------------------------------------------


def test_eb_shrink_at_zero_n_returns_prior() -> None:
    """At n=0, _eb_shrink(0, 0, μ) must equal μ."""
    for mu in (0.1, 0.2, 0.3, 0.5):
        assert abs(_eb_shrink(0, 0, mu) - mu) < 1e-12


def test_eb_shrink_converges_to_raw_at_large_n() -> None:
    """At n >> κ, the shrunk estimate approaches the raw rate."""
    for raw in (0.10, 0.30, 0.55):
        n = 1000
        count = int(raw * n)
        shrunk = _eb_shrink(count, n, prior_mean=0.5,
                            prior_strength=EB_PRIOR_STRENGTH)
        assert abs(shrunk - raw) < 0.02


def test_eb_shrink_bounded_in_unit_interval() -> None:
    for k in (1, 5, 8, 20):
        for n in (0, 3, 10, 100):
            for c in range(0, n + 1):
                for mu in (0.05, 0.5, 0.95):
                    val = _eb_shrink(c, n, mu, prior_strength=k)
                    assert 0.0 <= val <= 1.0


@pytest.mark.requires_db
def test_method_features_debutant_rates_equal_prior() -> None:
    """First fight for each fighter should have shrunk rate = population prior."""
    m = build_method_features(use_shrinkage=True)
    counts = m.groupby("fighter_id").size()
    multi = counts[counts >= 3].index
    if len(multi) == 0:
        pytest.skip("Need DB with fighters of ≥3 fights")
    for fid in multi[:5]:
        sub = m[m["fighter_id"] == fid].sort_values("event_date")
        first = sub.iloc[0]
        assert first["n_career_fights"] == 0
        assert abs(first["career_ko_rate"] - EB_PRIORS["career_ko_rate"]) < 1e-9
        assert abs(first["career_sub_rate"] - EB_PRIORS["career_sub_rate"]) < 1e-9
        assert abs(first["career_finish_rate"]
                   - EB_PRIORS["career_finish_rate"]) < 1e-9


@pytest.mark.requires_db
def test_method_features_no_shrinkage_path_returns_nan_at_zero() -> None:
    """`use_shrinkage=False` keeps the legacy NaN-at-debut behavior."""
    m = build_method_features(use_shrinkage=False)
    counts = m.groupby("fighter_id").size()
    multi = counts[counts >= 3].index
    if len(multi) == 0:
        pytest.skip("Need DB with fighters of ≥3 fights")
    for fid in multi[:3]:
        sub = m[m["fighter_id"] == fid].sort_values("event_date")
        first = sub.iloc[0]
        assert pd.isna(first["career_ko_rate"])
        assert pd.isna(first["career_finish_rate"])


# ---------- Recent-form invariants ----------------------------------------


@pytest.mark.requires_db
def test_recent_form_first_fight_n_zero() -> None:
    """First chronological fight per fighter has last3_n = 0."""
    rf = build_recent_form_features()
    counts = rf.groupby("fighter_id").size()
    multi = counts[counts >= 5].index
    if len(multi) == 0:
        pytest.skip("Need DB with fighters of ≥5 fights")
    for fid in multi[:5]:
        sub = rf[rf["fighter_id"] == fid].sort_values("event_date")
        first = sub.iloc[0]
        assert first["last3_n"] == 0
        # winrate at n=0 should be the prior 0.5 (EB-shrunk)
        assert abs(first["last3_winrate"] - EB_LAST3_PRIOR_MEAN) < 1e-9


@pytest.mark.requires_db
def test_recent_form_n_advances_monotonically() -> None:
    """last3_n at row i for a fighter is min(i, 3) (or less if some
    intermediate fights were excluded methods)."""
    rf = build_recent_form_features()
    counts = rf.groupby("fighter_id").size()
    multi = counts[counts >= 6].index
    if len(multi) == 0:
        pytest.skip("Need DB with fighters of ≥6 fights")
    for fid in multi[:5]:
        sub = rf[rf["fighter_id"] == fid].sort_values("event_date").reset_index(drop=True)
        for i in range(len(sub)):
            assert 0 <= sub.iloc[i]["last3_n"] <= 3
            if i > 0:
                # Strictly never decreases (deque adds entries each fight)
                assert sub.iloc[i]["last3_n"] >= min(sub.iloc[i - 1]["last3_n"], 3)


@pytest.mark.requires_db
def test_recent_form_winrate_within_bounds() -> None:
    rf = build_recent_form_features()
    wr = rf["last3_winrate"].dropna()
    assert ((wr >= 0) & (wr <= 1)).all()


# ---------- 5-round interaction -------------------------------------------


@pytest.mark.requires_db
def test_5round_flag_correct() -> None:
    """is_5_round == (scheduled_rounds == 5) on every oriented row."""
    from moneyline.features.builder import build_moneyline_feature_matrix
    bundle = build_moneyline_feature_matrix()
    df = bundle.df
    expected = (df["scheduled_rounds"] == 5).astype(int)
    pd.testing.assert_series_equal(
        df["is_5_round"], expected, check_names=False, check_dtype=False,
    )


@pytest.mark.requires_db
def test_5round_interaction_zero_when_3_round() -> None:
    """age_above_inflection_x_5round_* must be 0 on all 3-round fights."""
    from moneyline.features.builder import build_moneyline_feature_matrix
    bundle = build_moneyline_feature_matrix()
    df = bundle.df
    three_round = df[df["scheduled_rounds"] != 5]
    assert (three_round["age_above_inflection_x_5round_fav"] == 0).all()
    assert (three_round["age_above_inflection_x_5round_dog"] == 0).all()


@pytest.mark.requires_db
def test_5round_interaction_equals_age_when_5_round() -> None:
    """On 5-round fights with non-NaN age_above_inflection, the interaction
    column equals the age column."""
    from moneyline.features.builder import build_moneyline_feature_matrix
    bundle = build_moneyline_feature_matrix()
    df = bundle.df
    five_round = df[df["scheduled_rounds"] == 5].dropna(
        subset=["age_above_inflection_fav"]
    )
    if len(five_round) == 0:
        pytest.skip("No 5-round fights with valid age data")
    diff = (five_round["age_above_inflection_x_5round_fav"]
            - five_round["age_above_inflection_fav"]).abs()
    assert (diff < 1e-9).all()
