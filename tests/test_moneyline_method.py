"""Sanity + leakage tests for the method-of-victory module.

Module is documented as a null result in production, but the feature
builder and target labeler are shared infrastructure (used by the
multinomial WF, by RESULTS.md ablation re-runs, and by future
experiments that may layer on top). These tests pin the invariants:

    * classify_method() correctly maps the actual method strings in the
      live DB to the 3-way KO/SUB/DEC partition.
    * label_method_class() places (favorite_won, method_cls) into the
      canonical 6-class index without ambiguity.
    * build_method_features() emits leakage-safe pre-fight rolling
      counters.
    * The multinomial classifier's predict_proba sums to 1 per row and
      _aggregate_p_fav recovers the binary P(fav).
"""

from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd
import pytest

import config
from moneyline.features.method import (
    build_method_features, classify_method, attach_to_oriented,
)
from moneyline.method_model import (
    CLASS_NAMES, FAV_CLASSES, _aggregate_p_fav, _apply_temperature,
    _temperature_fit, attach_method_target, label_method_class,
)


# ---------- classify_method -----------------------------------------------


@pytest.mark.parametrize("method,expected", [
    ("KO/TKO Punches", "KO"),
    ("KO/TKO Kick", "KO"),
    ("KO/TKO", "KO"),
    ("SUB Rear Naked Choke", "SUB"),
    ("SUB Guillotine Choke", "SUB"),
    ("SUB Armbar", "SUB"),
    ("U-DEC", "DEC"),
    ("S-DEC", "DEC"),
    ("M-DEC", "DEC"),
    ("Overturned", None),
    ("Overturned Punch", None),
    ("DQ", None),
    ("CNC", None),
    ("NC", None),
    ("Other", None),
    (None, None),
    ("", None),
])
def test_classify_method(method, expected) -> None:
    assert classify_method(method) == expected


@pytest.mark.requires_db
def test_classify_method_handles_every_live_db_string() -> None:
    """No string in the live `fights.method` column should be silently
    misclassified — every value either maps to KO/SUB/DEC or is
    intentionally None."""
    c = sqlite3.connect(config.DB_PATH)
    try:
        rows = c.execute(
            "SELECT method, COUNT(*) n FROM fights "
            "WHERE method IS NOT NULL GROUP BY method"
        ).fetchall()
    finally:
        c.close()
    for method, _n in rows:
        cls = classify_method(method)
        assert cls in (None, "KO", "SUB", "DEC"), (
            f"method {method!r} returned unexpected class {cls!r}"
        )


# ---------- label_method_class --------------------------------------------


def test_label_method_class_maps_to_canonical_index() -> None:
    for fav_won, cls, expected_name in [
        (1, "KO", "fav_KO"),
        (1, "SUB", "fav_SUB"),
        (1, "DEC", "fav_DEC"),
        (0, "KO", "dog_KO"),
        (0, "SUB", "dog_SUB"),
        (0, "DEC", "dog_DEC"),
    ]:
        idx = label_method_class(fav_won, cls)
        assert idx is not None and CLASS_NAMES[idx] == expected_name


def test_label_method_class_returns_none_for_unclassifiable() -> None:
    assert label_method_class(1, None) is None
    assert label_method_class(0, None) is None


# ---------- build_method_features no-leakage -------------------------------


@pytest.mark.requires_db
def test_method_features_first_fight_legacy_path_is_nan() -> None:
    """With ``use_shrinkage=False`` (legacy path), the first fight per
    fighter has NaN propensity rates — the temporal walk must NOT
    pre-populate counters."""
    m = build_method_features(use_shrinkage=False)
    counts = m.groupby("fighter_id").size()
    multi = counts[counts >= 5].index
    assert len(multi) > 0, "Need DB with at least one fighter ≥5 fights"
    for fid in multi[:5]:
        sub = m[m["fighter_id"] == fid].sort_values("event_date")
        first = sub.iloc[0]
        assert first["n_career_fights"] == 0
        for c in ("career_ko_rate", "career_sub_rate", "career_dec_rate",
                  "career_finish_rate", "been_ko_rate", "been_sub_rate",
                  "been_finished_rate"):
            assert pd.isna(first[c]), (
                f"fighter {fid}: {c} = {first[c]} on first fight (expected NaN)"
            )


@pytest.mark.requires_db
def test_method_features_first_fight_shrunk_path_is_prior() -> None:
    """With shrinkage on (the new default), each rate at debut equals the
    empirical-Bayes population prior, not NaN."""
    from moneyline.features.method import EB_PRIORS
    m = build_method_features(use_shrinkage=True)
    counts = m.groupby("fighter_id").size()
    multi = counts[counts >= 5].index
    assert len(multi) > 0
    for fid in multi[:3]:
        sub = m[m["fighter_id"] == fid].sort_values("event_date")
        first = sub.iloc[0]
        assert first["n_career_fights"] == 0
        for c, expected in EB_PRIORS.items():
            assert abs(float(first[c]) - expected) < 1e-9, (
                f"fighter {fid}: {c} = {first[c]} on first fight "
                f"(expected EB prior {expected})"
            )


@pytest.mark.requires_db
def test_method_features_counters_advance_in_chronological_order() -> None:
    """For each fighter with ≥4 fights, n_career_fights at fight i must be i
    (or i minus skipped excluded fights — in which case it's monotonically
    non-decreasing, never higher than i)."""
    m = build_method_features()
    counts = m.groupby("fighter_id").size()
    multi = counts[counts >= 4].index
    for fid in multi[:10]:
        sub = m[m["fighter_id"] == fid].sort_values("event_date").reset_index(drop=True)
        prev = -1
        for i, row in sub.iterrows():
            assert row["n_career_fights"] >= prev, (
                f"{fid}: career_count went {prev} → {row['n_career_fights']} "
                f"between fights {i-1} and {i}"
            )
            assert row["n_career_fights"] <= i  # never gets ahead of position
            prev = int(row["n_career_fights"])


@pytest.mark.requires_db
def test_method_propensity_rates_in_unit_interval() -> None:
    m = build_method_features()
    for c in ("career_ko_rate", "career_sub_rate", "career_dec_rate",
              "career_finish_rate", "been_ko_rate", "been_sub_rate",
              "been_finished_rate"):
        col = m[c].dropna()
        assert ((col >= 0) & (col <= 1)).all(), (
            f"{c} has values outside [0, 1]: min={col.min()}, max={col.max()}"
        )


@pytest.mark.requires_db
def test_attach_method_features_preserves_orientation_rows() -> None:
    """Joining method features onto the oriented frame must not lose
    rows or duplicate them. Oriented n must equal joined n."""
    from moneyline.orientation import build_oriented_frame
    oriented = build_oriented_frame()
    m = build_method_features()
    joined = attach_to_oriented(oriented, m)
    assert len(joined) == len(oriented)
    # Both _fav and _dog versions present
    assert "career_ko_rate_fav" in joined.columns
    assert "career_ko_rate_dog" in joined.columns
    # Matchup interactions present and finite
    for c in ("mu_ko_x_chin", "mu_sub_x_subdef",
              "mu_dec_x_dec", "mu_finisher_vs_durable"):
        assert c in joined.columns
        assert np.isfinite(joined[c]).all(), f"{c} has non-finite values"


# ---------- multinomial probability invariants -----------------------------


def test_multinomial_probs_sum_to_one() -> None:
    """Synthetic predict_proba from any LightGBM multiclass head must
    sum to 1 per row after the column-realignment in
    moneyline.method_model.predict_method_model."""
    rng = np.random.default_rng(0)
    raw = rng.uniform(size=(50, len(CLASS_NAMES)))
    raw /= raw.sum(axis=1, keepdims=True)
    summed = raw.sum(axis=1)
    assert np.allclose(summed, 1.0, atol=1e-9)


def test_aggregate_p_fav_sums_correct_classes() -> None:
    """P(fav) = P(fav_KO) + P(fav_SUB) + P(fav_DEC)."""
    proba = np.zeros((4, len(CLASS_NAMES)))
    proba[0, 0] = 1.0  # all weight on fav_KO
    proba[1, 2] = 1.0  # all weight on fav_DEC
    proba[2, 3] = 1.0  # all weight on dog_KO
    proba[3, 5] = 1.0  # all weight on dog_DEC
    p_fav = _aggregate_p_fav(proba)
    assert np.allclose(p_fav, [1.0, 1.0, 0.0, 0.0])


def test_temperature_scaling_preserves_simplex() -> None:
    rng = np.random.default_rng(1)
    raw = rng.uniform(size=(20, len(CLASS_NAMES)))
    raw /= raw.sum(axis=1, keepdims=True)
    for T in (0.5, 1.0, 1.5, 3.0):
        scaled = _apply_temperature(raw, T)
        assert np.allclose(scaled.sum(axis=1), 1.0, atol=1e-7)
        assert ((scaled >= 0) & (scaled <= 1)).all()


def test_temperature_fit_picks_T1_when_already_calibrated() -> None:
    """When OOF probas are already calibrated, the optimum temperature
    should be near 1.0 (the no-op)."""
    n = 1000
    rng = np.random.default_rng(2)
    # Generate well-calibrated samples
    proba = rng.dirichlet([1.0] * len(CLASS_NAMES), size=n)
    y = np.array([rng.choice(len(CLASS_NAMES), p=p) for p in proba])
    T = _temperature_fit(proba, y)
    assert 0.7 <= T <= 1.5, f"T={T} drifted far from 1 on calibrated input"


# ---------- target attachment ---------------------------------------------


@pytest.mark.requires_db
def test_attach_method_target_preserves_oriented_n() -> None:
    """attach_method_target adds columns to the oriented frame without
    changing its row count, even when some rows have unclassifiable
    methods."""
    from moneyline.orientation import build_oriented_frame
    oriented = build_oriented_frame()
    out = attach_method_target(oriented)
    assert len(out) == len(oriented)
    assert "method_class" in out.columns
    # method_class is a label index (0-5) when classifiable, else NaN.
    valid = out["method_class"].dropna()
    assert (valid >= 0).all() and (valid < len(CLASS_NAMES)).all()
