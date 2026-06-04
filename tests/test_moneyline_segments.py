"""Tests for the weight-class segment guard."""

from __future__ import annotations

import pytest

from moneyline.segments import (
    LIGHT_MENS, MID_MENS, HEAVY_MENS,
    weight_class_group, is_excluded,
)


@pytest.mark.parametrize("weight_class,expected", [
    ("Flyweight", "light"),
    ("Bantamweight", "light"),
    ("Featherweight", "light"),
    ("Lightweight", "mid"),
    ("Welterweight", "mid"),
    ("Middleweight", "heavy"),
    ("Light Heavyweight", "heavy"),
    ("Heavyweight", "heavy"),
    ("Women's Strawweight", "womens"),
    ("Women's Flyweight", "womens"),
    ("Women's Bantamweight", "womens"),
    ("Women's Featherweight", "womens"),
    ("Open Weight", "unknown"),
    (None, "unknown"),
    ("", "unknown"),
    (" Heavyweight ", "heavy"),  # whitespace tolerance
])
def test_weight_class_group(weight_class, expected):
    assert weight_class_group(weight_class) == expected


def test_is_excluded_default_production():
    """Default production exclusion: heavy + womens."""
    excluded = ("heavy", "womens")
    assert is_excluded("Heavyweight", excluded) is True
    assert is_excluded("Light Heavyweight", excluded) is True
    assert is_excluded("Middleweight", excluded) is True
    assert is_excluded("Women's Bantamweight", excluded) is True
    assert is_excluded("Lightweight", excluded) is False
    assert is_excluded("Welterweight", excluded) is False
    assert is_excluded("Bantamweight", excluded) is False


def test_is_excluded_empty_tuple_disables_guard():
    assert is_excluded("Heavyweight", ()) is False
    assert is_excluded("Women's Strawweight", ()) is False


def test_partition_is_complete():
    """Every men's weight class should land in exactly one men's bucket."""
    all_mens = LIGHT_MENS | MID_MENS | HEAVY_MENS
    overlap_lm = LIGHT_MENS & MID_MENS
    overlap_lh = LIGHT_MENS & HEAVY_MENS
    overlap_mh = MID_MENS & HEAVY_MENS
    assert overlap_lm == set()
    assert overlap_lh == set()
    assert overlap_mh == set()
    # Every male class in our DB should be in one of the buckets
    standard_male = {"Flyweight", "Bantamweight", "Featherweight",
                     "Lightweight", "Welterweight",
                     "Middleweight", "Light Heavyweight", "Heavyweight"}
    assert standard_male.issubset(all_mens)


def test_excluded_groups_loaded_from_config():
    """Default config should excl heavy + womens."""
    import config
    excl = tuple(config.MONEYLINE_EXCLUDED_WEIGHT_GROUPS)
    assert "heavy" in excl
    assert "womens" in excl
    assert "light" not in excl
    assert "mid" not in excl
