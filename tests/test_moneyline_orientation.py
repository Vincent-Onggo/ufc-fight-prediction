"""Sanity tests for moneyline favorite/underdog orientation.

These tests confirm the canonical convention holds for every oriented row:
    * p_fav_no_vig > p_dog_no_vig (the "favorite" is actually the favorite)
    * favorite_id and underdog_id are the fight's two fighters (no swap)
    * favorite_won == 1 iff winner_id == favorite_id
    * No draws / NCs / DQs leak through

These are cheap invariants that should hold on every database snapshot,
including partial backfills.
"""

import sqlite3

import pandas as pd
import pytest

import config
from moneyline.orientation import build_oriented_frame

pytestmark = pytest.mark.requires_db


@pytest.fixture(scope="module")
def oriented_df() -> pd.DataFrame:
    return build_oriented_frame()


def test_oriented_frame_nonempty(oriented_df: pd.DataFrame) -> None:
    """At least *some* oriented rows must exist after the backfill."""
    if oriented_df.empty:
        pytest.skip("No moneyline data yet — run scraper.scrape_bfo_odds first.")
    assert len(oriented_df) > 0


def test_favorite_has_higher_no_vig_prob(oriented_df: pd.DataFrame) -> None:
    if oriented_df.empty:
        pytest.skip("No moneyline data.")
    assert (oriented_df["p_fav_no_vig"] > oriented_df["p_dog_no_vig"]).all()


def test_no_vig_probs_sum_to_one(oriented_df: pd.DataFrame) -> None:
    if oriented_df.empty:
        pytest.skip("No moneyline data.")
    s = oriented_df["p_fav_no_vig"] + oriented_df["p_dog_no_vig"]
    # Allow small float wobble.
    assert ((s - 1.0).abs() < 1e-9).all()


def test_favorite_underdog_match_fight_pair(oriented_df: pd.DataFrame) -> None:
    """favorite_id and underdog_id must be the actual two fighters in the fight."""
    if oriented_df.empty:
        pytest.skip("No moneyline data.")
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT fight_id, fighter1_id, fighter2_id FROM fights"
    ).fetchall()
    fight_pairs = {r["fight_id"]: {r["fighter1_id"], r["fighter2_id"]} for r in rows}
    conn.close()
    for r in oriented_df.itertuples(index=False):
        pair = fight_pairs.get(r.fight_id)
        assert pair is not None, f"Unknown fight_id {r.fight_id}"
        assert {r.favorite_id, r.underdog_id} == pair


def test_favorite_won_matches_winner_id(oriented_df: pd.DataFrame) -> None:
    if oriented_df.empty:
        pytest.skip("No moneyline data.")
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT fight_id, winner_id FROM fights").fetchall()
    winners = {r["fight_id"]: r["winner_id"] for r in rows}
    conn.close()
    for r in oriented_df.itertuples(index=False):
        winner = winners.get(r.fight_id)
        expected = 1 if winner == r.favorite_id else 0
        assert r.favorite_won == expected, (
            f"fight {r.fight_id}: favorite_won={r.favorite_won}, "
            f"winner_id={winner}, favorite_id={r.favorite_id}"
        )


def test_no_excluded_methods(oriented_df: pd.DataFrame) -> None:
    """Draws / NCs / DQs / Overturned must not appear in oriented data."""
    if oriented_df.empty:
        pytest.skip("No moneyline data.")
    from features.feature_config import EXCLUDED_METHODS

    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT fight_id, method FROM fights").fetchall()
    methods = {r["fight_id"]: (r["method"] or "") for r in rows}
    conn.close()
    for r in oriented_df.itertuples(index=False):
        m = methods.get(r.fight_id, "")
        assert m not in EXCLUDED_METHODS, (
            f"fight {r.fight_id}: excluded method {m!r} leaked into oriented data"
        )


def test_favorite_winrate_in_expected_range(oriented_df: pd.DataFrame) -> None:
    """Sanity: across all UFC fights with closing moneylines, favorites
    should win roughly 60-72%. Way outside that range probably means
    orientation is inverted or the dataset is too small."""
    if len(oriented_df) < 200:
        pytest.skip("Too few rows to assert population statistics.")
    rate = oriented_df["favorite_won"].mean()
    assert 0.55 <= rate <= 0.75, (
        f"Favorite win rate {rate:.3f} outside expected 0.55-0.75 range"
    )
