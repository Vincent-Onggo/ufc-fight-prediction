"""Tests for fighter style clustering and archetype assignment."""

import sqlite3

import pytest

from database.db import init_db, upsert_event, upsert_fighter, upsert_fight, upsert_fight_stats
from styles.cluster import compute_style_vector


@pytest.fixture
def style_db():
    """Create a test DB with fighters that have distinct styles."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    init_db(conn)

    # Create a striker and a grappler
    upsert_fighter(conn, {
        "fighter_id": "striker", "name": "The Striker", "nickname": None,
        "height_inches": 72, "reach_inches": 76, "stance": "Orthodox",
        "dob": "1990-01-01", "url": "",
    })
    upsert_fighter(conn, {
        "fighter_id": "grappler", "name": "The Grappler", "nickname": None,
        "height_inches": 70, "reach_inches": 70, "stance": "Orthodox",
        "dob": "1990-01-01", "url": "",
    })
    upsert_fighter(conn, {"fighter_id": "opp", "name": "Opp", "nickname": None,
        "height_inches": 70, "reach_inches": 70, "stance": "Orthodox",
        "dob": "1990-01-01", "url": ""})

    # 3 fights for each
    for i in range(3):
        eid = f"e{i}"
        date = f"202{i}-01-01"
        upsert_event(conn, {"event_id": eid, "name": f"UFC {i}", "date": date, "location": "", "url": ""})

        # Striker fight
        fid = f"striker_fight_{i}"
        upsert_fight(conn, {
            "fight_id": fid, "event_id": eid,
            "fighter1_id": "striker", "fighter2_id": "opp",
            "winner_id": "striker", "weight_class": "Welterweight",
            "scheduled_rounds": 3, "result": "KO/TKO", "method": "KO/TKO",
            "method_detail": "Punch", "finish_round": 2, "finish_time": "3:00",
            "finish_time_seconds": 180, "total_time_seconds": 480,
            "is_title_fight": 0, "is_main_event": 0, "card_position": 1,
            "referee_id": None, "event_date": date, "url": "",
        })
        # High striking, zero grappling
        upsert_fight_stats(conn, {
            "fight_id": fid, "fighter_id": "striker",
            "knockdowns": 2, "sig_strikes_landed": 60, "sig_strikes_attempted": 90,
            "sig_strike_pct": 0.67, "total_strikes_landed": 65, "total_strikes_attempted": 95,
            "takedowns_landed": 0, "takedowns_attempted": 0, "takedown_pct": None,
            "submission_attempts": 0, "reversals": 0, "control_time_seconds": 0,
            "head_strikes_landed": 45, "head_strikes_attempted": 60,
            "body_strikes_landed": 10, "body_strikes_attempted": 15,
            "leg_strikes_landed": 5, "leg_strikes_attempted": 15,
            "distance_strikes_landed": 55, "distance_strikes_attempted": 80,
            "clinch_strikes_landed": 5, "clinch_strikes_attempted": 8,
            "ground_strikes_landed": 0, "ground_strikes_attempted": 2,
        })

        # Grappler fight
        fid_g = f"grappler_fight_{i}"
        upsert_fight(conn, {
            "fight_id": fid_g, "event_id": eid,
            "fighter1_id": "grappler", "fighter2_id": "opp",
            "winner_id": "grappler", "weight_class": "Welterweight",
            "scheduled_rounds": 3, "result": "Submission", "method": "Submission",
            "method_detail": "RNC", "finish_round": 2, "finish_time": "4:00",
            "finish_time_seconds": 240, "total_time_seconds": 540,
            "is_title_fight": 0, "is_main_event": 0, "card_position": 2,
            "referee_id": None, "event_date": date, "url": "",
        })
        # Low striking, high grappling
        upsert_fight_stats(conn, {
            "fight_id": fid_g, "fighter_id": "grappler",
            "knockdowns": 0, "sig_strikes_landed": 15, "sig_strikes_attempted": 30,
            "sig_strike_pct": 0.50, "total_strikes_landed": 25, "total_strikes_attempted": 45,
            "takedowns_landed": 4, "takedowns_attempted": 5, "takedown_pct": 0.80,
            "submission_attempts": 3, "reversals": 1, "control_time_seconds": 300,
            "head_strikes_landed": 5, "head_strikes_attempted": 12,
            "body_strikes_landed": 2, "body_strikes_attempted": 5,
            "leg_strikes_landed": 1, "leg_strikes_attempted": 3,
            "distance_strikes_landed": 5, "distance_strikes_attempted": 15,
            "clinch_strikes_landed": 2, "clinch_strikes_attempted": 5,
            "ground_strikes_landed": 8, "ground_strikes_attempted": 10,
        })

    conn.commit()
    yield conn
    conn.close()


class TestStyleVector:
    def test_striker_has_high_striking_rate(self, style_db):
        vec = compute_style_vector(style_db, "striker", "2025-01-01")
        assert vec is not None
        assert vec["striking_rate"] > 5  # High sig strikes per minute

    def test_grappler_has_high_td_rate(self, style_db):
        vec = compute_style_vector(style_db, "grappler", "2025-01-01")
        assert vec is not None
        assert vec["td_rate"] > 2  # High takedown attempts per 15 min
        assert vec["sub_rate"] > 1  # High sub attempts per 15 min

    def test_striker_vs_grappler_style_difference(self, style_db):
        striker_vec = compute_style_vector(style_db, "striker", "2025-01-01")
        grappler_vec = compute_style_vector(style_db, "grappler", "2025-01-01")
        assert striker_vec is not None
        assert grappler_vec is not None

        # Striker should have higher striking rate
        assert striker_vec["striking_rate"] > grappler_vec["striking_rate"]
        # Grappler should have higher TD rate
        assert grappler_vec["td_rate"] > striker_vec["td_rate"]
        # Grappler should have more ground striking %
        assert grappler_vec["ground_pct"] > striker_vec["ground_pct"]

    def test_insufficient_data_returns_none(self, style_db):
        vec = compute_style_vector(style_db, "nonexistent", "2025-01-01")
        assert vec is None
