"""Tests for cardio index computation."""

import sqlite3

import pytest

from database.db import init_db, upsert_event, upsert_fighter, upsert_fight, upsert_round_stats
from cardio.per_round_decay import compute_round_decay_curves
from cardio.cardio_index import compute_cardio_index


@pytest.fixture
def cardio_db():
    """Create a test DB with multi-round fight data for cardio analysis."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    init_db(conn)

    upsert_fighter(conn, {
        "fighter_id": "good_cardio", "name": "Good Cardio", "nickname": None,
        "height_inches": 72, "reach_inches": 74, "stance": "Orthodox",
        "dob": "1990-01-01", "url": "",
    })
    upsert_fighter(conn, {
        "fighter_id": "bad_cardio", "name": "Bad Cardio", "nickname": None,
        "height_inches": 72, "reach_inches": 74, "stance": "Orthodox",
        "dob": "1990-01-01", "url": "",
    })
    upsert_fighter(conn, {
        "fighter_id": "opp", "name": "Opponent", "nickname": None,
        "height_inches": 72, "reach_inches": 74, "stance": "Orthodox",
        "dob": "1990-01-01", "url": "",
    })

    # Create 3 decision fights for each cardio fighter
    for fight_num in range(3):
        event_id = f"e{fight_num}"
        date = f"202{fight_num}-01-01"
        upsert_event(conn, {"event_id": event_id, "name": f"UFC {fight_num}", "date": date, "location": "", "url": ""})

        # Good cardio fighter — maintains output
        fight_id_good = f"fight_good_{fight_num}"
        upsert_fight(conn, {
            "fight_id": fight_id_good, "event_id": event_id,
            "fighter1_id": "good_cardio", "fighter2_id": "opp",
            "winner_id": "good_cardio", "weight_class": "Lightweight",
            "scheduled_rounds": 3, "result": "Decision", "method": "Decision - Unanimous",
            "method_detail": None, "finish_round": 3, "finish_time": "5:00",
            "finish_time_seconds": 300, "total_time_seconds": 900,
            "is_title_fight": 0, "is_main_event": 0, "card_position": 1,
            "referee_id": None, "event_date": date, "url": "",
        })

        # Good cardio: consistent output across rounds
        for rd in range(1, 4):
            upsert_round_stats(conn, {
                "fight_id": fight_id_good, "fighter_id": "good_cardio", "round_num": rd,
                "knockdowns": 0, "sig_strikes_landed": 20, "sig_strikes_attempted": 35,
                "total_strikes_landed": 25, "total_strikes_attempted": 40,
                "takedowns_landed": 1, "takedowns_attempted": 2,
                "submission_attempts": 0, "reversals": 0, "control_time_seconds": 60,
                "head_strikes_landed": 12, "head_strikes_attempted": 20,
                "body_strikes_landed": 4, "body_strikes_attempted": 8,
                "leg_strikes_landed": 4, "leg_strikes_attempted": 7,
                "distance_strikes_landed": 15, "distance_strikes_attempted": 25,
                "clinch_strikes_landed": 3, "clinch_strikes_attempted": 5,
                "ground_strikes_landed": 2, "ground_strikes_attempted": 5,
            })
            # Opponent stats (what good_cardio absorbs)
            upsert_round_stats(conn, {
                "fight_id": fight_id_good, "fighter_id": "opp", "round_num": rd,
                "knockdowns": 0, "sig_strikes_landed": 15, "sig_strikes_attempted": 30,
                "total_strikes_landed": 18, "total_strikes_attempted": 35,
                "takedowns_landed": 0, "takedowns_attempted": 1,
                "submission_attempts": 0, "reversals": 0, "control_time_seconds": 30,
                "head_strikes_landed": 10, "head_strikes_attempted": 20,
                "body_strikes_landed": 3, "body_strikes_attempted": 5,
                "leg_strikes_landed": 2, "leg_strikes_attempted": 5,
                "distance_strikes_landed": 12, "distance_strikes_attempted": 25,
                "clinch_strikes_landed": 2, "clinch_strikes_attempted": 3,
                "ground_strikes_landed": 1, "ground_strikes_attempted": 2,
            })

        # Bad cardio fighter — severe dropoff
        fight_id_bad = f"fight_bad_{fight_num}"
        upsert_fight(conn, {
            "fight_id": fight_id_bad, "event_id": event_id,
            "fighter1_id": "bad_cardio", "fighter2_id": "opp",
            "winner_id": "opp", "weight_class": "Lightweight",
            "scheduled_rounds": 3, "result": "Decision", "method": "Decision - Unanimous",
            "method_detail": None, "finish_round": 3, "finish_time": "5:00",
            "finish_time_seconds": 300, "total_time_seconds": 900,
            "is_title_fight": 0, "is_main_event": 0, "card_position": 2,
            "referee_id": None, "event_date": date, "url": "",
        })

        # Bad cardio: dramatic dropoff — R1: 30, R2: 15, R3: 8
        striking_output = {1: 30, 2: 15, 3: 8}
        for rd in range(1, 4):
            landed = striking_output[rd]
            upsert_round_stats(conn, {
                "fight_id": fight_id_bad, "fighter_id": "bad_cardio", "round_num": rd,
                "knockdowns": 0, "sig_strikes_landed": landed,
                "sig_strikes_attempted": int(landed * 1.8),
                "total_strikes_landed": landed + 5, "total_strikes_attempted": int(landed * 2),
                "takedowns_landed": max(0, 2 - rd), "takedowns_attempted": 2,
                "submission_attempts": 0, "reversals": 0,
                "control_time_seconds": max(0, 90 - rd * 30),
                "head_strikes_landed": landed // 2, "head_strikes_attempted": landed,
                "body_strikes_landed": landed // 4, "body_strikes_attempted": landed // 2,
                "leg_strikes_landed": landed // 4, "leg_strikes_attempted": landed // 2,
                "distance_strikes_landed": landed, "distance_strikes_attempted": int(landed * 1.5),
                "clinch_strikes_landed": 0, "clinch_strikes_attempted": 2,
                "ground_strikes_landed": 0, "ground_strikes_attempted": 2,
            })
            # Opponent absorbs less from bad_cardio as they fade
            upsert_round_stats(conn, {
                "fight_id": fight_id_bad, "fighter_id": "opp", "round_num": rd,
                "knockdowns": 0, "sig_strikes_landed": 15 + rd * 5,
                "sig_strikes_attempted": 30,
                "total_strikes_landed": 20 + rd * 5, "total_strikes_attempted": 35,
                "takedowns_landed": rd - 1, "takedowns_attempted": 2,
                "submission_attempts": 0, "reversals": 0, "control_time_seconds": rd * 30,
                "head_strikes_landed": 10 + rd * 3, "head_strikes_attempted": 20,
                "body_strikes_landed": 3, "body_strikes_attempted": 5,
                "leg_strikes_landed": 2 + rd, "leg_strikes_attempted": 5,
                "distance_strikes_landed": 12 + rd * 3, "distance_strikes_attempted": 25,
                "clinch_strikes_landed": 2, "clinch_strikes_attempted": 3,
                "ground_strikes_landed": 1, "ground_strikes_attempted": 2,
            })

    conn.commit()
    yield conn
    conn.close()


class TestRoundDecayCurves:
    def test_good_cardio_maintains_output(self, cardio_db):
        curves = compute_round_decay_curves(cardio_db, "good_cardio", "2025-01-01")
        assert curves is not None
        # Striking decay should be close to 1.0 (consistent output)
        assert curves["striking_decay_rate"] == pytest.approx(1.0, abs=0.1)

    def test_bad_cardio_shows_decay(self, cardio_db):
        curves = compute_round_decay_curves(cardio_db, "bad_cardio", "2025-01-01")
        assert curves is not None
        # Striking decay should be well below 1.0
        assert curves["striking_decay_rate"] < 0.5


class TestCardioIndex:
    def test_good_cardio_higher_than_bad(self, cardio_db):
        good = compute_cardio_index(cardio_db, "good_cardio", "2025-01-01")
        bad = compute_cardio_index(cardio_db, "bad_cardio", "2025-01-01")
        assert good is not None
        assert bad is not None
        assert good > bad

    def test_cardio_index_range(self, cardio_db):
        good = compute_cardio_index(cardio_db, "good_cardio", "2025-01-01")
        assert good is not None
        assert 0 <= good <= 100

    def test_insufficient_data_returns_none(self, cardio_db):
        result = compute_cardio_index(cardio_db, "nonexistent", "2025-01-01")
        assert result is None
