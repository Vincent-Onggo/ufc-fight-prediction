"""Tests for feature engineering — data leakage checks and edge cases."""

import sqlite3

import pytest

from database.db import init_db, upsert_event, upsert_fighter, upsert_fight, upsert_fight_stats
from features.duration_features import compute_fighter_features, compute_fight_level_features


@pytest.fixture
def test_db():
    """Create an in-memory test database with sample data."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    init_db(conn)

    # Insert test fighters
    upsert_fighter(conn, {
        "fighter_id": "f1", "name": "Fighter One", "nickname": None,
        "height_inches": 72, "reach_inches": 74, "stance": "Orthodox",
        "dob": "1990-01-01", "url": "",
    })
    upsert_fighter(conn, {
        "fighter_id": "f2", "name": "Fighter Two", "nickname": None,
        "height_inches": 70, "reach_inches": 71, "stance": "Southpaw",
        "dob": "1992-06-15", "url": "",
    })
    upsert_fighter(conn, {
        "fighter_id": "f3", "name": "Fighter Three", "nickname": None,
        "height_inches": 68, "reach_inches": 69, "stance": "Orthodox",
        "dob": None, "url": "",
    })

    # Insert events
    upsert_event(conn, {"event_id": "e1", "name": "UFC 1", "date": "2020-01-01", "location": "Vegas", "url": ""})
    upsert_event(conn, {"event_id": "e2", "name": "UFC 2", "date": "2021-06-01", "location": "Vegas", "url": ""})
    upsert_event(conn, {"event_id": "e3", "name": "UFC 3", "date": "2022-01-01", "location": "Vegas", "url": ""})
    upsert_event(conn, {"event_id": "e4", "name": "UFC 4", "date": "2023-06-01", "location": "Vegas", "url": ""})

    # Insert fights
    # Fight 1: f1 beats f3 by KO in R1 (2020)
    upsert_fight(conn, {
        "fight_id": "fight1", "event_id": "e1", "fighter1_id": "f1", "fighter2_id": "f3",
        "winner_id": "f1", "weight_class": "Lightweight", "scheduled_rounds": 3,
        "result": "KO/TKO", "method": "KO/TKO", "method_detail": "Punch",
        "finish_round": 1, "finish_time": "2:30", "finish_time_seconds": 150,
        "total_time_seconds": 150, "is_title_fight": 0, "is_main_event": 0,
        "card_position": 1, "referee_id": None, "event_date": "2020-01-01", "url": "",
    })
    upsert_fight_stats(conn, {
        "fight_id": "fight1", "fighter_id": "f1",
        "knockdowns": 1, "sig_strikes_landed": 30, "sig_strikes_attempted": 45,
        "sig_strike_pct": 0.67, "total_strikes_landed": 35, "total_strikes_attempted": 50,
        "takedowns_landed": 0, "takedowns_attempted": 0, "takedown_pct": None,
        "submission_attempts": 0, "reversals": 0, "control_time_seconds": 0,
        "head_strikes_landed": 25, "head_strikes_attempted": 35,
        "body_strikes_landed": 3, "body_strikes_attempted": 5,
        "leg_strikes_landed": 2, "leg_strikes_attempted": 5,
        "distance_strikes_landed": 28, "distance_strikes_attempted": 40,
        "clinch_strikes_landed": 2, "clinch_strikes_attempted": 3,
        "ground_strikes_landed": 0, "ground_strikes_attempted": 2,
    })
    upsert_fight_stats(conn, {
        "fight_id": "fight1", "fighter_id": "f3",
        "knockdowns": 0, "sig_strikes_landed": 10, "sig_strikes_attempted": 20,
        "sig_strike_pct": 0.50, "total_strikes_landed": 12, "total_strikes_attempted": 25,
        "takedowns_landed": 0, "takedowns_attempted": 1, "takedown_pct": 0,
        "submission_attempts": 0, "reversals": 0, "control_time_seconds": 0,
        "head_strikes_landed": 8, "head_strikes_attempted": 15,
        "body_strikes_landed": 1, "body_strikes_attempted": 3,
        "leg_strikes_landed": 1, "leg_strikes_attempted": 2,
        "distance_strikes_landed": 10, "distance_strikes_attempted": 18,
        "clinch_strikes_landed": 0, "clinch_strikes_attempted": 1,
        "ground_strikes_landed": 0, "ground_strikes_attempted": 1,
    })

    # Fight 2: f1 beats f2 by decision (2021)
    upsert_fight(conn, {
        "fight_id": "fight2", "event_id": "e2", "fighter1_id": "f1", "fighter2_id": "f2",
        "winner_id": "f1", "weight_class": "Lightweight", "scheduled_rounds": 3,
        "result": "Decision", "method": "Decision - Unanimous", "method_detail": None,
        "finish_round": 3, "finish_time": "5:00", "finish_time_seconds": 300,
        "total_time_seconds": 900, "is_title_fight": 0, "is_main_event": 0,
        "card_position": 5, "referee_id": None, "event_date": "2021-06-01", "url": "",
    })
    upsert_fight_stats(conn, {
        "fight_id": "fight2", "fighter_id": "f1",
        "knockdowns": 0, "sig_strikes_landed": 80, "sig_strikes_attempted": 150,
        "sig_strike_pct": 0.53, "total_strikes_landed": 90, "total_strikes_attempted": 170,
        "takedowns_landed": 2, "takedowns_attempted": 3, "takedown_pct": 0.67,
        "submission_attempts": 0, "reversals": 0, "control_time_seconds": 120,
        "head_strikes_landed": 50, "head_strikes_attempted": 100,
        "body_strikes_landed": 15, "body_strikes_attempted": 25,
        "leg_strikes_landed": 15, "leg_strikes_attempted": 25,
        "distance_strikes_landed": 60, "distance_strikes_attempted": 120,
        "clinch_strikes_landed": 10, "clinch_strikes_attempted": 15,
        "ground_strikes_landed": 10, "ground_strikes_attempted": 15,
    })
    upsert_fight_stats(conn, {
        "fight_id": "fight2", "fighter_id": "f2",
        "knockdowns": 0, "sig_strikes_landed": 70, "sig_strikes_attempted": 140,
        "sig_strike_pct": 0.50, "total_strikes_landed": 80, "total_strikes_attempted": 160,
        "takedowns_landed": 1, "takedowns_attempted": 4, "takedown_pct": 0.25,
        "submission_attempts": 1, "reversals": 0, "control_time_seconds": 60,
        "head_strikes_landed": 45, "head_strikes_attempted": 90,
        "body_strikes_landed": 10, "body_strikes_attempted": 25,
        "leg_strikes_landed": 15, "leg_strikes_attempted": 25,
        "distance_strikes_landed": 55, "distance_strikes_attempted": 110,
        "clinch_strikes_landed": 8, "clinch_strikes_attempted": 15,
        "ground_strikes_landed": 7, "ground_strikes_attempted": 15,
    })

    # Fight 3: f2 vs f3 (2022) — f2 wins by sub
    upsert_fight(conn, {
        "fight_id": "fight3", "event_id": "e3", "fighter1_id": "f2", "fighter2_id": "f3",
        "winner_id": "f2", "weight_class": "Lightweight", "scheduled_rounds": 3,
        "result": "Submission", "method": "Submission", "method_detail": "Rear Naked Choke",
        "finish_round": 2, "finish_time": "3:15", "finish_time_seconds": 195,
        "total_time_seconds": 495, "is_title_fight": 0, "is_main_event": 0,
        "card_position": 3, "referee_id": None, "event_date": "2022-01-01", "url": "",
    })

    conn.commit()
    yield conn
    conn.close()


class TestDataLeakage:
    """Ensure features only use data from before the fight date."""

    def test_no_future_data_for_first_fight(self, test_db):
        """Fighter with no prior fights should get empty features."""
        feats = compute_fighter_features(test_db, "f1", "2020-01-01")
        assert feats["num_fights"] == 0
        assert feats["avg_fight_duration"] is None

    def test_features_use_only_prior_fights(self, test_db):
        """Features for fight2 (2021) should only use fight1 (2020) data."""
        feats = compute_fighter_features(test_db, "f1", "2021-06-01")
        assert feats["num_fights"] == 1
        # Should reflect the KO in fight1
        assert feats["finish_rate"] == 1.0
        assert feats["ko_finish_rate"] == 1.0
        assert feats["avg_fight_duration"] == 150  # 2:30 in R1

    def test_features_exclude_same_date_fight(self, test_db):
        """Features should use strict < not <= for date filtering."""
        # As of 2021-06-01 (same day as fight2), should still only see fight1
        feats = compute_fighter_features(test_db, "f1", "2021-06-01")
        assert feats["num_fights"] == 1

    def test_features_accumulate_correctly(self, test_db):
        """Features for fight in 2023 should use all prior fights."""
        feats = compute_fighter_features(test_db, "f1", "2023-06-01")
        assert feats["num_fights"] == 2
        # Average of fight1 (150s) and fight2 (900s) = 525s
        assert feats["avg_fight_duration"] == pytest.approx(525.0)
        # 1 KO finish out of 2 fights = 0.5
        assert feats["ko_finish_rate"] == 0.5
        # 1 decision out of 2 fights = 0.5
        assert feats["decision_rate"] == 0.5


class TestEdgeCases:
    """Test edge cases in feature computation."""

    def test_debut_fighter(self, test_db):
        """A fighter with zero prior fights should get all-None features."""
        feats = compute_fighter_features(test_db, "f1", "2019-01-01")
        assert feats["num_fights"] == 0
        assert feats["finish_rate"] is None

    def test_unknown_fighter(self, test_db):
        """A non-existent fighter should get empty features."""
        feats = compute_fighter_features(test_db, "nonexistent", "2023-01-01")
        assert feats["num_fights"] == 0

    def test_fight_level_features(self, test_db):
        """Test fight-level feature computation."""
        f1_feats = compute_fighter_features(test_db, "f1", "2023-06-01")
        f2_feats = compute_fighter_features(test_db, "f2", "2023-06-01")

        fight = {
            "fighter1_id": "f1", "fighter2_id": "f2",
            "scheduled_rounds": 3, "is_title_fight": 0, "is_main_event": 0,
            "weight_class": "Lightweight", "referee_id": None, "event_date": "2023-06-01",
        }

        fight_feats = compute_fight_level_features(test_db, fight, f1_feats, f2_feats)

        assert fight_feats["scheduled_rounds"] == 3
        assert fight_feats["combined_finish_rate"] is not None
        assert fight_feats["reach_differential"] == pytest.approx(3.0)  # 74 - 71
        assert fight_feats["stance_matchup"] is not None


class TestRecencyWeighting:
    """Test recency-weighted feature computation."""

    def test_single_fight_equals_career(self, test_db):
        """With only 1 fight, recency-weighted rate should equal career rate."""
        feats = compute_fighter_features(test_db, "f1", "2021-06-01")
        assert feats["num_fights"] == 1
        # 1 KO finish in 1 fight → both career and recent = 1.0
        assert feats["finish_rate"] == 1.0
        assert feats["recent_finish_rate"] == pytest.approx(1.0)
        assert feats["recent_ko_finish_rate"] == pytest.approx(1.0)
        assert feats["recent_decision_rate"] == pytest.approx(0.0)

    def test_recency_weighted_with_multiple_fights(self, test_db):
        """With 2 fights, recency should weight more recent fight higher."""
        feats = compute_fighter_features(test_db, "f1", "2023-06-01")
        assert feats["num_fights"] == 2

        # fight2 (2021, decision) is more recent than fight1 (2020, KO)
        # Recent weights for 2 fights: [0.4, 0.25] normalized = [0.615, 0.385]
        # fight2 = decision (finish=0), fight1 = KO (finish=1)
        # recent_finish_rate = 0.615*0 + 0.385*1 = 0.385
        assert feats["recent_finish_rate"] is not None
        assert feats["recent_finish_rate"] < feats["finish_rate"]  # 0.385 < 0.5

        # Decision: fight2=1, fight1=0
        # recent_decision_rate = 0.615*1 + 0.385*0 = 0.615
        assert feats["recent_decision_rate"] is not None
        assert feats["recent_decision_rate"] > feats["decision_rate"]  # 0.615 > 0.5

    def test_recency_striking_features_present(self, test_db):
        """Recency striking features should be populated when stats exist."""
        feats = compute_fighter_features(test_db, "f1", "2023-06-01")
        assert feats["recent_sig_strikes_per_min"] is not None
        assert feats["recent_sig_strike_accuracy"] is not None
        assert feats["recent_sig_strikes_per_min"] > 0

    def test_debut_fighter_recency_is_none(self, test_db):
        """A fighter with no fights should have None recency features."""
        feats = compute_fighter_features(test_db, "f1", "2019-01-01")
        assert feats["recent_finish_rate"] is None
        assert feats["recent_sig_strikes_per_min"] is None
        assert feats["recent_decision_rate"] is None
