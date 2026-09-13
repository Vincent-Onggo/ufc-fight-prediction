"""Post-mortem: Aljamain Sterling vs Youssef Zalal, O/U 4.5 (model picked under, fight went over).

Reproduces the production score_fight() path for this matchup, then runs
TreeExplainer on the same feature vector that was scored. No training,
no backtest, no new features — pure explanation.
"""

import sys
import pickle
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import shap

import config
from database.db import get_connection
from features.duration_features import compute_fighter_features, compute_fight_level_features
from features.cardio_pace import compute_cardio_pace_features
from features.venue_commission import compute_venue_commission_features
from cardio.fatigue_features import compute_cardio_features
from styles.cluster import compute_style_vector


def _lookup_cluster(conn, fighter_id, before_date):
    """Read the most recent k-means archetype assignment from fighter_styles."""
    row = conn.execute(
        """SELECT cluster_id, cluster_label, as_of_date FROM fighter_styles
           WHERE fighter_id = ? AND as_of_date <= ?
           ORDER BY as_of_date DESC LIMIT 1""",
        (fighter_id, before_date),
    ).fetchone()
    if row is None:
        return None
    return dict(row)
from predict.kelly import no_vig_probabilities
from models.train_over_under import CalibratedModel  # noqa: F401  (needed for unpickle)


F1_NAME = "Youssef Zalal"
F2_NAME = "Aljamain Sterling"
SCHEDULED_ROUNDS = 5
BOOK_OVER = -180
BOOK_UNDER = 157


def _build_feature_vector(conn, f1_id, f2_id, scheduled_rounds, today):
    """Replicate predict.score_card.score_fight feature construction."""
    f1_feats = compute_fighter_features(conn, f1_id, today)
    f2_feats = compute_fighter_features(conn, f2_id, today)

    fight_dict = {
        "fighter1_id": f1_id, "fighter2_id": f2_id,
        "scheduled_rounds": scheduled_rounds, "is_main_event": 1,
        "weight_class": "Bantamweight", "referee_id": None, "event_date": today,
    }
    fight_feats = compute_fight_level_features(conn, fight_dict, f1_feats, f2_feats)

    row = {}
    for prefix, feats in [("f1_", f1_feats), ("f2_", f2_feats)]:
        for k, v in feats.items():
            row[prefix + k] = v

    diff_keys = [
        "avg_fight_duration", "finish_rate", "decision_rate",
        "been_finished_rate", "sig_strikes_per_min", "sig_strike_accuracy",
        "takedowns_per_15min", "takedown_accuracy", "takedown_defense",
        "absorbed_per_min", "age",
        "recent_finish_rate", "recent_decision_rate",
        "recent_been_finished_rate", "recent_sig_strikes_per_min",
        "recent_sig_strike_accuracy", "recent_takedowns_per_15min",
        "recent_takedown_accuracy", "recent_takedown_defense",
        "recent_absorbed_per_min",
        "last_3_fights_avg_duration", "last_3_fights_finish_rate",
        "days_since_last_fight",
    ]
    for k in diff_keys:
        a = f1_feats.get(k); b = f2_feats.get(k)
        row[f"diff_{k}"] = (a - b) if (a is not None and b is not None) else np.nan

    for k, v in fight_feats.items():
        row[k] = v
    row["is_small_cage"] = 0

    cf = compute_cardio_features(conn, f1_id, f2_id, today)
    for k, v in cf.items():
        row[k] = v if v is not None else 0

    f1_cp = compute_cardio_pace_features(conn, f1_id, today)
    f2_cp = compute_cardio_pace_features(conn, f2_id, today)
    for k in f1_cp:
        v1, v2 = f1_cp.get(k), f2_cp.get(k)
        row[f"f1_{k}"] = v1
        row[f"f2_{k}"] = v2
        if v1 is not None and v2 is not None and not np.isnan(v1) and not np.isnan(v2):
            row[f"diff_{k}"] = v1 - v2
        else:
            row[f"diff_{k}"] = np.nan

    f1_style = compute_style_vector(conn, f1_id, today)
    f2_style = compute_style_vector(conn, f2_id, today)
    style_keys = [
        "striking_rate", "striking_accuracy", "head_pct", "body_pct",
        "leg_pct", "distance_pct", "clinch_pct", "ground_pct",
        "td_rate", "td_accuracy", "sub_rate", "ctrl_per_fight", "kd_rate",
    ]
    for k in style_keys:
        a = f1_style.get(k) if f1_style else None
        b = f2_style.get(k) if f2_style else None
        row[f"f1_style_{k}"] = a if a is not None else 0
        row[f"f2_style_{k}"] = b if b is not None else 0
        row[f"diff_style_{k}"] = (a - b) if (a is not None and b is not None) else 0

    if f1_style and f2_style:
        f1s = (f1_style.get("striking_rate") or 0) * (f1_style.get("distance_pct") or 0)
        f2s = (f2_style.get("striking_rate") or 0) * (f2_style.get("distance_pct") or 0)
        f1g = (f1_style.get("td_rate") or 0) * (f1_style.get("ground_pct") or 0)
        f2g = (f2_style.get("td_rate") or 0) * (f2_style.get("ground_pct") or 0)
        row["style_clash_score"] = float((f1s * f2s) - (f1g * f2g))
        rd = row.get("reach_differential")
        wd = (f1_style.get("td_rate") or 0) - (f2_style.get("td_rate") or 0)
        si = ((f1_style.get("distance_pct") or 0) + (f2_style.get("distance_pct") or 0)) / 2
        row["style_distance_advantage"] = (
            float(rd * wd * si) if rd is not None else np.nan
        )
    else:
        row["style_clash_score"] = np.nan
        row["style_distance_advantage"] = np.nan

    row["f1_has_history"] = 1 if f1_feats.get("num_fights", 0) >= config.MIN_FIGHTS_THRESHOLD else 0
    row["f2_has_history"] = 1 if f2_feats.get("num_fights", 0) >= config.MIN_FIGHTS_THRESHOLD else 0

    venue = compute_venue_commission_features(conn, today, None)
    for k, v in venue.items():
        row[k] = v

    from features.market_features import get_market_feature_columns
    for c in get_market_feature_columns():
        row[c] = None
    p_over_nv, _ = no_vig_probabilities(BOOK_OVER, BOOK_UNDER)
    row["market_p_over_4_5"] = p_over_nv
    row["market_has_any_odds"] = 1
    row["market_line_count"] = 1

    return row, f1_feats, f2_feats, fight_feats, f1_style, f2_style


def main():
    conn = get_connection()
    f1_id = conn.execute(
        "SELECT fighter_id FROM fighters WHERE LOWER(name) = LOWER(?)",
        (F1_NAME,)).fetchone()["fighter_id"]
    f2_id = conn.execute(
        "SELECT fighter_id FROM fighters WHERE LOWER(name) = LOWER(?)",
        (F2_NAME,)).fetchone()["fighter_id"]

    today = date.today().isoformat()
    print(f"Scoring {F1_NAME} (f1) vs {F2_NAME} (f2) — {SCHEDULED_ROUNDS}R, "
          f"as_of={today}, line=O/U 4.5 ({BOOK_OVER}/{BOOK_UNDER})")

    row, f1_feats, f2_feats, fight_feats, f1_style, f2_style = _build_feature_vector(
        conn, f1_id, f2_id, SCHEDULED_ROUNDS, today)

    # --- Style cluster assignment (k-means)
    f1_cluster = _lookup_cluster(conn, f1_id, today)
    f2_cluster = _lookup_cluster(conn, f2_id, today)

    # --- Load over_4_5 model and align features
    m = pickle.load(open(
        "models/saved/over_under_over_4_5_rounds_xgboost.pkl", "rb"))
    feature_cols = m["feature_cols"]
    model = m["model"]

    from features.market_features import get_market_feature_columns
    from features.cardio_pace import get_cardio_diff_and_f1_f2_columns
    from features.venue_commission import get_venue_commission_feature_columns
    nan_preserve = set(get_market_feature_columns())
    nan_preserve.update(get_cardio_diff_and_f1_f2_columns())
    nan_preserve.update(get_venue_commission_feature_columns())

    def _coerce(c):
        v = row.get(c)
        if c in nan_preserve:
            return np.nan if v is None else v
        return 0 if v is None else v

    X = np.array([[_coerce(c) for c in feature_cols]], dtype=float)
    p_over = float(model.predict_proba(X)[0, 1])
    p_under = 1 - p_over

    # --- Side-by-side feature table
    print("\n" + "=" * 90)
    print(f"FIGHTER FEATURES (f1={F1_NAME}, f2={F2_NAME})")
    print("=" * 90)
    keys = sorted(set(f1_feats) | set(f2_feats))
    print(f"{'feature':40s} {'Zalal (f1)':>22s} {'Sterling (f2)':>22s}")
    for k in keys:
        v1 = f1_feats.get(k)
        v2 = f2_feats.get(k)
        if v1 is None and v2 is None:
            continue
        def _fmt(v):
            if v is None:
                return "—"
            if isinstance(v, float):
                return f"{v:>.4f}"
            return str(v)
        print(f"{k:40s} {_fmt(v1):>22s} {_fmt(v2):>22s}")

    print("\n" + "=" * 90)
    print(f"STYLE VECTOR")
    print("=" * 90)
    print(f"  Zalal cluster:    {f1_cluster}")
    print(f"  Sterling cluster: {f2_cluster}")
    style_keys = [
        "striking_rate", "striking_accuracy", "head_pct", "body_pct",
        "leg_pct", "distance_pct", "clinch_pct", "ground_pct",
        "td_rate", "td_accuracy", "sub_rate", "ctrl_per_fight", "kd_rate",
    ]
    print(f"\n{'style_dim':25s} {'Zalal':>14s} {'Sterling':>14s}")
    for k in style_keys:
        a = f1_style.get(k) if f1_style else None
        b = f2_style.get(k) if f2_style else None
        a_s = f"{a:.4f}" if isinstance(a, (int, float)) else "—"
        b_s = f"{b:.4f}" if isinstance(b, (int, float)) else "—"
        print(f"{k:25s} {a_s:>14s} {b_s:>14s}")

    print("\n" + "=" * 90)
    print(f"FIGHT-LEVEL + INTERACTION FEATURES")
    print("=" * 90)
    interesting = [
        "scheduled_rounds", "weight_class_encoded", "is_main_event",
        "reach_differential", "stance_matchup", "age_differential", "avg_age",
        "combined_finish_rate", "combined_decision_rate",
        "finish_rate_differential", "combined_been_finished_rate",
        "combined_recent_finish_rate", "combined_recent_decision_rate",
        "cardio_differential", "avg_cardio", "cardio_mismatch",
        "style_clash_score", "style_distance_advantage",
        "is_small_cage", "market_p_over_4_5", "market_has_any_odds",
    ]
    for k in interesting:
        v = row.get(k)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        if isinstance(v, float):
            print(f"  {k:35s} {v:>.4f}")
        else:
            print(f"  {k:35s} {v}")

    # --- Out-of-band: compute Elo / quality_adj features (NOT in matrix
    # since flag is off, but the user asked what they would have been).
    print("\n" + "=" * 90)
    print(f"OUT-OF-BAND OPPONENT-QUALITY (computed for diagnosis only — not in model)")
    print("=" * 90)
    from features.elo import build_elo_table
    elo = build_elo_table(conn)
    for fid, label in [(f1_id, "Zalal"), (f2_id, "Sterling")]:
        feats = compute_fighter_features(conn, fid, today, elo_table=elo)
        print(f"\n  {label}:")
        for k in ("elo", "avg_opp_elo", "avg_opp_elo_finished",
                  "max_opp_elo_finished", "avg_opp_elo_finished_by",
                  "quality_adj_finish_rate", "quality_adj_been_finished_rate",
                  "num_finishes_vs_top_opponents"):
            v = feats.get(k)
            if v is None:
                print(f"    {k:35s} —")
            elif isinstance(v, float):
                print(f"    {k:35s} {v:.4f}")
            else:
                print(f"    {k:35s} {v}")

    # --- SHAP TreeExplainer on the inner XGBoost head
    print("\n" + "=" * 90)
    print("SHAP — TreeExplainer on raw xgboost head (pre-calibration)")
    print("=" * 90)
    base_model = model.base_model  # XGBClassifier under CalibratedModel
    explainer = shap.TreeExplainer(base_model)
    shap_vals = explainer.shap_values(X)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    shap_row = shap_vals[0]
    base_value = explainer.expected_value
    if hasattr(base_value, "__len__"):
        base_value = float(base_value[-1])
    else:
        base_value = float(base_value)

    raw_logit_pred = float(base_value + shap_row.sum())

    def sigmoid(x):
        return 1 / (1 + np.exp(-x))
    raw_prob = sigmoid(raw_logit_pred)
    base_prob = sigmoid(base_value)
    print(f"\n  Base value (logit):       {base_value:+.4f}  ⇒ base p(over)={base_prob:.4f}")
    print(f"  Sum of SHAP values:       {shap_row.sum():+.4f}")
    print(f"  Raw model logit (pre-cal): {raw_logit_pred:+.4f}  ⇒ p(over)={raw_prob:.4f}")
    print(f"  CALIBRATED p(over):       {p_over:.4f}    p(under)={p_under:.4f}")
    edge_under = (1 - p_over) - (
        no_vig_probabilities(BOOK_OVER, BOOK_UNDER)[1]
    )
    edge_over = p_over - no_vig_probabilities(BOOK_OVER, BOOK_UNDER)[0]
    print(f"  Book no-vig p(over)={no_vig_probabilities(BOOK_OVER, BOOK_UNDER)[0]:.4f}, "
          f"p(under)={no_vig_probabilities(BOOK_OVER, BOOK_UNDER)[1]:.4f}")
    print(f"  Edge: over={edge_over:+.4f}, under={edge_under:+.4f}")

    # Top 15 by |SHAP|
    pairs = list(zip(feature_cols, shap_row, X[0]))
    pairs.sort(key=lambda x: abs(x[1]), reverse=True)
    print(f"\n  {'rank':>4s}  {'feature':45s} {'value':>12s} {'shap':>10s}  push")
    for i, (name, s, v) in enumerate(pairs[:15], start=1):
        v_s = "NaN" if (isinstance(v, float) and np.isnan(v)) else f"{v:.4f}"
        push = "→ OVER" if s > 0 else "→ UNDER"
        print(f"  {i:>4d}  {name:45s} {v_s:>12s} {s:>+10.4f}  {push}")

    # Aggregate by category for the diagnosis
    cats = {"individual_finish_dur": 0.0, "individual_other": 0.0,
            "interaction_or_combined": 0.0, "market": 0.0,
            "cardio": 0.0, "style": 0.0}
    for name, s, _ in pairs:
        lname = name.lower()
        if "market" in lname:
            cats["market"] += abs(s)
        elif "cardio" in lname or "_pace" in lname or "_pct_reached_" in lname:
            cats["cardio"] += abs(s)
        elif lname.startswith("style_") or "_style_" in lname or "stance_" in lname:
            cats["style"] += abs(s)
        elif name.startswith(("combined_", "diff_")) or any(
            x in lname for x in ("differential", "mismatch", "matchup",
                                 "clash", "distance_advantage")
        ):
            cats["interaction_or_combined"] += abs(s)
        elif name.startswith(("f1_", "f2_")) and any(
            t in lname for t in ("finish_rate", "decision_rate",
                                 "fight_duration", "early_finish",
                                 "been_finished", "form_duration",
                                 "finish_round")
        ):
            cats["individual_finish_dur"] += abs(s)
        else:
            cats["individual_other"] += abs(s)

    total = sum(cats.values()) or 1
    print(f"\n  |SHAP| aggregated by category (full 192-feature row, not just top 15):")
    for k, v in sorted(cats.items(), key=lambda x: -x[1]):
        print(f"    {k:28s} {v:>7.3f}  ({100*v/total:>5.1f}%)")

    print()


if __name__ == "__main__":
    main()
