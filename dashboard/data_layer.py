"""Cached data loading layer for the Streamlit dashboard."""

import os
import sys
import pickle
from typing import Any, Optional

import numpy as np
import pandas as pd
import streamlit as st

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from database.db import get_connection
from models.train_over_under import CalibratedModel  # noqa: F401 — needed for pickle


@st.cache_resource
def load_model(target: str = "over_2_5_rounds", model_type: str = "xgboost") -> dict[str, Any]:
    """Load a saved model from disk."""
    model_path = os.path.join(config.MODELS_DIR, f"over_under_{target}_{model_type}.pkl")
    with open(model_path, "rb") as f:
        return pickle.load(f)


@st.cache_data(ttl=3600)
def get_db_stats() -> dict[str, Any]:
    """Get high-level database statistics."""
    conn = get_connection()
    stats = {
        "total_fights": conn.execute("SELECT COUNT(*) FROM fights").fetchone()[0],
        "total_fighters": conn.execute("SELECT COUNT(*) FROM fighters").fetchone()[0],
        "total_events": conn.execute("SELECT COUNT(*) FROM events").fetchone()[0],
        "date_range_start": conn.execute("SELECT MIN(date) FROM events").fetchone()[0],
        "date_range_end": conn.execute("SELECT MAX(date) FROM events").fetchone()[0],
        "total_round_stats": conn.execute("SELECT COUNT(*) FROM round_stats").fetchone()[0],
    }
    conn.close()
    return stats


@st.cache_data(ttl=3600)
def get_fights_per_year() -> pd.DataFrame:
    """Get fight count per year for the timeline chart."""
    conn = get_connection()
    rows = conn.execute(
        """SELECT SUBSTR(event_date, 1, 4) as year, COUNT(*) as count
           FROM fights WHERE event_date IS NOT NULL
           GROUP BY year ORDER BY year"""
    ).fetchall()
    conn.close()
    return pd.DataFrame([dict(r) for r in rows])


@st.cache_data(ttl=3600)
def get_weight_class_distribution() -> pd.DataFrame:
    """Get fight count per weight class."""
    conn = get_connection()
    rows = conn.execute(
        """SELECT weight_class, COUNT(*) as count
           FROM fights WHERE weight_class IS NOT NULL AND weight_class != ''
           GROUP BY weight_class ORDER BY count DESC"""
    ).fetchall()
    conn.close()
    return pd.DataFrame([dict(r) for r in rows])


@st.cache_data(ttl=3600)
def get_finish_method_distribution() -> pd.DataFrame:
    """Get fight outcomes by method."""
    conn = get_connection()
    rows = conn.execute(
        """SELECT
             CASE
               WHEN method LIKE '%KO%' OR method LIKE '%TKO%' THEN 'KO/TKO'
               WHEN method LIKE '%SUB%' THEN 'Submission'
               WHEN method LIKE '%DEC%' OR method LIKE '%Decision%' THEN 'Decision'
               ELSE 'Other'
             END as method_group,
             COUNT(*) as count
           FROM fights WHERE method IS NOT NULL
           GROUP BY method_group ORDER BY count DESC"""
    ).fetchall()
    conn.close()
    return pd.DataFrame([dict(r) for r in rows])


@st.cache_data(ttl=3600)
def get_fighter_list() -> list[str]:
    """Get all fighter names for autocomplete."""
    conn = get_connection()
    rows = conn.execute("SELECT name FROM fighters ORDER BY name").fetchall()
    conn.close()
    return [r["name"] for r in rows]


@st.cache_data(ttl=3600)
def get_fighter_profile(fighter_name: str) -> dict[str, Any]:
    """Get a fighter's profile including stats, style, and cardio."""
    from features.duration_features import compute_fighter_features
    from styles.cluster import compute_style_vector
    from cardio.cardio_index import compute_cardio_index
    from datetime import date

    conn = get_connection()
    fighter = conn.execute(
        "SELECT * FROM fighters WHERE LOWER(name) = LOWER(?)", (fighter_name,)
    ).fetchone()
    if not fighter:
        conn.close()
        return {}

    fighter = dict(fighter)
    today = date.today().isoformat()
    fid = fighter["fighter_id"]

    # Fight history
    fights = conn.execute(
        """SELECT f.*, e.name as event_name FROM fights f
           JOIN events e ON f.event_id = e.event_id
           WHERE (f.fighter1_id = ? OR f.fighter2_id = ?)
           ORDER BY f.event_date DESC""",
        (fid, fid),
    ).fetchall()

    fighter["num_fights"] = len(fights)
    fighter["features"] = compute_fighter_features(conn, fid, today)
    fighter["style"] = compute_style_vector(conn, fid, today)

    # Cardio index (returns float or None)
    try:
        fighter["cardio_index"] = compute_cardio_index(conn, fid, today)
    except Exception:
        fighter["cardio_index"] = None

    conn.close()
    return fighter


@st.cache_data(ttl=3600)
def get_feature_matrix_cached() -> pd.DataFrame:
    """Build and cache the full feature matrix."""
    from features.engineer import build_feature_matrix, impute_with_weight_class_averages
    df = build_feature_matrix()
    df = impute_with_weight_class_averages(df)
    return df


@st.cache_data(ttl=3600)
def get_model_metrics(target: str = "over_2_5_rounds") -> dict[str, Any]:
    """Train (or load) a model and return metrics + predictions for evaluation."""
    from features.engineer import get_feature_columns, split_by_date

    df = get_feature_matrix_cached()
    df = df.dropna(subset=[target])
    df[target] = df[target].astype(int)

    train_df, val_df, test_df = split_by_date(df)
    feature_cols = get_feature_columns(df)

    results = {}
    for model_type in ["xgboost", "lightgbm", "logistic"]:
        try:
            model_data = load_model(target=target, model_type=model_type)
        except FileNotFoundError:
            continue

        model = model_data["model"]
        fc = model_data["feature_cols"]

        metrics = {}
        predictions = {}
        for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
            X = split_df[fc].values
            y = split_df[target].values
            y_proba = model.predict_proba(X)[:, 1]
            y_pred = (y_proba >= 0.5).astype(int)

            from sklearn.metrics import (
                brier_score_loss, log_loss, roc_auc_score,
                accuracy_score, f1_score,
            )
            metrics[split_name] = {
                "n_samples": len(y),
                "positive_rate": float(y.mean()),
                "roc_auc": float(roc_auc_score(y, y_proba)) if len(set(y)) > 1 else None,
                "brier_score": float(brier_score_loss(y, y_proba)),
                "log_loss": float(log_loss(y, y_proba)),
                "accuracy": float(accuracy_score(y, y_pred)),
                "f1": float(f1_score(y, y_pred)),
            }
            predictions[split_name] = {"y_true": y, "y_proba": y_proba}

        results[model_type] = {"metrics": metrics, "predictions": predictions}

    return results


@st.cache_data(ttl=3600)
def get_shap_values(target: str = "over_2_5_rounds", model_type: str = "xgboost") -> dict[str, Any]:
    """Compute SHAP values for the test set."""
    import shap
    from features.engineer import get_feature_columns, split_by_date

    df = get_feature_matrix_cached()
    df = df.dropna(subset=[target])
    df[target] = df[target].astype(int)

    _, _, test_df = split_by_date(df)

    model_data = load_model(target=target, model_type=model_type)
    fc = model_data["feature_cols"]
    model = model_data["model"]

    # Get base model for SHAP
    base_model = model.base_model if hasattr(model, "base_model") else model
    X_test = test_df[fc].values

    explainer = shap.TreeExplainer(base_model)
    shap_values = explainer.shap_values(X_test)

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    imp_df = pd.DataFrame({
        "feature": fc,
        "mean_abs_shap": mean_abs_shap,
    }).sort_values("mean_abs_shap", ascending=False)

    return {"shap_values": shap_values, "feature_cols": fc, "X_test": X_test, "importance": imp_df}


def _line_type_for_target(target: str) -> str:
    """Convert a model target name to the odds_rounds line_type.

    e.g. 'over_2_5_rounds' -> 'over_under_2.5'
    """
    import re
    m = re.search(r"over_(\d+)_(\d+)_rounds", target)
    if m:
        return f"over_under_{m.group(1)}.{m.group(2)}"
    return target


@st.cache_data(ttl=3600)
def get_backtest_data(target: str = "over_2_5_rounds", model_type: str = "xgboost") -> dict[str, Any]:
    """Run betting backtest using real sportsbook odds when available.

    Fights without odds data are skipped (not defaulted to even money).
    Falls back to even odds baseline only when no odds exist in the DB at all.
    """
    from features.engineer import get_feature_columns, split_by_date
    from database.db import get_odds_map
    from predict.kelly import implied_probability, american_to_decimal

    df = get_feature_matrix_cached()
    df = df.dropna(subset=[target])
    df[target] = df[target].astype(int)

    _, _, test_df = split_by_date(df)

    model_data = load_model(target=target, model_type=model_type)
    model = model_data["model"]
    fc = model_data["feature_cols"]

    X_test = test_df[fc].values
    y_test = test_df[target].values
    y_proba = model.predict_proba(X_test)[:, 1]
    fight_ids = test_df["fight_id"].values if "fight_id" in test_df.columns else None
    event_dates = test_df["event_date"].values

    # Load real odds from DB
    conn = get_connection()
    line_type = _line_type_for_target(target)
    odds_map = get_odds_map(conn, line_type)
    conn.close()

    has_real_odds = len(odds_map) > 0
    odds_coverage = 0
    odds_total = len(y_test)

    edge_thresholds = [0.02, 0.05, 0.08, 0.10, 0.15]
    initial_bankroll = 10000.0

    results = {}
    for threshold in edge_thresholds:
        bankroll = initial_bankroll
        equity = [bankroll]
        bets = 0
        wins = 0
        total_wagered = 0.0
        max_bankroll = bankroll
        max_drawdown = 0.0
        skipped_no_odds = 0

        for i in range(len(y_test)):
            model_p = y_proba[i]

            # Look up real odds for this fight
            fid = fight_ids[i] if fight_ids is not None else None
            fight_odds = odds_map.get(fid) if fid else None

            if has_real_odds and fight_odds is None:
                # Real odds exist for some fights but not this one — skip
                skipped_no_odds += 1
                equity.append(bankroll)
                continue

            if fight_odds:
                over_book_p = fight_odds["over_implied"]
                under_book_p = fight_odds["under_implied"]
                over_decimal = american_to_decimal(fight_odds["over_odds"])
                under_decimal = american_to_decimal(fight_odds["under_odds"])
                if threshold == edge_thresholds[0]:
                    odds_coverage += 1
            else:
                # No odds in DB at all — fall back to even money
                over_book_p = 0.5
                under_book_p = 0.5
                over_decimal = 2.0
                under_decimal = 2.0

            over_edge = model_p - over_book_p
            under_edge = (1 - model_p) - under_book_p

            bet_side = None
            edge = 0
            decimal_odds = 2.0
            if over_edge > threshold:
                bet_side = "over"
                edge = over_edge
                decimal_odds = over_decimal
            elif under_edge > threshold:
                bet_side = "under"
                edge = under_edge
                decimal_odds = under_decimal

            if bet_side:
                kelly = config.KELLY_FRACTION * max(0, edge / (decimal_odds - 1)) if decimal_odds > 1 else 0
                wager = bankroll * min(kelly, 0.10)
                if wager < 1.0:
                    equity.append(bankroll)
                    continue

                bets += 1
                total_wagered += wager
                won = (bet_side == "over" and y_test[i] == 1) or \
                      (bet_side == "under" and y_test[i] == 0)
                if won:
                    bankroll += wager * (decimal_odds - 1)
                    wins += 1
                else:
                    bankroll -= wager

                max_bankroll = max(max_bankroll, bankroll)
                drawdown = (max_bankroll - bankroll) / max_bankroll
                max_drawdown = max(max_drawdown, drawdown)

            equity.append(bankroll)

        roi = ((bankroll - initial_bankroll) / total_wagered * 100) if total_wagered > 0 else 0
        win_rate = (wins / bets * 100) if bets > 0 else 0

        results[threshold] = {
            "equity": equity,
            "total_bets": bets,
            "wins": wins,
            "win_rate": win_rate,
            "roi": roi,
            "final_bankroll": bankroll,
            "profit": bankroll - initial_bankroll,
            "max_drawdown": max_drawdown * 100,
            "total_wagered": total_wagered,
            "skipped_no_odds": skipped_no_odds,
        }

    return {
        "results": results,
        "initial_bankroll": initial_bankroll,
        "event_dates": event_dates,
        "odds_source": "sportsbook" if has_real_odds else "even_money_baseline",
        "odds_coverage": odds_coverage,
        "odds_total": odds_total,
    }


@st.cache_data(ttl=3600)
def get_matchup_matrix() -> pd.DataFrame:
    """Get the archetype matchup matrix."""
    from styles.matchup_matrix import build_matchup_matrix
    from datetime import date
    conn = get_connection()
    matrix = build_matchup_matrix(conn, before_date=date.today().isoformat())
    conn.close()
    return matrix
