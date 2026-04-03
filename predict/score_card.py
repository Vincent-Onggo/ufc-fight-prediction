"""Score upcoming fight cards and generate betting recommendations.

Usage:
    python -m predict.score_card --card examples/ufc310.json
    python -m predict.score_card --interactive
"""

import argparse
import json
import os
import pickle
import sys
from typing import Any, Optional

import numpy as np
import pandas as pd
from rich.console import Console
from rich.prompt import Prompt

import config
from database.db import get_connection
from features.duration_features import compute_fighter_features, compute_fight_level_features
from features.feature_config import WEIGHT_CLASS_ENCODING
from cardio.fatigue_features import compute_cardio_features
from styles.cluster import compute_style_vector
from predict.display import display_card_predictions
from predict.kelly import american_to_decimal, implied_probability, fractional_kelly, compute_edge
from models.train_over_under import CalibratedModel  # noqa: F401 — needed for pickle

console = Console()


def load_model(
    target: str = "over_2_5_rounds",
    model_type: str = "xgboost",
) -> dict[str, Any]:
    """Load a saved model."""
    model_path = os.path.join(config.MODELS_DIR, f"over_under_{target}_{model_type}.pkl")
    with open(model_path, "rb") as f:
        return pickle.load(f)


def score_fight(
    fighter1_name: str,
    fighter2_name: str,
    scheduled_rounds: int = 3,
    book_line: str = "O/U 2.5",
    book_over_odds: int = -110,
    book_under_odds: int = -110,
    model_data: Optional[dict] = None,
    conn: Optional[Any] = None,
    is_small_cage: int = 0,
) -> dict[str, Any]:
    """Score a single fight and return prediction dict.

    Args:
        fighter1_name: Name of fighter 1.
        fighter2_name: Name of fighter 2.
        scheduled_rounds: 3 or 5.
        book_line: Sportsbook line string (e.g., "O/U 2.5").
        book_over_odds: American odds for Over.
        book_under_odds: American odds for Under.
        model_data: Loaded model dict. If None, loads default.
        conn: DB connection. If None, creates one.

    Returns:
        Prediction dict for display_card_predictions().
    """
    if model_data is None:
        model_data = load_model()

    should_close = False
    if conn is None:
        conn = get_connection()
        should_close = True

    model = model_data["model"]
    feature_cols = model_data["feature_cols"]

    # Look up fighters by name
    f1 = conn.execute(
        "SELECT fighter_id FROM fighters WHERE LOWER(name) = LOWER(?)", (fighter1_name,)
    ).fetchone()
    f2 = conn.execute(
        "SELECT fighter_id FROM fighters WHERE LOWER(name) = LOWER(?)", (fighter2_name,)
    ).fetchone()

    if not f1:
        # Try partial match
        f1 = conn.execute(
            "SELECT fighter_id FROM fighters WHERE LOWER(name) LIKE ?",
            (f"%{fighter1_name.lower()}%",),
        ).fetchone()
    if not f2:
        f2 = conn.execute(
            "SELECT fighter_id FROM fighters WHERE LOWER(name) LIKE ?",
            (f"%{fighter2_name.lower()}%",),
        ).fetchone()

    if not f1 or not f2:
        missing = []
        if not f1:
            missing.append(fighter1_name)
        if not f2:
            missing.append(fighter2_name)
        console.print(f"[red]Fighter(s) not found in DB: {', '.join(missing)}[/]")
        return {
            "fight": f"{fighter1_name} vs {fighter2_name}",
            "scheduled_rounds": scheduled_rounds,
            "pred_duration_seconds": 0,
            "pred_over_prob": 0.5,
            "book_line": book_line,
            "book_over_odds": book_over_odds,
            "book_under_odds": book_under_odds,
        }

    f1_id = f1["fighter_id"]
    f2_id = f2["fighter_id"]

    # Use today as the "before date" for features
    from datetime import date
    today = date.today().isoformat()

    # Compute features
    f1_feats = compute_fighter_features(conn, f1_id, today)
    f2_feats = compute_fighter_features(conn, f2_id, today)

    # Build a fake fight dict for fight-level features
    fight_dict = {
        "fighter1_id": f1_id,
        "fighter2_id": f2_id,
        "scheduled_rounds": scheduled_rounds,
        "is_title_fight": 1 if scheduled_rounds == 5 else 0,
        "is_main_event": 0,
        "weight_class": "",
        "referee_id": None,
        "event_date": today,
    }

    fight_feats = compute_fight_level_features(conn, fight_dict, f1_feats, f2_feats)

    # Build feature vector
    row = {}
    for prefix, feats in [("f1_", f1_feats), ("f2_", f2_feats)]:
        for key, val in feats.items():
            row[prefix + key] = val

    for key in [
        "avg_fight_duration", "finish_rate", "decision_rate",
        "been_finished_rate", "sig_strikes_per_min", "sig_strike_accuracy",
        "takedowns_per_15min", "takedown_accuracy", "takedown_defense",
        "absorbed_per_min", "age",
        # Recency-weighted differentials
        "recent_finish_rate", "recent_decision_rate",
        "recent_been_finished_rate", "recent_sig_strikes_per_min",
        "recent_sig_strike_accuracy", "recent_takedowns_per_15min",
        "recent_takedown_accuracy", "recent_takedown_defense",
        "recent_absorbed_per_min",
    ]:
        f1_val = f1_feats.get(key)
        f2_val = f2_feats.get(key)
        if f1_val is not None and f2_val is not None:
            row[f"diff_{key}"] = f1_val - f2_val
        else:
            row[f"diff_{key}"] = 0

    for key, val in fight_feats.items():
        row[key] = val

    # Override cage size from caller (prediction context, no event_id)
    row["is_small_cage"] = is_small_cage

    # Cardio features
    cardio_feats = compute_cardio_features(conn, f1_id, f2_id, today)
    for key, val in cardio_feats.items():
        row[key] = val if val is not None else 0

    # Style vector features
    f1_style = compute_style_vector(conn, f1_id, today)
    f2_style = compute_style_vector(conn, f2_id, today)
    style_keys = [
        "striking_rate", "striking_accuracy", "head_pct", "body_pct",
        "leg_pct", "distance_pct", "clinch_pct", "ground_pct",
        "td_rate", "td_accuracy", "sub_rate", "ctrl_per_fight", "kd_rate",
    ]
    for key in style_keys:
        f1_val = f1_style.get(key) if f1_style else None
        f2_val = f2_style.get(key) if f2_style else None
        row[f"f1_style_{key}"] = f1_val if f1_val is not None else 0
        row[f"f2_style_{key}"] = f2_val if f2_val is not None else 0
        if f1_val is not None and f2_val is not None:
            row[f"diff_style_{key}"] = f1_val - f2_val
        else:
            row[f"diff_style_{key}"] = 0

    row["f1_has_history"] = 1 if f1_feats.get("num_fights", 0) >= config.MIN_FIGHTS_THRESHOLD else 0
    row["f2_has_history"] = 1 if f2_feats.get("num_fights", 0) >= config.MIN_FIGHTS_THRESHOLD else 0

    # Create feature array in correct column order
    X = np.array([[row.get(col, 0) or 0 for col in feature_cols]])
    pred_proba = model.predict_proba(X)[0][1]

    # Estimate duration from average of both fighters
    f1_avg = f1_feats.get("avg_fight_duration") or 600
    f2_avg = f2_feats.get("avg_fight_duration") or 600
    est_duration = (f1_avg + f2_avg) / 2

    if should_close:
        conn.close()

    f1_num_fights = f1_feats.get("num_fights", 0)
    f2_num_fights = f2_feats.get("num_fights", 0)

    return {
        "fight": f"{fighter1_name} vs {fighter2_name}",
        "scheduled_rounds": scheduled_rounds,
        "pred_duration_seconds": est_duration,
        "pred_over_prob": pred_proba,
        "book_line": book_line,
        "book_over_odds": book_over_odds,
        "book_under_odds": book_under_odds,
        "f1_num_fights": f1_num_fights,
        "f2_num_fights": f2_num_fights,
    }


def score_card_from_json(json_path: str, bankroll: float = 0) -> None:
    """Score a fight card from a JSON file.

    JSON format:
    {
        "event_name": "UFC 310",
        "fights": [
            {
                "fighter1": "Fighter A",
                "fighter2": "Fighter B",
                "scheduled_rounds": 3,
                "book_line": "O/U 2.5",
                "book_over_odds": -110,
                "book_under_odds": -110
            },
            ...
        ]
    }
    """
    with open(json_path) as f:
        card = json.load(f)

    event_name = card.get("event_name", "UFC Fight Card")
    fights = card.get("fights", [])

    # Pre-load models for each line type
    line_to_target = {
        "O/U 1.5": "over_1_5_rounds",
        "O/U 2.5": "over_2_5_rounds",
        "O/U 3.5": "over_3_5_rounds",
        "O/U 4.5": "over_4_5_rounds",
    }
    models_cache = {}
    conn = get_connection()

    predictions = []
    for fight in fights:
        book_line = fight.get("book_line", "O/U 2.5")
        target = line_to_target.get(book_line, "over_2_5_rounds")
        if target not in models_cache:
            models_cache[target] = load_model(target=target)
        pred = score_fight(
            fighter1_name=fight["fighter1"],
            fighter2_name=fight["fighter2"],
            scheduled_rounds=fight.get("scheduled_rounds", 3),
            book_line=book_line,
            book_over_odds=fight.get("book_over_odds", -110),
            book_under_odds=fight.get("book_under_odds", -110),
            model_data=models_cache[target],
            conn=conn,
        )
        predictions.append(pred)

    conn.close()

    # Filter out fights where either fighter lacks sufficient history
    skipped = [p for p in predictions if p.get("f1_num_fights", 0) < config.MIN_FIGHTS_THRESHOLD
               or p.get("f2_num_fights", 0) < config.MIN_FIGHTS_THRESHOLD]
    predictions = [p for p in predictions if p.get("f1_num_fights", 0) >= config.MIN_FIGHTS_THRESHOLD
                   and p.get("f2_num_fights", 0) >= config.MIN_FIGHTS_THRESHOLD]

    if skipped:
        console.print(f"\n[yellow]Skipped {len(skipped)} fight(s) — insufficient UFC history "
                      f"(< {config.MIN_FIGHTS_THRESHOLD} fights):[/]")
        for s in skipped:
            console.print(f"  [dim]{s['fight']} "
                          f"({s.get('f1_num_fights', 0)}/{s.get('f2_num_fights', 0)} fights)[/]")

    display_card_predictions(predictions, event_name=event_name, bankroll=bankroll)

    # Export to CSV
    csv_path = json_path.replace(".json", "_predictions.csv")
    pd.DataFrame(predictions).to_csv(csv_path, index=False)
    console.print(f"Predictions exported to {csv_path}")


def interactive_mode() -> None:
    """Interactive mode for scoring individual fights."""
    console.print("[bold]UFC Over/Under Prediction — Interactive Mode[/]\n")

    model_data = load_model()
    conn = get_connection()

    while True:
        f1 = Prompt.ask("\nFighter 1 (or 'quit')")
        if f1.lower() == "quit":
            break

        f2 = Prompt.ask("Fighter 2")
        rounds = int(Prompt.ask("Scheduled rounds", default="3"))
        over_odds = int(Prompt.ask("Book Over odds (American)", default="-110"))
        under_odds = int(Prompt.ask("Book Under odds (American)", default="-110"))
        line = Prompt.ask("Line", default="O/U 2.5")

        pred = score_fight(f1, f2, rounds, line, over_odds, under_odds, model_data, conn)
        if pred.get("f1_num_fights", 0) < config.MIN_FIGHTS_THRESHOLD or \
           pred.get("f2_num_fights", 0) < config.MIN_FIGHTS_THRESHOLD:
            console.print(f"\n[yellow]Low confidence — insufficient UFC history "
                          f"({pred.get('f1_num_fights', 0)}/{pred.get('f2_num_fights', 0)} fights). "
                          f"Minimum: {config.MIN_FIGHTS_THRESHOLD}[/]")
        display_card_predictions([pred])

    conn.close()


def score_fight_all_lines(
    fighter1_name: str,
    fighter2_name: str,
    scheduled_rounds: int = 3,
    book_odds: Optional[dict[str, tuple[int, int]]] = None,
    conn: Optional[Any] = None,
) -> list[dict[str, Any]]:
    """Score a fight across all available over/under lines.

    Args:
        book_odds: Dict mapping line -> (over_odds, under_odds) in American format.
                   e.g. {"O/U 1.5": (-150, +120), "O/U 2.5": (-110, -110)}
                   If None, uses -110/-110 defaults for all lines.

    Returns:
        List of prediction dicts, one per line.
    """
    if book_odds is None:
        book_odds = {}

    should_close = False
    if conn is None:
        conn = get_connection()
        should_close = True

    line_to_target = {
        "O/U 1.5": "over_1_5_rounds",
        "O/U 2.5": "over_2_5_rounds",
        "O/U 3.5": "over_3_5_rounds",
        "O/U 4.5": "over_4_5_rounds",
    }

    # Filter lines by scheduled rounds
    if scheduled_rounds == 3:
        valid_lines = ["O/U 1.5", "O/U 2.5"]
    else:
        valid_lines = ["O/U 1.5", "O/U 2.5", "O/U 3.5", "O/U 4.5"]

    predictions = []
    models_cache = {}

    for line in valid_lines:
        target = line_to_target[line]
        try:
            if target not in models_cache:
                models_cache[target] = load_model(target=target)
        except FileNotFoundError:
            continue

        over_odds, under_odds = book_odds.get(line, (-110, -110))

        pred = score_fight(
            fighter1_name=fighter1_name,
            fighter2_name=fighter2_name,
            scheduled_rounds=scheduled_rounds,
            book_line=line,
            book_over_odds=over_odds,
            book_under_odds=under_odds,
            model_data=models_cache[target],
            conn=conn,
        )
        predictions.append(pred)

    if should_close:
        conn.close()

    return predictions


def score_fight_with_db_odds(
    fight_id: str,
    fighter1_name: str,
    fighter2_name: str,
    scheduled_rounds: int = 3,
    target: str = "over_2_5_rounds",
    model_data: Optional[dict] = None,
    conn: Optional[Any] = None,
) -> dict[str, Any]:
    """Score a fight using odds stored in the database.

    Looks up historical odds from odds_rounds table for the given fight.
    """
    import re
    from database.db import get_odds_for_fight

    if conn is None:
        conn = get_connection()

    # Convert target to line_type
    m = re.search(r"over_(\d+)_(\d+)_rounds", target)
    line_type = f"over_under_{m.group(1)}.{m.group(2)}" if m else target

    odds_row = get_odds_for_fight(conn, fight_id, line_type)

    if odds_row:
        book_over_odds = odds_row["over_odds"]
        book_under_odds = odds_row["under_odds"]
    else:
        book_over_odds = -110
        book_under_odds = -110

    book_line = f"O/U {m.group(1)}.{m.group(2)}" if m else "O/U 2.5"

    return score_fight(
        fighter1_name=fighter1_name,
        fighter2_name=fighter2_name,
        scheduled_rounds=scheduled_rounds,
        book_line=book_line,
        book_over_odds=book_over_odds,
        book_under_odds=book_under_odds,
        model_data=model_data,
        conn=conn,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score UFC fight cards")
    parser.add_argument("--card", type=str, help="Path to fight card JSON file")
    parser.add_argument("--interactive", action="store_true", help="Interactive mode")
    parser.add_argument("--bankroll", type=float, default=0, help="Bankroll for bet sizing (e.g., 300)")
    parser.add_argument(
        "--use-db-odds", action="store_true",
        help="Use historical odds from database instead of manual input",
    )
    args = parser.parse_args()

    if args.card:
        score_card_from_json(args.card, bankroll=args.bankroll)
    elif args.interactive:
        interactive_mode()
    else:
        parser.print_help()
