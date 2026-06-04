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
from features.cardio_pace import compute_cardio_pace_features
from features.venue_commission import compute_venue_commission_features
from features.elo import get_elo_table
from cardio.fatigue_features import compute_cardio_features
from styles.cluster import compute_style_vector
from predict.bet_log import record_bets
from predict.display import display_card_predictions
from predict.kelly import american_to_decimal, no_vig_probabilities, fractional_kelly, compute_edge
from scripts.resolve_bet_log import check_clv_gate
from models.train_over_under import CalibratedModel  # noqa: F401 — needed for pickle

console = Console()


_QUANTILE_BUNDLE_CACHE: dict | None = None


def _load_quantile_bundle() -> dict | None:
    """Load the duration quantile bundle once. Returns None if unavailable.

    Display-only: NEVER used to derive edges or bet sizing.
    """
    global _QUANTILE_BUNDLE_CACHE
    if _QUANTILE_BUNDLE_CACHE is not None:
        return _QUANTILE_BUNDLE_CACHE
    path = os.path.join(config.MODELS_DIR, "duration_quantile.pkl")
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        _QUANTILE_BUNDLE_CACHE = pickle.load(f)
    return _QUANTILE_BUNDLE_CACHE


def load_model(
    target: str = "over_2_5_rounds",
    model_type: str = "xgboost",
) -> dict[str, Any]:
    """Load a saved model and enforce the calibration gate.

    Refuses to return a model whose persisted OOF ECE exceeds
    ``config.ECE_THRESHOLD``. Override with ``ALLOW_BAD_ECE=1`` only for
    offline analysis — never for live betting.
    """
    model_path = os.path.join(config.MODELS_DIR, f"over_under_{target}_{model_type}.pkl")
    with open(model_path, "rb") as f:
        model_data = pickle.load(f)

    val_ece = model_data.get("val_ece")
    threshold = getattr(config, "ECE_THRESHOLD", 0.05)
    if val_ece is None:
        if os.environ.get("ALLOW_BAD_ECE") != "1":
            raise RuntimeError(
                f"Model {model_path} has no val_ece metadata. Retrain to embed it, "
                "or set ALLOW_BAD_ECE=1 for offline analysis."
            )
        console.print(f"[yellow]Warning: {target} model has no val_ece metadata.[/]")
    elif val_ece > threshold:
        msg = (
            f"Model {model_path} val_ece={val_ece:.4f} > threshold {threshold}. "
            "Miscalibrated models are unsafe for Kelly sizing."
        )
        if os.environ.get("ALLOW_BAD_ECE") == "1":
            console.print(f"[yellow]Warning: {msg}[/]")
        else:
            raise RuntimeError(msg)

    return model_data


def _print_clv_gate() -> None:
    """Print a banner describing whether the model is beating the close.

    Gate: one-sided t-test H0 mean CLV <= 0 over the last 50 resolved
    bets, and bootstrap 95% CI lower bound > 0. Both must hold to declare
    "beating close". If not enough resolved bets exist yet, prints an
    informational note. If they exist and the model is NOT beating close,
    prints a loud red warning — Kelly sizing a model that loses to the
    close is a slow ruin.
    """
    gate = check_clv_gate()
    if not gate.get("available"):
        reason = gate.get("reason", "unknown")
        if reason == "no_log":
            return
        console.print(
            f"[dim]CLV gate: {gate.get('n', 0)} resolved bets with CLV — "
            "need 50 before the gate can evaluate.[/]"
        )
        return

    msg = (
        f"CLV gate (last {gate['n']}): mean={gate['mean_pp']:+.2f}pp "
        f"p={gate['p']:.3f} 95% CI=[{gate['ci_lo_pp']:+.2f}, {gate['ci_hi_pp']:+.2f}]pp"
    )
    if gate["beating_close"]:
        console.print(f"[green]{msg} — beating the close.[/]")
    else:
        console.print(
            f"[bold red]{msg}\n"
            "  NOT BEATING THE CLOSE — do not use these recommendations "
            "for live betting. Paper-trade until CLV is significantly "
            "positive.[/]"
        )


def filter_top_lines_per_fight(
    predictions: list[dict[str, Any]],
    max_lines: int | None = None,
) -> list[dict[str, Any]]:
    """Cap correlated same-fight bets by keeping the highest-edge lines.

    Implements ``config.MAX_LINES_PER_FIGHT``. Multiple O/U lines on a
    single fight are correlated; betting all of them compounds variance
    and breaks independent-Kelly assumptions.
    """
    if max_lines is None:
        max_lines = getattr(config, "MAX_LINES_PER_FIGHT", 2)
    if max_lines <= 0:
        return predictions

    from collections import defaultdict

    by_fight: dict[str, list[tuple[float, dict]]] = defaultdict(list)
    for p in predictions:
        pred_over = p.get("pred_over_prob", 0.5)
        p_over_nv, p_under_nv = no_vig_probabilities(
            p.get("book_over_odds", -110),
            p.get("book_under_odds", -110),
        )
        best_edge = max(
            compute_edge(pred_over, p_over_nv),
            compute_edge(1 - pred_over, p_under_nv),
        )
        by_fight[p.get("fight", "")].append((best_edge, p))

    kept: list[dict[str, Any]] = []
    for _, items in by_fight.items():
        items.sort(key=lambda x: x[0], reverse=True)
        kept.extend(p for _, p in items[:max_lines])
    return kept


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

    # Compute features. Elo table only built when the gate is on; the
    # cache in features.elo handles repeat calls during card scoring.
    if getattr(config, "USE_ELO_FEATURES", False):
        elo_table = get_elo_table(conn)
    else:
        elo_table = None
    f1_feats = compute_fighter_features(conn, f1_id, today, elo_table=elo_table)
    f2_feats = compute_fighter_features(conn, f2_id, today, elo_table=elo_table)

    # Build a fake fight dict for fight-level features
    fight_dict = {
        "fighter1_id": f1_id,
        "fighter2_id": f2_id,
        "scheduled_rounds": scheduled_rounds,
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

    # Mirror engineer.py's diff list exactly so training/scoring share column
    # definitions. Missing → NaN (tree routes via missing branch) rather than
    # 0, which would fabricate "equal" for two fighters with no data.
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
        # P1.6 recency expansion: arithmetic last-3 features + layoff
        "last_3_fights_avg_duration", "last_3_fights_finish_rate",
        "days_since_last_fight",
        # Opponent-quality (Elo) differentials — must mirror engineer.py.
        # Listed unconditionally; when the gate is off, both fighters'
        # values are missing so the row[f"diff_{k}"] entry is NaN, which
        # the model column ordering simply skips (column not in
        # feature_cols), keeping behavior identical to pre-Elo.
        "elo", "avg_opp_elo",
        "quality_adj_finish_rate", "quality_adj_been_finished_rate",
    ]:
        f1_val = f1_feats.get(key)
        f2_val = f2_feats.get(key)
        if f1_val is not None and f2_val is not None:
            row[f"diff_{key}"] = f1_val - f2_val
        else:
            row[f"diff_{key}"] = np.nan

    for key, val in fight_feats.items():
        row[key] = val

    # Override cage size from caller (prediction context, no event_id)
    row["is_small_cage"] = is_small_cage

    # Legacy fatigue index features
    cardio_feats = compute_cardio_features(conn, f1_id, f2_id, today)
    for key, val in cardio_feats.items():
        row[key] = val if val is not None else 0

    # Cardio/pace features (per-fighter round-level pace decay). NaN preserved
    # because trees route missingness natively — mean-filling late-round data
    # would claim "average cardio" for fighters who never reached round 3.
    f1_cp = compute_cardio_pace_features(conn, f1_id, today)
    f2_cp = compute_cardio_pace_features(conn, f2_id, today)
    for key in f1_cp.keys():
        v1 = f1_cp.get(key)
        v2 = f2_cp.get(key)
        row[f"f1_{key}"] = v1
        row[f"f2_{key}"] = v2
        if v1 is not None and v2 is not None and not np.isnan(v1) and not np.isnan(v2):
            row[f"diff_{key}"] = v1 - v2
        else:
            row[f"diff_{key}"] = np.nan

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

    # Style matchup interactions (must match engineer.py exactly).
    from features.engineer import compute_style_clash_score
    clash = compute_style_clash_score(f1_style, f2_style)
    row["style_clash_score"] = np.nan if clash is None else clash

    if f1_style and f2_style:
        reach_diff = row.get("reach_differential")
        wrestle_diff = (f1_style.get("td_rate") or 0) - (f2_style.get("td_rate") or 0)
        striker_indicator = ((f1_style.get("distance_pct") or 0) + (f2_style.get("distance_pct") or 0)) / 2
        if reach_diff is not None:
            row["style_distance_advantage"] = float(reach_diff * wrestle_diff * striker_indicator)
        else:
            row["style_distance_advantage"] = np.nan
    else:
        row["style_distance_advantage"] = np.nan

    row["f1_has_history"] = 1 if f1_feats.get("num_fights", 0) >= config.MIN_FIGHTS_THRESHOLD else 0
    row["f2_has_history"] = 1 if f2_feats.get("num_fights", 0) >= config.MIN_FIGHTS_THRESHOLD else 0

    # Venue / commission features. At prediction time location is unknown
    # unless supplied; emit NaN so trees route via the missing branch rather
    # than invent a "neutral" commission. (Training emits NaN too when a
    # commission has < MIN_COMMISSION_FIGHTS priors.)
    venue_feats = compute_venue_commission_features(conn, today, None)
    for key, val in venue_feats.items():
        row[key] = val

    # Market features — derived from the book odds passed in for THIS line.
    # Other lines default to missing (the caller can score each line
    # separately via score_fight_all_lines).
    from features.market_features import get_market_feature_columns

    for col in get_market_feature_columns():
        row[col] = None
    try:
        p_over_nv, _ = no_vig_probabilities(book_over_odds, book_under_odds)
    except Exception:
        p_over_nv = None
    if p_over_nv is not None:
        row["market_has_any_odds"] = 1
        row["market_line_count"] = 1
        # Assign to the specific line this call is about
        line_to_key = {
            "O/U 1.5": "market_p_over_1_5",
            "O/U 2.5": "market_p_over_2_5",
            "O/U 3.5": "market_p_over_3_5",
            "O/U 4.5": "market_p_over_4_5",
        }
        key = line_to_key.get(book_line)
        if key:
            row[key] = p_over_nv
    else:
        row["market_has_any_odds"] = 0
        row["market_line_count"] = 0

    # Create feature array in correct column order. Preserve NaN for the
    # same columns engineer.py exempts from its imputer (market + cardio-pace
    # + venue/commission) so trees route via the missing-value branch. Other
    # cols get 0-filled to match historical training behaviour.
    from features.cardio_pace import get_cardio_diff_and_f1_f2_columns
    from features.venue_commission import get_venue_commission_feature_columns
    nan_preserve_cols = set(get_market_feature_columns())
    nan_preserve_cols.update(get_cardio_diff_and_f1_f2_columns())
    nan_preserve_cols.update(get_venue_commission_feature_columns())

    def _coerce(col):
        v = row.get(col)
        if col in nan_preserve_cols:
            return np.nan if v is None else v
        return 0 if v is None else v

    X = np.array([[_coerce(col) for col in feature_cols]], dtype=float)
    pred_proba = model.predict_proba(X)[0][1]

    # Estimate duration from average of both fighters
    f1_avg = f1_feats.get("avg_fight_duration") or 600
    f2_avg = f2_feats.get("avg_fight_duration") or 600
    est_duration = (f1_avg + f2_avg) / 2

    # Optional quantile duration band (display only — NEVER used for betting).
    dur_p10 = dur_p50 = dur_p90 = None
    q_bundle = _load_quantile_bundle()
    if q_bundle is not None:
        q_feature_cols = q_bundle["feature_cols"]
        Xq = np.array(
            [[_coerce(col) for col in q_feature_cols]], dtype=float
        )
        # Quantile models were trained on zero-filled features (no NaN),
        # so replace NaN (from market cols) with 0 for this prediction.
        Xq = np.nan_to_num(Xq, nan=0.0)
        alphas = q_bundle["alphas"]
        preds = {a: float(q_bundle["models"][a].predict(Xq)[0]) for a in alphas}
        if 0.1 in preds:
            dur_p10 = preds[0.1]
        if 0.5 in preds:
            dur_p50 = preds[0.5]
        if 0.9 in preds:
            dur_p90 = preds[0.9]

    if should_close:
        conn.close()

    f1_num_fights = f1_feats.get("num_fights", 0)
    f2_num_fights = f2_feats.get("num_fights", 0)

    return {
        "fight": f"{fighter1_name} vs {fighter2_name}",
        "scheduled_rounds": scheduled_rounds,
        "pred_duration_seconds": est_duration,
        "pred_duration_p10": dur_p10,
        "pred_duration_p50": dur_p50,
        "pred_duration_p90": dur_p90,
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

    # Cap correlated same-fight bets (multiple O/U lines on one fight).
    before = len(predictions)
    predictions = filter_top_lines_per_fight(predictions)
    dropped = before - len(predictions)
    if dropped:
        console.print(
            f"[dim]Dropped {dropped} correlated line(s) "
            f"(MAX_LINES_PER_FIGHT={config.MAX_LINES_PER_FIGHT}).[/]"
        )

    _print_clv_gate()

    display_card_predictions(predictions, event_name=event_name, bankroll=bankroll)

    log_summary = record_bets(event_name, predictions)
    if log_summary["new"] or log_summary["updated"]:
        console.print(
            f"[dim]Bet log: {log_summary['new']} new, {log_summary['updated']} updated "
            f"→ {log_summary['log_path']}[/]"
        )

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
        valid_lines = list(getattr(config, "ENABLED_OU_LINES_3R", ["O/U 1.5", "O/U 2.5"]))
    else:
        valid_lines = list(getattr(
            config,
            "ENABLED_OU_LINES_5R",
            ["O/U 1.5", "O/U 2.5", "O/U 3.5", "O/U 4.5"],
        ))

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
