"""Rich terminal display for fight card predictions."""

from typing import Any

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text

import config
from predict.kelly import (
    american_to_decimal,
    compute_edge,
    fractional_kelly,
    no_vig_probabilities,
)

console = Console()


def display_card_predictions(
    predictions: list[dict[str, Any]],
    event_name: str = "UFC Fight Card",
    bankroll: float = 0,
) -> None:
    """Display fight card predictions in a rich table.

    Args:
        predictions: List of prediction dicts with keys:
            - fight: "Fighter A vs Fighter B"
            - scheduled_rounds: 3 or 5
            - pred_duration_seconds: predicted duration in seconds
            - pred_over_prob: P(over the line)
            - book_line: e.g., "O/U 2.5"
            - book_over_odds: American odds for over (e.g., -110)
            - book_under_odds: American odds for under (e.g., -110)
        event_name: Name of the event.
    """
    table = Table(
        title=f"{event_name} — Over/Under Round Predictions",
        show_header=True,
        header_style="bold cyan",
        border_style="bright_black",
        title_style="bold white",
        padding=(0, 1),
    )

    table.add_column("#", justify="center", style="dim")
    table.add_column("Bet", justify="center", min_width=10)
    table.add_column("Fight", style="white", min_width=20)
    table.add_column("Odds", justify="center")
    table.add_column("Edge", justify="center")
    # Quantile band (p10–p50–p90) is informational only — not fed into
    # edge or wager. Shows 80% predictive interval as round-count band.
    table.add_column("Dur p10–p50–p90", justify="center", style="dim")
    if bankroll > 0:
        table.add_column("Wager", justify="center")

    bet_num = 0
    for pred in predictions:
        duration_s = pred.get("pred_duration_seconds", 0)
        pred_over = pred.get("pred_over_prob", 0.5)

        # Book line — skip when odds missing. Defaulting to -110/-110 would
        # manufacture a phantom 50/50 no-vig prior and synthesize edges.
        book_over_odds = pred.get("book_over_odds")
        book_under_odds = pred.get("book_under_odds")
        if book_over_odds is None or book_under_odds is None:
            continue
        p_over_nv, p_under_nv = no_vig_probabilities(book_over_odds, book_under_odds)

        # Edge computation (vs. de-vigged book probabilities)
        over_edge = compute_edge(pred_over, p_over_nv)
        under_edge = compute_edge(1 - pred_over, p_under_nv)

        # Decide bet direction. Edge cap applies symmetrically to extreme
        # over- and under-favorites — see config.USE_EDGE_CAP. Per-line
        # threshold via get_edge_cap_threshold (falls back to the global
        # for lines absent from EDGE_CAP_MAX_MODEL_P_BY_LINE).
        use_edge_cap = getattr(config, "USE_EDGE_CAP", False)
        _line_to_target = {
            "O/U 1.5": "over_1_5_rounds",
            "O/U 2.5": "over_2_5_rounds",
            "O/U 3.5": "over_3_5_rounds",
            "O/U 4.5": "over_4_5_rounds",
        }
        _target = _line_to_target.get(pred.get("book_line", "O/U 2.5"))
        if hasattr(config, "get_edge_cap_threshold"):
            edge_cap_thr = config.get_edge_cap_threshold(_target)
        else:
            edge_cap_thr = getattr(config, "EDGE_CAP_MAX_MODEL_P", 0.80)
        over_capped = use_edge_cap and pred_over > edge_cap_thr
        under_capped = use_edge_cap and (1 - pred_over) > edge_cap_thr
        # Kelly taper: smooth reduction of the Kelly multiplier at high
        # edges. See config.USE_KELLY_TAPER and the WF kernel's mirror
        # in scripts/walk_forward_backtest.py:_run_window.
        use_kelly_taper = getattr(config, "USE_KELLY_TAPER", False)
        taper_start = getattr(config, "KELLY_TAPER_START_EDGE", 0.10)
        taper_floor = getattr(config, "KELLY_TAPER_FLOOR", 0.0)
        taper_end = 0.30

        def _taper_mult(e):
            if not use_kelly_taper or e <= taper_start:
                return 1.0
            if e >= taper_end:
                return taper_floor
            frac = (e - taper_start) / (taper_end - taper_start)
            return 1.0 - frac * (1.0 - taper_floor)

        if over_edge > config.EDGE_THRESHOLD and not over_capped:
            bet_side = "OVER"
            line_val = pred.get("book_line", "O/U 2.5").replace("O/U ", "")
            edge = over_edge
            odds = book_over_odds
            decimal_odds = american_to_decimal(odds)
            kelly = fractional_kelly(pred_over, decimal_odds, config.KELLY_FRACTION)
            kelly *= _taper_mult(over_edge)
        elif under_edge > config.EDGE_THRESHOLD and not under_capped:
            bet_side = "UNDER"
            line_val = pred.get("book_line", "O/U 2.5").replace("O/U ", "")
            edge = under_edge
            odds = book_under_odds
            decimal_odds = american_to_decimal(odds)
            kelly = fractional_kelly(1 - pred_over, decimal_odds, config.KELLY_FRACTION)
            kelly *= _taper_mult(under_edge)
        else:
            bet_side = "NO BET"
            edge = max(over_edge, under_edge)
            kelly = 0.0
            odds = 0
            line_val = ""

        # Skip NO BET rows
        if bet_side == "NO BET":
            continue

        bet_num += 1

        # Color coding
        if edge > 0.10:
            edge_style = "bold green"
            bet_style = "bold green"
        elif edge > config.EDGE_THRESHOLD:
            edge_style = "green"
            bet_style = "green"
        else:
            edge_style = "yellow"
            bet_style = "dim"

        edge_text = Text(f"+{edge:.1%}", style=edge_style)
        bet_text = Text(f"{bet_side} {line_val}", style=bet_style)
        odds_text = Text(f"{odds:+d}", style="white")

        def _rounds(v):
            return f"{v / config.ROUND_DURATION_SECONDS:.1f}" if v else "—"

        band_p10 = pred.get("pred_duration_p10")
        band_p50 = pred.get("pred_duration_p50")
        band_p90 = pred.get("pred_duration_p90")
        band_text = (
            f"{_rounds(band_p10)}–{_rounds(band_p50)}–{_rounds(band_p90)}"
            if band_p10 is not None else "—"
        )

        row_data = [
            str(bet_num),
            bet_text,
            pred["fight"],
            odds_text,
            edge_text,
            band_text,
        ]
        if bankroll > 0:
            wager = round(kelly * bankroll)
            wager_text = Text(f"${wager}", style=edge_style)
            row_data.append(wager_text)
        table.add_row(*row_data)

    console.print()
    console.print(table)
    console.print()

    # Flag high-confidence bets
    high_conf = [p for p in predictions if _get_best_edge(p) > 0.10]
    if high_conf:
        console.print(Panel(
            "\n".join(
                f"  [bold green]★[/] {p['fight']} — Edge: {_get_best_edge(p):+.1%}"
                for p in high_conf
            ),
            title="[bold]High-Confidence Bets (Edge > 10%)[/]",
            border_style="green",
        ))


def _get_best_edge(pred: dict) -> float:
    """Get the best edge (over or under) for a prediction.

    Returns 0.0 when odds are missing — no synthetic de-vigged prior.
    """
    pred_over = pred.get("pred_over_prob", 0.5)
    book_over_odds = pred.get("book_over_odds")
    book_under_odds = pred.get("book_under_odds")
    if book_over_odds is None or book_under_odds is None:
        return 0.0
    p_over_nv, p_under_nv = no_vig_probabilities(book_over_odds, book_under_odds)
    over_edge = compute_edge(pred_over, p_over_nv)
    under_edge = compute_edge(1 - pred_over, p_under_nv)
    return max(over_edge, under_edge)
