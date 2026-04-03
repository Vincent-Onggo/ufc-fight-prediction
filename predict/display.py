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
    implied_probability,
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
    if bankroll > 0:
        table.add_column("Wager", justify="center")

    bet_num = 0
    for pred in predictions:
        duration_s = pred.get("pred_duration_seconds", 0)
        pred_over = pred.get("pred_over_prob", 0.5)

        # Book line
        book_over_odds = pred.get("book_over_odds", -110)
        book_under_odds = pred.get("book_under_odds", -110)
        book_over_impl = implied_probability(book_over_odds)

        # Edge computation
        over_edge = compute_edge(pred_over, book_over_impl)
        under_edge = compute_edge(1 - pred_over, 1 - book_over_impl)

        # Decide bet direction
        if over_edge > config.EDGE_THRESHOLD:
            bet_side = "OVER"
            line_val = pred.get("book_line", "O/U 2.5").replace("O/U ", "")
            edge = over_edge
            odds = book_over_odds
            decimal_odds = american_to_decimal(odds)
            kelly = fractional_kelly(pred_over, decimal_odds, config.KELLY_FRACTION)
        elif under_edge > config.EDGE_THRESHOLD:
            bet_side = "UNDER"
            line_val = pred.get("book_line", "O/U 2.5").replace("O/U ", "")
            edge = under_edge
            odds = book_under_odds
            decimal_odds = american_to_decimal(odds)
            kelly = fractional_kelly(1 - pred_over, decimal_odds, config.KELLY_FRACTION)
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

        row_data = [
            str(bet_num),
            bet_text,
            pred["fight"],
            odds_text,
            edge_text,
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
    """Get the best edge (over or under) for a prediction."""
    pred_over = pred.get("pred_over_prob", 0.5)
    book_over_odds = pred.get("book_over_odds", -110)
    book_over_impl = implied_probability(book_over_odds)
    over_edge = compute_edge(pred_over, book_over_impl)
    under_edge = compute_edge(1 - pred_over, 1 - book_over_impl)
    return max(over_edge, under_edge)
