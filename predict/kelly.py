"""Kelly criterion bet sizing and odds utilities."""


def american_to_decimal(american_odds: int) -> float:
    """Convert American odds to decimal odds.

    Examples:
        +150 -> 2.50  (risk 100 to win 150, total return 250)
        -150 -> 1.667 (risk 150 to win 100, total return 266.67)
    """
    if american_odds > 0:
        return 1.0 + american_odds / 100.0
    elif american_odds < 0:
        return 1.0 + 100.0 / abs(american_odds)
    return 2.0  # Even money


def decimal_to_american(decimal_odds: float) -> int:
    """Convert decimal odds to American odds."""
    if decimal_odds >= 2.0:
        return round((decimal_odds - 1) * 100)
    elif decimal_odds > 1.0:
        return round(-100 / (decimal_odds - 1))
    return 100


def implied_probability(american_odds: int) -> float:
    """Convert American odds to implied probability (no-vig)."""
    decimal = american_to_decimal(american_odds)
    return 1.0 / decimal


def kelly_fraction(model_prob: float, decimal_odds: float) -> float:
    """Compute full Kelly criterion fraction.

    Args:
        model_prob: Model's estimated probability of the outcome.
        decimal_odds: Decimal odds offered by the sportsbook.

    Returns:
        Fraction of bankroll to wager (0 if no edge).
    """
    if decimal_odds <= 1.0 or model_prob <= 0 or model_prob >= 1:
        return 0.0

    b = decimal_odds - 1  # Net odds (profit per unit wagered)
    q = 1.0 - model_prob

    kelly = (model_prob * b - q) / b
    return max(0.0, kelly)


def fractional_kelly(
    model_prob: float,
    decimal_odds: float,
    fraction: float = 0.25,
) -> float:
    """Compute fractional Kelly sizing (more conservative).

    Quarter-Kelly (0.25) is the default — a good balance between
    growth rate and drawdown protection.
    """
    return fraction * kelly_fraction(model_prob, decimal_odds)


def compute_edge(model_prob: float, implied_prob: float) -> float:
    """Compute the model's edge over the sportsbook line.

    Positive edge = model thinks event is more likely than the line implies.
    """
    return model_prob - implied_prob
