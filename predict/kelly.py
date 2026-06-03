"""Kelly criterion bet sizing and odds utilities."""

from itertools import product

import numpy as np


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
    """Raw (with-vig) implied probability from American odds.

    This is the book's posted probability and INCLUDES the vig/overround.
    For edge computation against a two-way market, use
    ``no_vig_probabilities`` instead — comparing model probs to with-vig
    book probs systematically overstates edge by ~2-3 pp per side.
    """
    decimal = american_to_decimal(american_odds)
    return 1.0 / decimal


def no_vig_probabilities(over_odds: int, under_odds: int) -> tuple[float, float]:
    """Remove the book's overround from a two-way (over/under) market.

    Normalizes raw implied probabilities so the two sides sum to 1.0.
    Returns ``(p_over_no_vig, p_under_no_vig)``.
    """
    p_over_raw = implied_probability(over_odds)
    p_under_raw = implied_probability(under_odds)
    total = p_over_raw + p_under_raw
    if total <= 0:
        return 0.5, 0.5
    return p_over_raw / total, p_under_raw / total


def no_vig_probability(my_odds: int, other_side_odds: int) -> float:
    """Return the no-vig probability for one side of a two-way market."""
    p, _ = no_vig_probabilities(my_odds, other_side_odds)
    return p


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


def simultaneous_kelly_fractions(
    probs: list[float],
    decimal_odds: list[float],
    *,
    fraction: float = 1.0,
    max_per_bet: float = 0.05,
    max_total: float | None = None,
) -> list[float]:
    """Joint growth-optimal stake fractions for *simultaneous* bets.

    Standard (single-bet) Kelly assumes bets settle one at a time, so you
    can re-bet the updated bankroll between them. On a single fight card
    every bet is live at once, so N independent single-bet Kelly stakes
    put more of the bankroll at risk than the growth-optimum and drag down
    the long-run geometric growth rate. This solves the *joint* problem:

        f* = argmax_f  E[ log( 1 + sum_i f_i * (b_i if win_i else -1) ) ]

    where ``b_i = decimal_odds_i - 1`` and the expectation runs over all
    2**N joint win/loss outcomes. Bets are treated as independent, which is
    a good assumption across *different* fights on a card (correlated lines
    within one fight should be collapsed to a single entry before calling).

    The full-Kelly joint solution is then scaled by ``fraction`` (use the
    same fractional-Kelly multiplier you'd use for a single bet, e.g. 1/6),
    each fraction is clipped to ``max_per_bet``, and — if ``max_total`` is
    set — the vector is rescaled so it sums to at most ``max_total`` (a
    hard cap on total card exposure).

    Args:
        probs: Model win probability for each bet's chosen side.
        decimal_odds: Decimal odds for each bet.
        fraction: Fractional-Kelly multiplier applied to the joint optimum.
        max_per_bet: Per-bet cap on bankroll fraction (applied after scaling).
        max_total: Optional cap on the summed bankroll fraction across bets.

    Returns:
        List of bankroll fractions, one per input bet (same order). Empty
        input returns an empty list.

    Notes:
        With a single bet this reduces exactly to ``fractional_kelly``. The
        objective is concave in ``f`` on the feasible region, so the optimum
        is unique; we solve it with SLSQP and fall back to per-bet
        independent Kelly if the optimizer fails to converge.
    """
    n = len(probs)
    if n == 0:
        return []
    if len(decimal_odds) != n:
        raise ValueError("probs and decimal_odds must have the same length")

    p = np.asarray(probs, dtype=float)
    b = np.asarray(decimal_odds, dtype=float) - 1.0  # net odds per unit

    # Per-bet single Kelly — both the warm start and the fallback.
    with np.errstate(divide="ignore", invalid="ignore"):
        single = np.where(b > 0, (p * b - (1.0 - p)) / b, 0.0)
    single = np.clip(single, 0.0, None)

    # Drop bets with no edge entirely; they never want a stake and only add
    # dimensions to the optimization.
    active = single > 0
    if not active.any():
        return [0.0] * n

    f_full = single.copy()
    if active.sum() >= 2:
        f_full[active] = _solve_joint_kelly(p[active], b[active], single[active])

    # Fractional-Kelly scaling + per-bet cap.
    f = np.clip(f_full * fraction, 0.0, max_per_bet)

    # Total-exposure cap: rescale proportionally if the card's stakes sum
    # past the ceiling (keeps relative sizing, just shrinks the whole book).
    if max_total is not None and f.sum() > max_total > 0:
        f *= max_total / f.sum()

    return f.tolist()


def _solve_joint_kelly(
    p: np.ndarray, b: np.ndarray, warm_start: np.ndarray
) -> np.ndarray:
    """Maximize expected log-growth over 2**n joint outcomes (full Kelly).

    Internal helper for :func:`simultaneous_kelly_fractions`. ``p`` and
    ``b`` cover only the active (positive-edge) bets.
    """
    from scipy.optimize import minimize

    n = len(p)
    # Enumerate all 2**n win/loss outcomes once. For a UFC card the active
    # bet count is small (single digits); 2**n stays tiny.
    outcomes = np.array(list(product([1, 0], repeat=n)), dtype=float)  # (2^n, n)
    # P(outcome) = prod p_i^win * (1-p_i)^loss  (independence across fights).
    out_probs = np.prod(np.where(outcomes == 1, p, 1.0 - p), axis=1)
    # Per-unit return of each bet in each outcome: +b on win, -1 on loss.
    returns = np.where(outcomes == 1, b, -1.0)  # (2^n, n)

    def neg_log_growth(f: np.ndarray) -> float:
        wealth = 1.0 + returns @ f
        # Guard the log: an all-lose outcome with sum(f) -> 1 sends wealth
        # toward 0. The barrier keeps the optimizer inside the simplex.
        if np.any(wealth <= 1e-9):
            return 1e9
        return -float(out_probs @ np.log(wealth))

    # Stay strictly inside the simplex: cap the summed stake at 0.99 so the
    # worst-case (all bets lose) can never wipe the bankroll.
    constraints = ({"type": "ineq", "fun": lambda f: 0.99 - np.sum(f)},)
    bounds = [(0.0, 1.0)] * n

    res = minimize(
        neg_log_growth, warm_start, method="SLSQP",
        bounds=bounds, constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 500},
    )
    if not res.success:
        return warm_start  # graceful fallback to independent single Kelly
    return np.clip(res.x, 0.0, None)
