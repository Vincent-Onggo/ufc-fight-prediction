"""Tests for Kelly sizing — single-bet and simultaneous (joint) sizing."""

import math

import pytest

from predict.kelly import (
    american_to_decimal,
    fractional_kelly,
    kelly_fraction,
    simultaneous_kelly_fractions,
)


def _exp_log_growth(fracs, probs, dec_odds):
    """Brute-force expected log-growth over all 2**n joint outcomes."""
    from itertools import product
    n = len(fracs)
    b = [d - 1.0 for d in dec_odds]
    total = 0.0
    for outcome in product([1, 0], repeat=n):
        prob = 1.0
        wealth = 1.0
        for i, win in enumerate(outcome):
            prob *= probs[i] if win else (1 - probs[i])
            wealth += fracs[i] * (b[i] if win else -1.0)
        total += prob * math.log(wealth)
    return total


def test_single_bet_matches_fractional_kelly():
    """One bet through the joint solver == plain fractional Kelly."""
    p, dec = 0.65, 2.0
    joint = simultaneous_kelly_fractions(
        [p], [dec], fraction=1 / 6, max_per_bet=1.0
    )
    assert joint[0] == pytest.approx(fractional_kelly(p, dec, 1 / 6), rel=1e-6)


def test_empty_and_no_edge():
    assert simultaneous_kelly_fractions([], []) == []
    # Negative-edge bet (true prob below break-even) wants zero stake.
    p, dec = 0.40, 2.0  # break-even is 0.50
    assert kelly_fraction(p, dec) == 0.0
    assert simultaneous_kelly_fractions([p], [dec]) == [0.0]


def test_joint_is_more_conservative_than_independent():
    """Two simultaneous positive-edge bets: the joint full-Kelly stake on
    each is <= the independent single-bet full-Kelly stake. Betting both
    at once means more bankroll at risk per 'round', so each shrinks."""
    probs = [0.60, 0.60]
    dec = [2.0, 2.0]
    joint = simultaneous_kelly_fractions(probs, dec, fraction=1.0, max_per_bet=1.0)
    indep = [kelly_fraction(p, d) for p, d in zip(probs, dec)]
    assert joint[0] < indep[0] + 1e-9
    assert joint[1] < indep[1] + 1e-9
    # Both still want a positive stake.
    assert all(f > 0 for f in joint)


def test_joint_maximizes_expected_log_growth():
    """The returned full-Kelly vector should beat the naive independent
    vector on actual expected log-growth (the objective)."""
    probs = [0.62, 0.58, 0.55]
    dec = [1.91, 2.10, 2.50]
    joint = simultaneous_kelly_fractions(probs, dec, fraction=1.0, max_per_bet=1.0)
    indep = [kelly_fraction(p, d) for p, d in zip(probs, dec)]
    assert _exp_log_growth(joint, probs, dec) >= _exp_log_growth(indep, probs, dec) - 1e-9


def test_per_bet_cap_respected():
    probs = [0.90, 0.90]  # huge edges -> would blow past the cap uncapped
    dec = [2.0, 2.0]
    fracs = simultaneous_kelly_fractions(probs, dec, fraction=1.0, max_per_bet=0.05)
    assert all(f <= 0.05 + 1e-9 for f in fracs)


def test_total_exposure_cap_rescales():
    probs = [0.70, 0.70, 0.70, 0.70]
    dec = [2.0, 2.0, 2.0, 2.0]
    fracs = simultaneous_kelly_fractions(
        probs, dec, fraction=1.0, max_per_bet=0.05, max_total=0.10
    )
    assert sum(fracs) <= 0.10 + 1e-9
    # Rescaling preserves equal sizing across identical bets.
    assert fracs[0] == pytest.approx(fracs[1], rel=1e-6)


def test_fractional_scaling_is_linear_below_caps():
    """Below the per-bet/total caps, halving `fraction` halves each stake."""
    probs = [0.58, 0.56]
    dec = [2.2, 2.4]
    full = simultaneous_kelly_fractions(probs, dec, fraction=1.0, max_per_bet=1.0)
    half = simultaneous_kelly_fractions(probs, dec, fraction=0.5, max_per_bet=1.0)
    for f, h in zip(full, half):
        assert h == pytest.approx(f * 0.5, rel=1e-6)


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        simultaneous_kelly_fractions([0.6, 0.6], [2.0])
