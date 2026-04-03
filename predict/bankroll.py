"""Bankroll tracking, statistical significance, and Monte Carlo simulation."""

from typing import Optional

import numpy as np
from scipy import stats as scipy_stats

import config


class BankrollTracker:
    """Track betting performance with cumulative stats and risk metrics."""

    def __init__(self, initial_bankroll: float = 10000.0):
        self.initial_bankroll = initial_bankroll
        self.bankroll = initial_bankroll
        self.bets: list[dict] = []
        self.equity_curve: list[float] = [initial_bankroll]

    def record_bet(
        self,
        fight_id: str,
        line_type: str,
        side: str,
        wager: float,
        decimal_odds: float,
        won: bool,
    ) -> None:
        """Record a single bet result."""
        pnl = wager * (decimal_odds - 1) if won else -wager
        self.bankroll += pnl

        self.bets.append({
            "fight_id": fight_id,
            "line_type": line_type,
            "side": side,
            "wager": wager,
            "decimal_odds": decimal_odds,
            "won": won,
            "pnl": pnl,
            "bankroll_after": self.bankroll,
        })
        self.equity_curve.append(self.bankroll)

    def cumulative_stats(self) -> dict:
        """Compute cumulative performance statistics."""
        if not self.bets:
            return {"total_bets": 0}

        wins = sum(1 for b in self.bets if b["won"])
        total_wagered = sum(b["wager"] for b in self.bets)
        total_pnl = self.bankroll - self.initial_bankroll
        returns = [b["pnl"] / b["wager"] if b["wager"] > 0 else 0 for b in self.bets]

        return {
            "total_bets": len(self.bets),
            "wins": wins,
            "win_rate": wins / len(self.bets),
            "total_wagered": total_wagered,
            "total_pnl": total_pnl,
            "roi": total_pnl / total_wagered if total_wagered > 0 else 0,
            "final_bankroll": self.bankroll,
            "sharpe_ratio": self._sharpe_ratio(returns),
            "max_drawdown": self._max_drawdown(),
            "longest_losing_streak": self._longest_losing_streak(),
        }

    def _sharpe_ratio(self, returns: list[float]) -> float:
        """Annualized Sharpe ratio from per-bet returns."""
        if len(returns) < 2:
            return 0.0
        mean_r = np.mean(returns)
        std_r = np.std(returns, ddof=1)
        if std_r == 0:
            return 0.0
        # Assume ~200 bets per year for UFC
        bets_per_year = 200
        return (mean_r / std_r) * np.sqrt(bets_per_year)

    def _max_drawdown(self) -> float:
        """Maximum peak-to-trough drawdown as a fraction."""
        peak = self.equity_curve[0]
        max_dd = 0.0
        for val in self.equity_curve:
            peak = max(peak, val)
            dd = (peak - val) / peak if peak > 0 else 0
            max_dd = max(max_dd, dd)
        return max_dd

    def _longest_losing_streak(self) -> int:
        """Longest consecutive losing streak."""
        max_streak = 0
        current = 0
        for b in self.bets:
            if not b["won"]:
                current += 1
                max_streak = max(max_streak, current)
            else:
                current = 0
        return max_streak

    def confidence_interval(
        self, metric: str = "roi", alpha: float = 0.05, n_bootstrap: int = 5000
    ) -> tuple[float, float]:
        """Bootstrap confidence interval on a metric.

        Args:
            metric: "roi" or "win_rate".
            alpha: Significance level (0.05 = 95% CI).
            n_bootstrap: Number of bootstrap samples.

        Returns:
            (lower, upper) confidence interval bounds.
        """
        if not self.bets:
            return (0.0, 0.0)

        rng = np.random.RandomState(42)
        n = len(self.bets)
        boot_stats = []

        for _ in range(n_bootstrap):
            idx = rng.choice(n, size=n, replace=True)
            sample = [self.bets[i] for i in idx]

            if metric == "roi":
                wagered = sum(b["wager"] for b in sample)
                pnl = sum(b["pnl"] for b in sample)
                boot_stats.append(pnl / wagered if wagered > 0 else 0)
            elif metric == "win_rate":
                boot_stats.append(sum(b["won"] for b in sample) / n)

        lower = np.percentile(boot_stats, 100 * alpha / 2)
        upper = np.percentile(boot_stats, 100 * (1 - alpha / 2))
        return (lower, upper)

    def monte_carlo_simulation(
        self,
        n_sims: int = 10000,
        n_bets: int = 200,
    ) -> dict[str, np.ndarray]:
        """Simulate future bankroll paths using historical bet distribution.

        Args:
            n_sims: Number of simulation paths.
            n_bets: Number of future bets to simulate.

        Returns:
            Dict with keys: percentiles (5, 25, 50, 75, 95) and paths.
        """
        if not self.bets:
            return {"percentiles": {}, "ruin_probability": 0.0}

        # Extract historical return distribution
        returns = np.array([
            b["pnl"] / b["wager"] if b["wager"] > 0 else 0
            for b in self.bets
        ])
        avg_kelly = np.mean([
            b["wager"] / b["bankroll_after"] if b["bankroll_after"] > 0 else 0
            for b in self.bets
        ])

        rng = np.random.RandomState(42)
        final_bankrolls = np.zeros(n_sims)

        for sim in range(n_sims):
            bankroll = self.bankroll
            for _ in range(n_bets):
                ret = rng.choice(returns)
                wager = bankroll * min(avg_kelly, 0.10)
                if wager < 1.0:
                    break
                bankroll += wager * ret
                if bankroll <= 0:
                    bankroll = 0
                    break
            final_bankrolls[sim] = bankroll

        percentiles = {
            5: np.percentile(final_bankrolls, 5),
            25: np.percentile(final_bankrolls, 25),
            50: np.percentile(final_bankrolls, 50),
            75: np.percentile(final_bankrolls, 75),
            95: np.percentile(final_bankrolls, 95),
        }

        ruin_prob = np.mean(final_bankrolls <= 0)

        return {
            "percentiles": percentiles,
            "ruin_probability": ruin_prob,
            "final_bankrolls": final_bankrolls,
        }


def minimum_bets_for_significance(
    win_rate: float, confidence: float = 0.95
) -> int:
    """Compute minimum bets needed to distinguish win_rate from 50%.

    Uses a two-sided binomial test approximation.
    """
    if win_rate <= 0.5:
        return float("inf")

    z = scipy_stats.norm.ppf(1 - (1 - confidence) / 2)
    p0 = 0.5  # null hypothesis: break-even
    effect = win_rate - p0

    # n = (z * sqrt(p0*(1-p0)) / effect)^2
    n = (z * np.sqrt(p0 * (1 - p0)) / effect) ** 2
    return int(np.ceil(n))
