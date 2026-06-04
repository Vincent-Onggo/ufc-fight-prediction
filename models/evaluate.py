"""Evaluation suite: calibration, SHAP analysis, and betting backtest."""

import os
from typing import Any, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from rich.console import Console
from rich.table import Table

import config

console = Console()


# ---------------------------------------------------------------------------
# Calibration Analysis
# ---------------------------------------------------------------------------

def calibration_report(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 10,
    title: str = "Calibration",
    save_path: Optional[str] = None,
    strategy: str = "both",
) -> dict[str, float]:
    """Generate calibration metrics and reliability diagram.

    Args:
        strategy: "uniform" (equal-width bins), "quantile" (equal-count bins),
                  or "both" (compute both, use quantile as official).

    Returns dict with brier_score, log_loss, ece, ece_uniform, ece_quantile.
    """
    from models.calibration import compute_ece

    brier = brier_score_loss(y_true, y_proba)
    ll = log_loss(y_true, y_proba)

    # Compute ECE with both strategies
    ece_uniform = compute_ece(y_true, y_proba, n_bins, "uniform")
    ece_quantile = compute_ece(y_true, y_proba, n_bins, "quantile")

    # Official ECE uses quantile (more conservative for betting)
    if strategy == "quantile":
        ece = ece_quantile
    elif strategy == "uniform":
        ece = ece_uniform
    else:
        ece = ece_quantile  # "both" defaults to quantile as official

    metrics = {
        "brier_score": brier,
        "log_loss": ll,
        "ece": ece,
        "ece_uniform": ece_uniform,
        "ece_quantile": ece_quantile,
    }

    # Calibration curve (uniform for the plot)
    prob_true, prob_pred = calibration_curve(y_true, y_proba, n_bins=n_bins, strategy="uniform")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Reliability diagram
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax.plot(prob_pred, prob_true, "o-", label=f"Model (Brier={brier:.4f})")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Actual frequency")
    ax.set_title(f"{title} — Reliability Diagram")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Prediction distribution
    ax = axes[1]
    ax.hist(y_proba[y_true == 0], bins=30, alpha=0.5, label="Actual Under", density=True)
    ax.hist(y_proba[y_true == 1], bins=30, alpha=0.5, label="Actual Over", density=True)
    ax.set_xlabel("Predicted probability of Over")
    ax.set_ylabel("Density")
    ax.set_title(f"{title} — Prediction Distribution")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        console.print(f"Calibration plot saved to {save_path}")
    plt.close()

    console.print(f"\n[bold]{title} Calibration:[/]")
    console.print(f"  Brier Score:    {brier:.4f}")
    console.print(f"  Log Loss:       {ll:.4f}")
    console.print(f"  ECE (uniform):  {ece_uniform:.4f}")
    console.print(f"  ECE (quantile): {ece_quantile:.4f}")

    # Warn if ECE exceeds betting threshold
    ece_threshold = getattr(config, "ECE_THRESHOLD", 0.05)
    if ece_quantile > ece_threshold:
        console.print(
            f"  [bold yellow]WARNING: ECE ({ece_quantile:.4f}) exceeds betting "
            f"threshold ({ece_threshold}). Calibration may be too loose for profitable betting.[/]"
        )

    return metrics


# ---------------------------------------------------------------------------
# SHAP Analysis
# ---------------------------------------------------------------------------

def shap_analysis(
    model: Any,
    X: np.ndarray,
    feature_cols: list[str],
    top_n: int = 20,
    save_path: Optional[str] = None,
) -> pd.DataFrame:
    """Run SHAP analysis on the model.

    Returns DataFrame of feature importances.
    """
    console.print("\n[bold]Computing SHAP values...[/]")

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    # Summary plot
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(shap_values, X, feature_names=feature_cols, max_display=top_n, show=False)
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        console.print(f"SHAP plot saved to {save_path}")
    plt.close()

    # Feature importance table
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    imp_df = pd.DataFrame({
        "feature": feature_cols,
        "mean_abs_shap": mean_abs_shap,
    }).sort_values("mean_abs_shap", ascending=False)

    console.print(f"\nTop {top_n} SHAP features:")
    table = Table()
    table.add_column("Rank", justify="right")
    table.add_column("Feature")
    table.add_column("Mean |SHAP|", justify="right")
    for i, row in imp_df.head(top_n).iterrows():
        table.add_row(str(imp_df.index.get_loc(i) + 1), row["feature"], f"{row['mean_abs_shap']:.4f}")
    console.print(table)

    return imp_df


# ---------------------------------------------------------------------------
# Betting Backtest
# ---------------------------------------------------------------------------

def betting_backtest(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    implied_probs: Optional[np.ndarray] = None,
    edge_thresholds: list[float] = [0.02, 0.05, 0.08, 0.10],
    kelly_fraction: float = config.KELLY_FRACTION,
    initial_bankroll: float = 10000.0,
) -> pd.DataFrame:
    """Simulate betting on the over/under market.

    If implied_probs is None, uses a baseline of 0.5 (even odds) for simulation.
    In production, implied_probs come from sportsbook lines.

    Args:
        y_true: Actual outcomes (0 or 1).
        y_proba: Model's predicted probability of Over.
        implied_probs: Sportsbook implied probability of Over. If None, uses 0.5.
        edge_thresholds: List of minimum edge thresholds to test.
        kelly_fraction: Fraction of Kelly to use.
        initial_bankroll: Starting bankroll in dollars.

    Returns:
        DataFrame with backtest results per threshold.
    """
    # No odds → no bet. A 0.5/0.5 baseline manufactures edges on any
    # prediction that drifts off 0.5, producing fictitious ROI numbers
    # that have nothing to do with real book lines.
    if implied_probs is None:
        console.print(
            "\n[yellow]betting_backtest: no implied_probs supplied — "
            "skipping simulation (refusing to fabricate a 0.5 baseline).[/]"
        )
        return pd.DataFrame()

    console.print("\n[bold]Betting Backtest:[/]")

    results = []
    for threshold in edge_thresholds:
        bankroll = initial_bankroll
        bets = 0
        wins = 0
        max_bankroll = bankroll
        min_bankroll = bankroll
        total_wagered = 0.0
        pnl_history = [bankroll]

        for i in range(len(y_true)):
            model_p = y_proba[i]
            book_p = implied_probs[i]

            # Check for edge on Over
            over_edge = model_p - book_p
            # Check for edge on Under
            under_edge = (1 - model_p) - (1 - book_p)

            if over_edge > threshold:
                # Bet Over
                decimal_odds = 1.0 / book_p if book_p > 0 else 2.0
                kelly = kelly_fraction * max(0, over_edge / (decimal_odds - 1)) if decimal_odds > 1 else 0
                wager = bankroll * min(kelly, 0.10)  # Cap at 10% per bet
                if wager < 1.0:
                    continue

                bets += 1
                total_wagered += wager
                if y_true[i] == 1:  # Over hit
                    profit = wager * (decimal_odds - 1)
                    bankroll += profit
                    wins += 1
                else:
                    bankroll -= wager

            elif under_edge > threshold:
                # Bet Under
                under_book_p = 1 - book_p
                decimal_odds = 1.0 / under_book_p if under_book_p > 0 else 2.0
                kelly = kelly_fraction * max(0, under_edge / (decimal_odds - 1)) if decimal_odds > 1 else 0
                wager = bankroll * min(kelly, 0.10)
                if wager < 1.0:
                    continue

                bets += 1
                total_wagered += wager
                if y_true[i] == 0:  # Under hit
                    profit = wager * (decimal_odds - 1)
                    bankroll += profit
                    wins += 1
                else:
                    bankroll -= wager

            max_bankroll = max(max_bankroll, bankroll)
            min_bankroll = min(min_bankroll, bankroll)
            pnl_history.append(bankroll)

        roi = ((bankroll - initial_bankroll) / total_wagered * 100) if total_wagered > 0 else 0
        win_rate = (wins / bets * 100) if bets > 0 else 0
        max_drawdown = ((max_bankroll - min_bankroll) / max_bankroll * 100) if max_bankroll > 0 else 0

        results.append({
            "edge_threshold": f"{threshold:.0%}",
            "total_bets": bets,
            "wins": wins,
            "win_rate": f"{win_rate:.1f}%",
            "total_wagered": f"${total_wagered:,.0f}",
            "final_bankroll": f"${bankroll:,.0f}",
            "profit": f"${bankroll - initial_bankroll:,.0f}",
            "roi": f"{roi:.1f}%",
            "max_drawdown": f"{max_drawdown:.1f}%",
        })

    results_df = pd.DataFrame(results)

    # Display
    table = Table(title="Backtest Results (Quarter-Kelly)")
    for col in results_df.columns:
        table.add_column(col.replace("_", " ").title(), justify="right")
    for _, row in results_df.iterrows():
        table.add_row(*[str(v) for v in row.values])
    console.print(table)

    # Audit warning
    for r in results:
        roi_val = float(r["roi"].rstrip("%"))
        if roi_val > 15:
            console.print(
                f"  [bold red]WARNING: ROI of {r['roi']} at {r['edge_threshold']} threshold "
                f"exceeds 15%. Audit for data leakage before celebrating![/]"
            )

    # Statistical significance check
    try:
        from predict.bankroll import minimum_bets_for_significance

        for r in results:
            total = r["total_bets"]
            if total == 0:
                continue
            wr = float(r["win_rate"].rstrip("%")) / 100
            min_bets = getattr(config, "MIN_BETS_SIGNIFICANCE", 100)
            if total < min_bets:
                console.print(
                    f"  [yellow]Note: {total} bets at {r['edge_threshold']} threshold "
                    f"is below minimum ({min_bets}) for statistical confidence.[/]"
                )
            elif wr > 0.5:
                needed = minimum_bets_for_significance(wr)
                if total < needed:
                    console.print(
                        f"  [yellow]Note: {r['win_rate']} win rate needs ~{needed} bets "
                        f"for 95% significance (have {total}).[/]"
                    )
    except ImportError:
        pass

    return results_df


def line_efficiency_analysis(
    results: dict[str, dict],
) -> pd.DataFrame:
    """Compare efficiency across multiple over/under lines.

    Args:
        results: Dict of target -> model training result (from train_all_lines).

    Returns:
        DataFrame with per-line metrics.
    """
    rows = []
    for target, result in results.items():
        m = result["metrics"]["test"]
        line = target.replace("over_", "O/U ").replace("_rounds", "").replace("_", ".")
        rows.append({
            "line": line,
            "target": target,
            "n_samples": m["n_samples"],
            "base_rate": m["positive_rate"],
            "roc_auc": m["roc_auc"],
            "brier_score": m["brier_score"],
            "log_loss": m["log_loss"],
            "accuracy": m["accuracy"],
        })

    df = pd.DataFrame(rows)

    # Print analysis
    table = Table(title="Line Efficiency Analysis")
    table.add_column("Line")
    table.add_column("Samples", justify="right")
    table.add_column("Base Rate", justify="right")
    table.add_column("AUC", justify="right")
    table.add_column("Brier", justify="right")
    table.add_column("Signal", justify="right")
    for _, row in df.iterrows():
        auc = row["roc_auc"]
        signal = "STRONG" if auc and auc > 0.65 else "MODERATE" if auc and auc > 0.60 else "WEAK"
        auc_str = f"{auc:.3f}" if auc else "N/A"
        table.add_row(
            row["line"], str(row["n_samples"]), f"{row['base_rate']:.2f}",
            auc_str, f"{row['brier_score']:.4f}", signal,
        )
    console.print(table)

    return df


def full_evaluation(
    model_result: dict[str, Any],
    save_dir: str = "data/evaluation",
) -> None:
    """Run the full evaluation suite on a trained model.

    Args:
        model_result: Output from train_over_under_model().
        save_dir: Directory to save plots and reports.
    """
    os.makedirs(save_dir, exist_ok=True)

    # Calibration on each split
    for split in ["val", "test"]:
        preds = model_result["predictions"][split]
        calibration_report(
            preds["y_true"].values,
            preds["y_proba"].values,
            title=f"Over/Under — {split.capitalize()}",
            save_path=os.path.join(save_dir, f"calibration_{split}.png"),
        )

    # SHAP analysis (on test set)
    from features.engineer import build_feature_matrix, get_feature_columns, impute_with_weight_class_averages, split_by_date
    df = build_feature_matrix()
    df = impute_with_weight_class_averages(df)
    _, _, test_df = split_by_date(df)
    feature_cols = model_result["feature_cols"]

    base_model = model_result.get("base_model")
    if base_model is not None and hasattr(base_model, "feature_importances_"):
        X_test = test_df[feature_cols].values
        shap_analysis(
            base_model, X_test, feature_cols,
            save_path=os.path.join(save_dir, "shap_summary.png"),
        )

    # Betting backtest on test set — use real sportsbook odds if available
    test_preds = model_result["predictions"]["test"]
    implied_probs = None

    target = model_result.get("target", "over_2_5_rounds")
    try:
        from database.db import get_connection, get_odds_map
        import re

        # Convert target name to line_type (e.g. over_2_5_rounds -> over_under_2.5)
        m = re.search(r"over_(\d+)_(\d+)_rounds", target)
        if m:
            line_type = f"over_under_{m.group(1)}.{m.group(2)}"
        else:
            line_type = target

        conn = get_connection()
        odds_map = get_odds_map(conn, line_type)
        conn.close()

        if odds_map and "fight_id" in test_preds.columns:
            # Build implied prob array aligned with test predictions
            ip_list = []
            for fid in test_preds["fight_id"].values:
                odds = odds_map.get(fid)
                ip_list.append(odds["over_implied"] if odds else None)

            has_odds = [p is not None for p in ip_list]
            if any(has_odds):
                implied_probs = np.array(
                    [p if p is not None else 0.5 for p in ip_list]
                )
                n_with = sum(has_odds)
                console.print(
                    f"\n[bold]Using real sportsbook odds for {n_with}/{len(ip_list)} "
                    f"test fights ({n_with/len(ip_list)*100:.0f}% coverage).[/]"
                )
    except Exception:
        pass  # Fall back to even money baseline

    betting_backtest(
        test_preds["y_true"].values,
        test_preds["y_proba"].values,
        implied_probs=implied_probs,
    )

    console.print(f"\n[bold green]Full evaluation complete. Results in {save_dir}/[/]")


def validate_against_odds(
    targets: Optional[list[str]] = None,
    model_type: str = "xgboost",
    save_dir: str = "data/evaluation",
) -> dict:
    """Run the full validation pipeline with real sportsbook odds.

    For each O/U line:
    1. Load the trained model
    2. Generate test-set predictions
    3. Load real odds from the DB
    4. Run the backtest with real implied probabilities
    5. Report ROI, significance, and coverage

    Returns summary dict.
    """
    import pickle
    import re
    from pathlib import Path

    from features.engineer import (
        build_feature_matrix,
        get_feature_columns,
        impute_with_weight_class_averages,
        split_by_date,
    )
    from database.db import get_connection, get_odds_map
    from predict.bankroll import BankrollTracker, minimum_bets_for_significance

    os.makedirs(save_dir, exist_ok=True)

    if targets is None:
        targets = [
            "over_1_5_rounds",
            "over_2_5_rounds",
            "over_3_5_rounds",
            "over_4_5_rounds",
        ]

    # Build feature matrix once
    df = build_feature_matrix()
    df = impute_with_weight_class_averages(df)
    _, _, test_df = split_by_date(df)

    conn = get_connection()
    summary = {}

    console.print("\n[bold]═══ Validation Against Real Sportsbook Odds ═══[/]\n")

    for target in targets:
        # Load saved model
        model_path = Path(f"models/saved/over_under_{target}_{model_type}.pkl")
        if not model_path.exists():
            console.print(f"[yellow]No model found for {target}, skipping.[/]")
            continue

        with open(model_path, "rb") as f:
            saved = pickle.load(f)

        # Handle dict wrapper from train_over_under
        if isinstance(saved, dict):
            model = saved["model"]
            feature_cols = saved.get("feature_cols", get_feature_columns(df))
        else:
            model = saved
            feature_cols = get_feature_columns(df)

        # Convert target to line_type
        m = re.search(r"over_(\d+)_(\d+)_rounds", target)
        if m:
            line_type = f"over_under_{m.group(1)}.{m.group(2)}"
        else:
            continue

        line_label = line_type.replace("over_under_", "O/U ")

        # Load odds
        odds_map = get_odds_map(conn, line_type)

        # Predictions
        X_test = test_df[feature_cols].values
        y_test = test_df[target].values

        if hasattr(model, "predict_calibrated"):
            y_proba = model.predict_calibrated(X_test)
        else:
            y_proba = model.predict_proba(X_test)[:, 1]

        # Match odds to test fights
        fight_ids = test_df["fight_id"].values
        has_odds_mask = np.array([fid in odds_map for fid in fight_ids])
        valid_mask = ~np.isnan(y_test)
        mask = has_odds_mask & valid_mask

        n_total = int(valid_mask.sum())
        n_with_odds = int(mask.sum())
        coverage = n_with_odds / n_total * 100 if n_total > 0 else 0

        console.print(f"\n[bold]{line_label}[/]: {n_with_odds}/{n_total} test fights have odds ({coverage:.0f}% coverage)")

        if n_with_odds < 20:
            console.print(f"  [yellow]Insufficient odds data for meaningful backtest.[/]")
            summary[target] = {"coverage": coverage, "n_with_odds": n_with_odds, "status": "insufficient"}
            continue

        # Build arrays for fights with odds
        y_true_odds = y_test[mask]
        y_proba_odds = y_proba[mask]
        implied_over = np.array([odds_map[fid]["over_implied"] for fid in fight_ids[mask]])
        implied_under = np.array([odds_map[fid]["under_implied"] for fid in fight_ids[mask]])
        over_odds = np.array([odds_map[fid]["over_odds"] for fid in fight_ids[mask]])
        under_odds = np.array([odds_map[fid]["under_odds"] for fid in fight_ids[mask]])

        # Drop fights where the implied prob is missing rather than
        # substituting 0.5 (which would manufacture phantom edges).
        valid_implied = np.array([v is not None for v in implied_over])
        if valid_implied.sum() < 20:
            console.print(f"  [yellow]Too few valid implied probabilities.[/]")
            summary[target] = {"coverage": coverage, "n_with_odds": n_with_odds, "status": "insufficient"}
            continue

        y_true_odds = y_true_odds[valid_implied]
        y_proba_odds = y_proba_odds[valid_implied]
        implied_over_clean = np.array([v for v in implied_over if v is not None])
        over_odds = over_odds[valid_implied]
        under_odds = under_odds[valid_implied]

        # Run backtest with real odds
        console.print(f"  Running backtest with real sportsbook odds...")
        backtest_df = betting_backtest(
            y_true_odds,
            y_proba_odds,
            implied_probs=implied_over_clean,
        )

        # Also run BankrollTracker for deeper analytics
        from predict.kelly import american_to_decimal
        tracker = BankrollTracker()
        edge_threshold = config.EDGE_THRESHOLD

        for i in range(len(y_true_odds)):
            model_p = y_proba_odds[i]
            book_p = implied_over_clean[i]
            over_edge = model_p - book_p
            under_edge = (1 - model_p) - (1 - book_p)

            if over_edge > edge_threshold:
                dec_odds = 1.0 / book_p if book_p > 0 else 2.0
                kelly = config.KELLY_FRACTION * max(0, over_edge / (dec_odds - 1)) if dec_odds > 1 else 0
                wager = tracker.bankroll * min(kelly, 0.10)
                if wager >= 1.0:
                    tracker.record_bet(
                        fight_id=str(fight_ids[mask][i]),
                        line_type=line_type,
                        side="over",
                        wager=wager,
                        decimal_odds=dec_odds,
                        won=bool(y_true_odds[i] == 1),
                    )
            elif under_edge > edge_threshold:
                under_book_p = 1 - book_p
                dec_odds = 1.0 / under_book_p if under_book_p > 0 else 2.0
                kelly = config.KELLY_FRACTION * max(0, under_edge / (dec_odds - 1)) if dec_odds > 1 else 0
                wager = tracker.bankroll * min(kelly, 0.10)
                if wager >= 1.0:
                    tracker.record_bet(
                        fight_id=str(fight_ids[mask][i]),
                        line_type=line_type,
                        side="under",
                        wager=wager,
                        decimal_odds=dec_odds,
                        won=bool(y_true_odds[i] == 0),
                    )

        stats = tracker.cumulative_stats()
        if stats["total_bets"] > 0:
            roi_ci = tracker.confidence_interval("roi")
            console.print(f"\n  [bold]{line_label} Bankroll Analytics:[/]")
            console.print(f"    Total bets:      {stats['total_bets']}")
            console.print(f"    Win rate:        {stats['win_rate']:.1%}")
            console.print(f"    ROI:             {stats['roi']:.1%}")
            console.print(f"    95% CI on ROI:   [{roi_ci[0]:.1%}, {roi_ci[1]:.1%}]")
            console.print(f"    Sharpe ratio:    {stats['sharpe_ratio']:.2f}")
            console.print(f"    Max drawdown:    {stats['max_drawdown']:.1%}")
            console.print(f"    Final bankroll:  ${stats['final_bankroll']:,.0f}")

            # Significance check
            if stats["win_rate"] > 0.5:
                needed = minimum_bets_for_significance(stats["win_rate"])
                if stats["total_bets"] < needed:
                    console.print(
                        f"    [yellow]Need ~{needed} bets for 95% significance "
                        f"(have {stats['total_bets']})[/]"
                    )
                else:
                    console.print(f"    [green]Statistically significant at 95% confidence[/]")

            summary[target] = {
                "coverage": coverage,
                "n_with_odds": n_with_odds,
                "total_bets": stats["total_bets"],
                "win_rate": stats["win_rate"],
                "roi": stats["roi"],
                "roi_ci": roi_ci,
                "sharpe": stats["sharpe_ratio"],
                "max_drawdown": stats["max_drawdown"],
                "final_bankroll": stats["final_bankroll"],
            }
        else:
            console.print(f"  [yellow]No bets placed (no edges above {config.EDGE_THRESHOLD:.0%} threshold)[/]")
            summary[target] = {"coverage": coverage, "n_with_odds": n_with_odds, "total_bets": 0}

    conn.close()

    # Print summary table
    console.print("\n[bold]═══ Validation Summary ═══[/]")
    table = Table(title="Real Odds Backtest — All Lines")
    table.add_column("Line")
    table.add_column("Coverage", justify="right")
    table.add_column("Bets", justify="right")
    table.add_column("Win Rate", justify="right")
    table.add_column("ROI", justify="right")
    table.add_column("ROI 95% CI", justify="right")
    table.add_column("Sharpe", justify="right")

    for target, s in summary.items():
        line = target.replace("over_", "O/U ").replace("_rounds", "").replace("_", ".")
        coverage = f"{s.get('coverage', 0):.0f}%"
        bets = str(s.get("total_bets", 0))
        wr = f"{s['win_rate']:.1%}" if "win_rate" in s else "-"
        roi = f"{s['roi']:.1%}" if "roi" in s else "-"
        ci = f"[{s['roi_ci'][0]:.1%}, {s['roi_ci'][1]:.1%}]" if "roi_ci" in s else "-"
        sharpe = f"{s['sharpe']:.2f}" if "sharpe" in s else "-"
        table.add_row(line, coverage, bets, wr, roi, ci, sharpe)

    console.print(table)
    return summary


if __name__ == "__main__":
    import sys

    if "--validate" in sys.argv:
        validate_against_odds()
    else:
        from models.train_over_under import train_over_under_model

        result = train_over_under_model(target="over_2_5_rounds", model_type="xgboost")
        full_evaluation(result)
