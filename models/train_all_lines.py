"""Train over/under models for all round lines (1.5, 2.5, 3.5, 4.5).

Builds the feature matrix once and trains each target separately.
Each line gets its own calibrated model and evaluation.

Usage:
    python -m models.train_all_lines
    python -m models.train_all_lines --lines 1.5 2.5
    python -m models.train_all_lines --model-type lightgbm
    python -m models.train_all_lines --tune  # Optuna tuning per line
"""

import argparse
from typing import Optional

from rich.console import Console
from rich.table import Table

import config
from models.train_over_under import train_over_under_model, walk_forward_cv

console = Console()

ALL_TARGETS = [
    "over_1_5_rounds",
    "over_2_5_rounds",
    "over_3_5_rounds",
    "over_4_5_rounds",
]


def train_all_lines(
    targets: Optional[list[str]] = None,
    model_type: str = "xgboost",
    tune: bool = False,
) -> dict[str, dict]:
    """Train models for multiple over/under lines.

    Args:
        targets: List of target columns. If None, trains all 4 lines.
        model_type: "xgboost", "lightgbm", or "logistic".
        tune: If True, run Optuna hyperparameter tuning per line first.

    Returns:
        Dict mapping target -> training result dict.
    """
    if targets is None:
        targets = ALL_TARGETS

    results = {}
    for target in targets:
        console.print(f"\n{'='*60}")
        console.print(f"[bold blue]Training: {target}[/]")
        console.print(f"{'='*60}")

        params = None
        if tune:
            from models.hyperopt import tune_over_under
            console.print(f"Running Optuna tuning for {target}...")
            tune_result = tune_over_under(
                target=target, model_type=model_type
            )
            params = tune_result["best_params"]
            console.print(f"Best log-loss: {tune_result['best_score']:.4f}")

        result = train_over_under_model(
            target=target,
            model_type=model_type,
            calibrate=True,
            params=params,
        )
        results[target] = result

        # Run walk-forward CV for this line
        walk_forward_cv(target=target, model_type=model_type, params=params)

    # Summary comparison table
    _print_summary(results)
    return results


def _print_summary(results: dict[str, dict]) -> None:
    """Print comparative metrics across all lines."""
    console.print(f"\n{'='*60}")
    console.print("[bold green]Multi-Line Training Summary[/]")

    table = Table(title="Line Comparison (Test Set)")
    table.add_column("Line", style="bold")
    table.add_column("N", justify="right")
    table.add_column("Base Rate", justify="right")
    table.add_column("AUC", justify="right")
    table.add_column("Brier", justify="right")
    table.add_column("Log Loss", justify="right")
    table.add_column("Accuracy", justify="right")

    for target, result in results.items():
        m = result["metrics"]["test"]
        line = target.replace("over_", "O/U ").replace("_rounds", "").replace("_", ".")
        auc = f"{m['roc_auc']:.3f}" if m["roc_auc"] else "N/A"
        table.add_row(
            line,
            str(m["n_samples"]),
            f"{m['positive_rate']:.2f}",
            auc,
            f"{m['brier_score']:.4f}",
            f"{m['log_loss']:.4f}",
            f"{m['accuracy']:.3f}",
        )

    console.print(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train over/under models for all lines")
    parser.add_argument(
        "--lines", nargs="+", type=str, default=None,
        help="Lines to train (e.g., 1.5 2.5). Default: all.",
    )
    parser.add_argument(
        "--model-type", type=str, default="xgboost",
        choices=["xgboost", "lightgbm", "logistic"],
    )
    parser.add_argument(
        "--tune", action="store_true",
        help="Run Optuna hyperparameter tuning per line.",
    )
    args = parser.parse_args()

    targets = None
    if args.lines:
        targets = [f"over_{l.replace('.', '_')}_rounds" for l in args.lines]

    train_all_lines(targets=targets, model_type=args.model_type, tune=args.tune)
