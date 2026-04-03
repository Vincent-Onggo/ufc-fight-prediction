"""CLI for importing historical sportsbook odds into the database.

Usage:
    python -m database.import_odds --csv data/odds_history.csv
    python -m database.import_odds --csv data/odds_history.csv --dry-run
"""

import argparse
import sys

from rich.console import Console

console = Console()


def main():
    parser = argparse.ArgumentParser(
        description="Import historical sportsbook odds from CSV."
    )
    parser.add_argument(
        "--csv", required=True, help="Path to CSV file with odds data."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report match rates without inserting into database.",
    )
    args = parser.parse_args()

    from scraper.odds_scraper import import_odds_csv

    stats = import_odds_csv(args.csv, dry_run=args.dry_run)

    if stats["matched"] == 0:
        console.print(
            "\n[bold red]No rows matched. Check that your CSV has columns: "
            "fighter1, fighter2, event_date, line_type, over_odds, under_odds[/]"
        )
        sys.exit(1)

    coverage = stats["matched"] / max(stats["total"], 1) * 100
    if coverage < 50:
        console.print(
            f"\n[yellow]Warning: Only {coverage:.0f}% match rate. "
            f"Consider checking fighter name formats or date formats.[/]"
        )


if __name__ == "__main__":
    main()
