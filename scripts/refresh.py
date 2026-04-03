"""Full pipeline refresh: scrape, build features, retrain, validate.

Usage:
    python -m scripts.refresh                    # Full refresh
    python -m scripts.refresh --retrain          # Skip scraping, just retrain
    python -m scripts.refresh --odds             # Only scrape new odds
    python -m scripts.refresh --validate         # Only run validation
    python -m scripts.refresh --skip-scrape      # Skip fight scraping
"""

import argparse
import time

from rich.console import Console

console = Console()


def refresh(
    scrape_fights: bool = True,
    scrape_odds: bool = True,
    retrain: bool = True,
    validate: bool = True,
    odds_max_fighters: int = 30,
    odds_start_date: str = "2023-01-01",
) -> None:
    """Run the full data refresh pipeline.

    Steps:
    1. Scrape new fights (incremental)
    2. Scrape new odds from BFO
    3. Rebuild feature matrix & retrain models
    4. Validate against real odds
    """
    t0 = time.time()
    console.print("[bold]═══ UFC Prediction Pipeline Refresh ═══[/]\n")

    # Step 1: Scrape new fights
    if scrape_fights:
        console.print("[bold]Step 1: Scraping new fights...[/]")
        try:
            from database.seed import seed_database
            seed_database(incremental=True)
            console.print("[green]Fight data updated.[/]\n")
        except Exception as e:
            console.print(f"[red]Fight scraping failed: {e}[/]\n")
    else:
        console.print("[dim]Step 1: Skipped fight scraping.[/]\n")

    # Step 2: Scrape odds
    if scrape_odds:
        console.print("[bold]Step 2: Scraping odds from BestFightOdds...[/]")
        try:
            from scraper.scrape_bfo_odds import scrape_historical_odds
            stats = scrape_historical_odds(
                start_date=odds_start_date,
                max_fighters=odds_max_fighters,
            )
            console.print(f"[green]Odds updated: {stats.get('odds_imported', 0)} new records.[/]\n")
        except Exception as e:
            console.print(f"[red]Odds scraping failed: {e}[/]\n")
    else:
        console.print("[dim]Step 2: Skipped odds scraping.[/]\n")

    # Step 3: Rebuild features & retrain
    if retrain:
        console.print("[bold]Step 3: Rebuilding features and retraining models...[/]")
        try:
            # Force rebuild feature matrix (invalidate cache)
            from features.engineer import build_feature_matrix
            build_feature_matrix(rebuild=True)

            # Retrain all lines
            from models.train_all_lines import train_all_lines
            train_all_lines()
            console.print("[green]Models retrained.[/]\n")
        except Exception as e:
            console.print(f"[red]Retraining failed: {e}[/]\n")
    else:
        console.print("[dim]Step 3: Skipped retraining.[/]\n")

    # Step 4: Validate
    if validate:
        console.print("[bold]Step 4: Validating against real odds...[/]")
        try:
            from models.evaluate import validate_against_odds
            validate_against_odds()
        except Exception as e:
            console.print(f"[red]Validation failed: {e}[/]\n")
    else:
        console.print("[dim]Step 4: Skipped validation.[/]\n")

    elapsed = time.time() - t0
    console.print(f"\n[bold green]Pipeline refresh complete in {elapsed:.0f}s.[/]")


def main():
    parser = argparse.ArgumentParser(description="Refresh UFC prediction pipeline")
    parser.add_argument("--retrain", action="store_true", help="Only retrain models (skip scraping)")
    parser.add_argument("--odds", action="store_true", help="Only scrape odds")
    parser.add_argument("--validate", action="store_true", help="Only run validation")
    parser.add_argument("--skip-scrape", action="store_true", help="Skip fight scraping")
    parser.add_argument("--odds-start-date", default="2023-01-01", help="Odds scrape start date")
    parser.add_argument("--odds-max-fighters", type=int, default=30, help="Max fighters for BFO discovery")
    args = parser.parse_args()

    # If a specific step is requested, only run that step
    if args.retrain:
        refresh(scrape_fights=False, scrape_odds=False, retrain=True, validate=True)
    elif args.odds:
        refresh(
            scrape_fights=False, scrape_odds=True, retrain=False, validate=False,
            odds_start_date=args.odds_start_date, odds_max_fighters=args.odds_max_fighters,
        )
    elif args.validate:
        refresh(scrape_fights=False, scrape_odds=False, retrain=False, validate=True)
    else:
        refresh(
            scrape_fights=not args.skip_scrape,
            odds_start_date=args.odds_start_date,
            odds_max_fighters=args.odds_max_fighters,
        )


if __name__ == "__main__":
    main()
