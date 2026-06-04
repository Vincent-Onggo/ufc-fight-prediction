"""Archetype vs archetype matchup duration matrix."""

from typing import Any

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

console = Console()


def build_matchup_matrix(conn: Any, before_date: str) -> pd.DataFrame:
    """Build a matchup matrix: for each archetype pair, compute average fight duration.

    Returns DataFrame with archetype pairs and their historical stats.
    """
    rows = conn.execute(
        """SELECT
               fs1.cluster_label as style1,
               fs2.cluster_label as style2,
               f.total_time_seconds,
               f.method,
               f.finish_round
           FROM fights f
           JOIN fighter_styles fs1 ON f.fighter1_id = fs1.fighter_id AND fs1.as_of_date = (
               SELECT MAX(as_of_date) FROM fighter_styles WHERE fighter_id = f.fighter1_id AND as_of_date <= f.event_date
           )
           JOIN fighter_styles fs2 ON f.fighter2_id = fs2.fighter_id AND fs2.as_of_date = (
               SELECT MAX(as_of_date) FROM fighter_styles WHERE fighter_id = f.fighter2_id AND as_of_date <= f.event_date
           )
           WHERE f.event_date < ?
             AND f.total_time_seconds IS NOT NULL
             AND COALESCE(f.method,'') NOT IN ('Overturned','CNC','DQ','NC')""",
        (before_date,),
    ).fetchall()

    if not rows:
        console.print("[yellow]No matchup data available[/]")
        return pd.DataFrame()

    data = []
    for r in rows:
        r = dict(r)
        # Normalize order (alphabetical) so A vs B == B vs A
        styles = sorted([r["style1"], r["style2"]])
        is_decision = 1 if "decision" in (r["method"] or "").lower() else 0
        is_ko = 1 if "ko" in (r["method"] or "").lower() else 0
        is_sub = 1 if "sub" in (r["method"] or "").lower() else 0

        data.append({
            "matchup": f"{styles[0]} vs {styles[1]}",
            "style1": styles[0],
            "style2": styles[1],
            "duration_seconds": r["total_time_seconds"],
            "is_decision": is_decision,
            "is_ko": is_ko,
            "is_sub": is_sub,
            "finish_round": r["finish_round"],
        })

    df = pd.DataFrame(data)

    # Aggregate by matchup
    agg = df.groupby("matchup").agg(
        n_fights=("duration_seconds", "count"),
        avg_duration=("duration_seconds", "mean"),
        median_duration=("duration_seconds", "median"),
        finish_rate=("is_decision", lambda x: 1 - x.mean()),
        decision_rate=("is_decision", "mean"),
        ko_rate=("is_ko", "mean"),
        sub_rate=("is_sub", "mean"),
        avg_finish_round=("finish_round", "mean"),
    ).reset_index()

    agg = agg.sort_values("avg_duration")

    return agg


def display_matchup_matrix(matrix_df: pd.DataFrame) -> None:
    """Display the matchup matrix as a rich table."""
    if matrix_df.empty:
        return

    table = Table(title="Archetype Matchup Duration Matrix")
    table.add_column("Matchup", min_width=35)
    table.add_column("Fights", justify="right")
    table.add_column("Avg Duration", justify="right")
    table.add_column("Finish Rate", justify="right")
    table.add_column("KO Rate", justify="right")
    table.add_column("Sub Rate", justify="right")
    table.add_column("Dec Rate", justify="right")

    for _, row in matrix_df.iterrows():
        mins = int(row["avg_duration"] // 60)
        secs = int(row["avg_duration"] % 60)
        table.add_row(
            row["matchup"],
            str(int(row["n_fights"])),
            f"{mins}:{secs:02d}",
            f"{row['finish_rate']:.0%}",
            f"{row['ko_rate']:.0%}",
            f"{row['sub_rate']:.0%}",
            f"{row['decision_rate']:.0%}",
        )

    console.print(table)
