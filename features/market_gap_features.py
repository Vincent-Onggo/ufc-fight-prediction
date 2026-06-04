"""Direction 3: Feature additions targeting known market gaps.

Pre-specified hypotheses:
1. Referee finish-rate residual (controlling for matchup)
2. Fighter-specific R1/R2/R3 conditional finish rates  
3. Style mismatch encodings (striker vs grappler interaction terms)
4. Recent training camp / corner changes (if data available)
"""

import pandas as pd
import numpy as np
from typing import Dict, List
from rich.console import Console

console = Console()


def add_referee_finish_rate_residuals(df: pd.DataFrame) -> pd.DataFrame:
    """Add referee finish-rate residuals controlling for matchup difficulty."""
    console.print("[bold]Adding referee finish-rate residuals...[/]")
    
    df = df.copy()
    
    if "referee" not in df.columns:
        console.print("  [yellow]Warning: No referee column found[/]")
        return df
    
    # Calculate overall finish rates by referee
    referee_stats = df.groupby("referee").agg({
        "finish_round": ["count", "mean"],  # count fights, mean finish round
        "event_date": "max"  # to filter on recent data
    }).round(3)
    
    # Flatten multi-index
    referee_stats.columns = ["total_fights", "avg_finish_round", "last_date"]
    referee_stats = referee_stats[referee_stats["total_fights"] >= 10]  # Minimum sample
    
    # Calculate expected finish round based on matchup
    # Use weight class and fighter ELOs as proxy for matchup difficulty
    df["matchup_difficulty"] = df.get("elo_diff", 0).abs()  # Higher = more mismatched
    
    # Calculate referee residuals
    df["referee_residual"] = 0.0
    
    for referee, stats in referee_stats.iterrows():
        mask = df["referee"] == referee
        referee_fights = df[mask]
        
        if len(referee_fights) < 5:
            continue
            
        # Expected finish round based on matchup difficulty in this referee's fights
        X = referee_fights["matchup_difficulty"].values.reshape(-1, 1)
        y = referee_fights["finish_round"].values
        
        if len(X) > 5 and np.std(y) > 0:
            # Simple linear regression to get expected vs actual
            coeffs = np.polyfit(X.flatten(), y, 1)
            expected = np.polyval(coeffs, X.flatten())
            residuals = y - expected
            
            # Store the residual as a feature
            df.loc[mask, "referee_residual"] = np.mean(residuals)
    
    console.print(f"  Added referee_residual for {df['referee'].nunique()} referees")
    return df


def add_round_specific_finish_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Add fighter-specific conditional finish rates by round."""
    console.print("[bold]Adding round-specific finish rates...[/]")
    
    df = df.copy()
    
    # Need fighter IDs and round-by-round finish data
    if "fighter_id_f1" not in df.columns or "fighter_id_f2" not in df.columns:
        console.print("  [yellow]Warning: No fighter_id columns found[/]")
        return df
    
    # Calculate each fighter's finish rates by round
    def calculate_fighter_round_rates(fighter_id: str, position: str):
        """Calculate round-specific finish rates for a fighter."""
        # Get all fights for this fighter
        if position == "f1":
            mask = df["fighter_id_f1"] == fighter_id
        else:
            mask = df["fighter_id_f2"] == fighter_id
            
        fighter_fights = df[mask]
        
        if len(fighter_fights) < 5:
            return {}
        
        # Round-specific finish rates
        round_rates = {}
        for round_num in [1, 2, 3]:
            round_mask = fighter_fights["finish_round"] == round_num
            round_fights = fighter_fights[round_mask]
            
            if len(round_fights) > 0:
                # Finish rate = fights that ended in this round / total fights that reached this round
                reached_round = fighter_fights["scheduled_rounds"] >= round_num
                if reached_round.sum() > 0:
                    finish_rate = len(round_fights) / reached_round.sum()
                    round_rates[f"r{round_num}_finish_rate"] = finish_rate
                else:
                    round_rates[f"r{round_num}_finish_rate"] = 0.0
            else:
                round_rates[f"r{round_num}_finish_rate"] = 0.0
        
        return round_rates
    
    # Add features for both fighters
    for position in ["f1", "f2"]:
        for col in ["r1_finish_rate", "r2_finish_rate", "r3_finish_rate"]:
            df[f"{position}_{col}"] = 0.0
    
    # Calculate for all fighters
    all_fighters = set(df["fighter_id_f1"].unique()) | set(df["fighter_id_f2"].unique())
    
    for fighter_id in all_fighters:
        if pd.isna(fighter_id):
            continue
            
        # Fighter 1 rates
        f1_rates = calculate_fighter_round_rates(fighter_id, "f1")
        mask = df["fighter_id_f1"] == fighter_id
        for col, rate in f1_rates.items():
            df.loc[mask, f"f1_{col}"] = rate
        
        # Fighter 2 rates  
        f2_rates = calculate_fighter_round_rates(fighter_id, "f2")
        mask = df["fighter_id_f2"] == fighter_id
        for col, rate in f2_rates.items():
            df.loc[mask, f"f2_{col}"] = rate
    
    console.print(f"  Added round-specific finish rates for {len(all_fighters)} fighters")
    return df


def add_style_mismatch_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add style mismatch interaction terms (striker vs grappler)."""
    console.print("[bold]Adding style mismatch features...[/]")
    
    df = df.copy()
    
    # Need style classifications for both fighters
    if "style_f1" not in df.columns or "style_f2" not in df.columns:
        console.print("  [yellow]Warning: No style columns found[/]")
        return df
    
    # Define style categories
    def categorize_style(style):
        if pd.isna(style):
            return "unknown"
        style = str(style).lower()
        if any(word in style for word in ["wrestling", "bjj", "grappling", "judo"]):
            return "grappler"
        elif any(word in style for word in ["striking", "muay thai", "boxing", "kickboxing"]):
            return "striker"
        else:
            return "mixed"
    
    # Categorize styles
    df["style_cat_f1"] = df["style_f1"].apply(categorize_style)
    df["style_cat_f2"] = df["style_f2"].apply(categorize_style)
    
    # Create interaction features
    df["style_matchup"] = df["style_cat_f1"] + "_vs_" + df["style_cat_f2"]
    
    # Specific mismatch indicators
    df["striker_vs_grappler"] = ((df["style_cat_f1"] == "striker") & (df["style_cat_f2"] == "grappler")) | \
                               ((df["style_cat_f1"] == "grappler") & (df["style_cat_f2"] == "striker"))
    
    df["grappler_vs_grappler"] = (df["style_cat_f1"] == "grappler") & (df["style_cat_f2"] == "grappler")
    df["striker_vs_striker"] = (df["style_cat_f1"] == "striker") & (df["style_cat_f2"] == "striker")
    
    # Style similarity score
    style_similarity_map = {
        ("striker", "striker"): 1.0,
        ("grappler", "grappler"): 1.0,
        ("mixed", "mixed"): 1.0,
        ("striker", "mixed"): 0.5,
        ("mixed", "striker"): 0.5,
        ("grappler", "mixed"): 0.5,
        ("mixed", "grappler"): 0.5,
        ("striker", "grappler"): 0.0,
        ("grappler", "striker"): 0.0,
    }
    
    df["style_similarity"] = df.apply(
        lambda row: style_similarity_map.get((row["style_cat_f1"], row["style_cat_f2"]), 0.0), 
        axis=1
    )
    
    # Show distribution
    style_dist = df["style_matchup"].value_counts()
    console.print(f"  Style matchups: {dict(style_dist)}")
    
    return df


def add_recent_camp_changes(df: pd.DataFrame) -> pd.DataFrame:
    """Add recent training camp/corner change features."""
    console.print("[bold]Adding recent camp change features...[/]")
    
    df = df.copy()
    
    # Look for corner change indicators in available columns
    corner_cols = [col for col in df.columns if "corner" in col.lower() or "camp" in col.lower()]
    
    if not corner_cols:
        console.print("  [yellow]Warning: No camp/corner data found[/]")
        return df
    
    console.print(f"  Found camp-related columns: {corner_cols}")
    
    # For now, create placeholder features
    df["recent_camp_change_f1"] = False
    df["recent_camp_change_f2"] = False
    
    # TODO: Implement actual camp change logic when data is available
    
    return df


def add_market_gap_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add all market gap features to the dataframe."""
    console.print("[bold]=== Adding Market Gap Features ===[/]")
    
    original_cols = len(df.columns)
    
    # Add each feature set
    df = add_referee_finish_rate_residuals(df)
    df = add_round_specific_finish_rates(df) 
    df = add_style_mismatch_features(df)
    df = add_recent_camp_changes(df)
    
    new_cols = len(df.columns) - original_cols
    console.print(f"[bold]Added {new_cols} new market gap features[/]")
    
    return df


def get_market_gap_feature_columns() -> List[str]:
    """Return list of market gap feature column names."""
    return [
        "referee_residual",
        "f1_r1_finish_rate", "f1_r2_finish_rate", "f1_r3_finish_rate",
        "f2_r1_finish_rate", "f2_r2_finish_rate", "f2_r3_finish_rate", 
        "striker_vs_grappler", "grappler_vs_grappler", "striker_vs_striker",
        "style_similarity", "recent_camp_change_f1", "recent_camp_change_f2"
    ]


if __name__ == "__main__":
    # Test the features
    from features.engineer import build_feature_matrix, impute_with_weight_class_averages
    
    console.print("Testing market gap features...")
    df = build_feature_matrix()
    df = impute_with_weight_class_averages(df)
    df_enhanced = add_market_gap_features(df)
    
    console.print(f"Original features: {len(df.columns)}")
    console.print(f"Enhanced features: {len(df_enhanced.columns)}")
    console.print(f"Market gap features added: {len(get_market_gap_feature_columns())}")
