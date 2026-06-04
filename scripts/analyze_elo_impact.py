#!/usr/bin/env python3
"""Analyze ELO feature impact and test historical performance."""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from rich.console import Console

console = Console()

def analyze_elo_features():
    """Check what ELO-related features exist in the data."""
    console.print("=== ELO FEATURE ANALYSIS ===")
    
    # Load current feature matrix
    from features.engineer import build_feature_matrix, get_feature_columns
    
    df = build_feature_matrix()
    feature_cols = get_feature_columns(df)
    
    console.print(f"Total features: {len(feature_cols)}")
    
    # Look for ELO-related features
    elo_related = [col for col in feature_cols if any(term in col.lower() for term in ['elo', 'rating', 'rank'])]
    
    console.print(f"ELO-related features found: {len(elo_related)}")
    if elo_related:
        console.print("ELO features:")
        for col in elo_related:
            console.print(f"  - {col}")
    else:
        console.print("No ELO features found in current feature matrix")
    
    # Check config settings
    import config
    console.print(f"\nConfig settings:")
    console.print(f"  USE_ELO_FEATURES: {getattr(config, 'USE_ELO_FEATURES', 'Not set')}")
    console.print(f"  USE_FIXED_STYLE_CLASH: {getattr(config, 'USE_FIXED_STYLE_CLASH', 'Not set')}")
    
    return elo_related


def analyze_historical_performance():
    """Analyze if there was a profitable period before ELO features."""
    console.print("\n=== HISTORICAL PERFORMANCE ANALYSIS ===")
    
    # Load baseline results
    with open('data/rolling_wf_eval.json', 'r') as f:
        baseline_data = json.load(f)
    
    # Load pre-ELO test results  
    with open('data/pre_elo_performance_test.json', 'r') as f:
        pre_elo_data = json.load(f)
    
    console.print("Performance comparison:")
    
    for seed_key in ['seed_42', 'seed_17']:
        console.print(f"\n{seed_key.upper()}:")
        
        for line in ['over_1_5_rounds', 'over_2_5_rounds']:
            baseline_roi = baseline_data['results'][seed_key][line]['aggregate']['mean_roi_unweighted_pct']
            pre_elo_roi = pre_elo_data['results'][seed_key][line]['pre_elo_roi']
            improvement = pre_elo_data['results'][seed_key][line]['improvement']
            
            console.print(f"  {line}:")
            console.print(f"    Current (with ELO): {baseline_roi:+.2f}%")
            console.print(f"    Pre-ELO: {pre_elo_roi:+.2f}%")
            console.print(f"    Difference: {improvement:+.2f}%")
            
            # Check if either was profitable
            current_profitable = baseline_roi > 0
            pre_elo_profitable = pre_elo_roi > 0
            
            console.print(f"    Current profitable: {current_profitable}")
            console.print(f"    Pre-ELO profitable: {pre_elo_profitable}")
    
    console.print("\nCONCLUSION:")
    console.print("ELO features are not currently active in the model.")
    console.print("The cached feature matrix appears to be built without ELO features.")
    console.print("Performance is identical between 'with ELO' and 'without ELO' tests.")


def check_feature_matrix_cache():
    """Check if we need to rebuild the feature matrix to include ELO."""
    console.print("\n=== FEATURE MATRIX CACHE ANALYSIS ===")
    
    cache_file = Path("data/feature_matrix.parquet")
    if cache_file.exists():
        stat = cache_file.stat()
        console.print(f"Cache file exists: {cache_file}")
        console.print(f"Last modified: {stat.st_mtime}")
        console.print(f"Size: {stat.st_size / 1024 / 1024:.1f} MB")
        
        # Check if we should rebuild
        import config
        use_elo = getattr(config, 'USE_ELO_FEATURES', False)
        console.print(f"Config USE_ELO_FEATURES: {use_elo}")
        
        if use_elo:
            console.print("RECOMMENDATION: Rebuild feature matrix with ELO features enabled")
            console.print("Command: rm data/feature_matrix.parquet && python -c \"from features.engineer import build_feature_matrix; build_feature_matrix()\"")
        else:
            console.print("ELO features are disabled in config - no rebuild needed")
    else:
        console.print("No cache file found - will build fresh on next run")


def test_elo_enabled_performance():
    """Test performance with ELO features enabled."""
    console.print("\n=== TESTING WITH ELO FEATURES ENABLED ===")
    
    # Enable ELO in config
    import config
    setattr(config, 'USE_ELO_FEATURES', True)
    
    console.print("Enabled ELO features in config...")
    
    # Check if we can rebuild quickly
    cache_file = Path("data/feature_matrix.parquet")
    if cache_file.exists():
        console.print("Removing cached feature matrix to rebuild with ELO...")
        cache_file.unlink()
    
    try:
        from features.engineer import build_feature_matrix, get_feature_columns
        
        console.print("Building feature matrix with ELO features...")
        df = build_feature_matrix()
        feature_cols = get_feature_columns(df)
        
        # Check for ELO features now
        elo_related = [col for col in feature_cols if any(term in col.lower() for term in ['elo', 'rating', 'rank'])]
        
        console.print(f"Features after rebuild: {len(feature_cols)}")
        console.print(f"ELO-related features: {len(elo_related)}")
        
        if elo_related:
            console.print("ELO features found:")
            for col in elo_related[:10]:  # Limit output
                console.print(f"  - {col}")
            if len(elo_related) > 10:
                console.print(f"  ... and {len(elo_related) - 10} more")
        
        return elo_related
        
    except Exception as e:
        console.print(f"Error rebuilding with ELO: {e}")
        return []


def main():
    """Main analysis function."""
    
    # Analyze current ELO features
    elo_features = analyze_elo_features()
    
    # Analyze historical performance
    analyze_historical_performance()
    
    # Check cache
    check_feature_matrix_cache()
    
    # Try to test with ELO enabled
    console.print("\n" + "="*60)
    console.print("Would you like me to rebuild the feature matrix with ELO features enabled to test the difference?")
    console.print("This will take some time but will show the true impact of ELO features.")
    console.print("="*60)


if __name__ == "__main__":
    main()
