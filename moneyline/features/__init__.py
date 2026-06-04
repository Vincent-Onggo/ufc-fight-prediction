"""Moneyline-specific features.

Modules:
    track_record  — Elo, opponent quality, layoff, momentum (P4)
    age           — age × division decline curves (P3)
    style         — style clustering and mismatch matrix (P2; lives in moneyline/style)
    microstructure — line movement, weight misses, late notice (P5)
    builder       — build_moneyline_feature_matrix joins everything

Every feature is computed strictly from data preceding the fight date.
The orientation layer in ``moneyline.orientation`` then maps per-fighter
features to ``_fav`` / ``_dog`` / ``_diff`` columns on the oriented frame.
"""
