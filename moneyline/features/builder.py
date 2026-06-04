"""Unified feature-matrix builder for the moneyline model.

Composes:
    * orientation (favorite/underdog convention) — moneyline.orientation
    * track-record + Elo + layoff               — moneyline.features.track_record
    * age × division decline                     — moneyline.features.age
    * style cluster + mismatch                   — moneyline.style.{cluster,mismatch}
    * microstructure (currently a no-op)         — moneyline.features.microstructure

Three preset feature sets — wired to the three-way model comparison the
spec calls for in P7:

    * ``market``      — closing line only  (P1 floor)
    * ``fundamentals``— market + lean-age + track-record + style mismatch
                        (no microstructure; the spec's "honest fundamentals
                        beat the market?" model)
    * ``full``        — fundamentals + microstructure (currently identical
                        to fundamentals because no microstructure features
                        are available — see moneyline.features.microstructure)
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from database.db import get_connection
from moneyline.orientation import build_oriented_frame
from moneyline.features import age as age_mod
from moneyline.features import track_record as tr_mod
from moneyline.features import microstructure as ms_mod
from moneyline.features import method as method_mod
from moneyline.features import recent_form as rf_mod
from moneyline.style import cluster as clu_mod
from moneyline.style import mismatch as mm_mod


@dataclass
class FeatureBundle:
    df: pd.DataFrame
    cols: dict[str, list[str]]  # preset name → feature column list
    decline_curves: dict
    mismatch_matrix: object  # MismatchMatrix


def build_moneyline_feature_matrix(
    cluster_fit_cutoff: str = "2022-01-01",
) -> FeatureBundle:
    """Compose the full moneyline feature frame and feature-column presets.

    All fitted artifacts (decline curves, GMM scaler/model, mismatch
    matrix) use only data strictly before ``cluster_fit_cutoff`` so the
    feature definitions themselves are leakage-safe for any WF window
    starting at or after that date.
    """
    conn = get_connection()
    try:
        oriented = build_oriented_frame(conn=conn)

        track = tr_mod.build_track_record_features(conn=conn)
        age_df, curves = age_mod.build_age_features(
            conn=conn, curve_cutoff_date=cluster_fit_cutoff
        )
        style_df, _gmm, _scaler, _vec_cols = clu_mod.build_style_vectors(
            conn=conn, cluster_fit_cutoff=cluster_fit_cutoff
        )
        method_df = method_mod.build_method_features(conn=conn)
        rf_df = rf_mod.build_recent_form_features(conn=conn)
        fights = pd.DataFrame([dict(r) for r in conn.execute(
            "SELECT fight_id, event_date, fighter1_id, fighter2_id, "
            "winner_id, method FROM fights"
        ).fetchall()])
    finally:
        conn.close()

    mm_matrix = mm_mod.fit_mismatch_matrix(
        style_df, fights, cutoff=cluster_fit_cutoff, K=clu_mod.N_CLUSTERS
    )

    df = tr_mod.attach_to_oriented(oriented, track)
    df = age_mod.attach_to_oriented(df, age_df)
    df = mm_mod.add_mismatch_features(df, style_df, mm_matrix)
    df = method_mod.attach_to_oriented(df, method_df)
    df = rf_mod.attach_to_oriented(df, rf_df)
    df = ms_mod.add_microstructure_features(df)

    # Attach 6-class method_class target for the multinomial routing
    # model. This column is consumed by moneyline.method_model only;
    # binary models can ignore it.
    from moneyline.method_model import attach_method_target
    df = attach_method_target(df)

    market_cols = ["p_fav_no_vig"]
    # "Fundamentals" = the subset that actually beat market on WF Brier
    # (2026-05-05 ablation, see moneyline/features/age.py docstring +
    # null-result notes in track_record.py and style/mismatch.py).
    # Track-record (Elo + SOS + layoff) and style mismatch were tested
    # individually and stacked; both failed the |z| ≥ 1 Brier-improvement
    # bar, so they're excluded from the default presets — but their
    # builders remain callable for ablation and possible CLV rescue in
    # P7 backtests.
    fundamentals_cols = market_cols + age_mod.feature_columns_lean()
    full_cols = fundamentals_cols + ms_mod.feature_columns()
    # Kitchen-sink preset for ablation: every feature module's output.
    # Documented as a null result on Brier; kept here so the WF compare
    # can show the diagnostic "more features make it worse" datum.
    kitchen_sink_cols = (
        market_cols
        + age_mod.feature_columns_lean()
        + tr_mod.feature_columns()
        + mm_mod.feature_columns()
        + method_mod.feature_columns()
        + ms_mod.feature_columns()
    )
    # Method-routing preset: market + lean age + lean method propensity.
    # Used by moneyline.method_model.run_walk_forward_method (multinomial
    # head) — NOT a binary preset. Listed here so feature audits can
    # report it alongside the binary presets.
    method_routing_cols = (
        market_cols
        + age_mod.feature_columns_lean()
        + method_mod.feature_columns_lean()
    )

    return FeatureBundle(
        df=df,
        cols={
            "market": market_cols,
            "fundamentals": fundamentals_cols,
            "full": full_cols,
            "kitchen_sink": kitchen_sink_cols,
            "method_routing": method_routing_cols,
        },
        decline_curves=curves,
        mismatch_matrix=mm_matrix,
    )
