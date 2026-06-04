"""Pairwise style-cluster mismatch features for moneyline modeling.

Given soft-cluster vectors from ``moneyline.style.cluster``, builds a
K×K historical winrate matrix W[i, j] = P(cluster i fighter beats
cluster j fighter), measured over UFC fights strictly before
``mismatch_fit_cutoff`` (default 2022-01-01). Per-fight mismatch
features are then computed by mixing each fighter's soft cluster
vector against the matrix:

    mismatch_winrate_fav = Σᵢ Σⱼ p_fav[i] · p_dog[j] · W[i, j]
    mismatch_winrate_dog = 1 - mismatch_winrate_fav   (zero-sum)
    mismatch_winrate_diff = 2 · (mismatch_winrate_fav − 0.5)

The matrix is built from each historical fight by hard-assigning each
fighter to argmax cluster (the soft-mixture cell counts double-count
information; hard counts produce a more interpretable rate). Cells
with fewer than 30 historical fights fall back to 0.5 to avoid
small-sample noise.

Null result on Brier (2026-05-05): GMM K=6 mismatch features failed
the WF gate — adding them to ``market_only`` increased Brier 0.2024
→ 0.2049, and stacking them on the already-positive ``market +
lean-age`` set degraded it from 0.1992 back to 0.2044. The cell
counts for some K=6 cluster pairs are well-populated (e.g. cluster
1 ↔ cluster 4 with n=421) and look sensible (cluster 2 beats
cluster 1 at 0.63 winrate), but the per-fight mismatch_winrate_fav
distribution is tightly concentrated around 0.5 (SD 0.035) and 43%
of oriented fights have at least one fighter with no valid pre-fight
style vector (debutants / <3 prior UFC fights). The feature carries
real signal in principle but doesn't beat what the closing line
already prices, and the missing-flag pattern itself appears to act
as a noise covariate. Module retained for ablation + diagnostic use;
not in the production feature set unless P7's CLV path rescues it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from features.feature_config import EXCLUDED_METHODS


@dataclass
class MismatchMatrix:
    K: int
    matrix: np.ndarray  # K × K winrate of cluster i vs cluster j
    n: np.ndarray       # K × K cell counts


def fit_mismatch_matrix(
    style_df: pd.DataFrame,
    fights_with_winners: pd.DataFrame,
    cutoff: str,
    K: int,
    min_cell_n: int = 30,
) -> MismatchMatrix:
    """Build the K×K cluster-vs-cluster historical winrate matrix.

    Args:
        style_df: per-(fighter_id, fight_id) frame with cluster_p_0..K-1.
        fights_with_winners: must have fight_id, event_date, fighter1_id,
            fighter2_id, winner_id, method.
        cutoff: only fights with event_date < cutoff contribute to the matrix.
        K: number of clusters.
        min_cell_n: cells with fewer entries than this fall back to 0.5.
    """
    cluster_cols = [f"cluster_p_{k}" for k in range(K)]
    style_pairs = style_df[["fighter_id", "fight_id", *cluster_cols]].copy()
    # Hard cluster assignment per (fighter, fight).
    valid_mask = style_pairs[cluster_cols].notna().all(axis=1)
    style_pairs = style_pairs[valid_mask].copy()
    style_pairs["hard"] = style_pairs[cluster_cols].to_numpy().argmax(axis=1)
    style_idx: dict[tuple[str, str], int] = dict(
        zip(zip(style_pairs["fighter_id"], style_pairs["fight_id"]),
            style_pairs["hard"])
    )

    excluded = set(EXCLUDED_METHODS)
    fights = fights_with_winners.copy()
    fights = fights[fights["event_date"] < cutoff]
    fights = fights[~fights["method"].isin(excluded)]
    fights = fights[fights["winner_id"].notna()]

    wins = np.zeros((K, K), dtype=float)
    n = np.zeros((K, K), dtype=float)
    for r in fights.itertuples(index=False):
        c1 = style_idx.get((r.fighter1_id, r.fight_id))
        c2 = style_idx.get((r.fighter2_id, r.fight_id))
        if c1 is None or c2 is None:
            continue
        if r.winner_id == r.fighter1_id:
            wins[c1, c2] += 1
            n[c1, c2] += 1
            n[c2, c1] += 1  # also a "loss" for c2 vs c1
        elif r.winner_id == r.fighter2_id:
            wins[c2, c1] += 1
            n[c1, c2] += 1
            n[c2, c1] += 1

    matrix = np.full((K, K), 0.5)
    enough = n >= min_cell_n
    matrix[enough] = wins[enough] / n[enough]
    return MismatchMatrix(K=K, matrix=matrix, n=n)


def add_mismatch_features(
    oriented: pd.DataFrame,
    style_df: pd.DataFrame,
    matrix: MismatchMatrix,
) -> pd.DataFrame:
    """Append mismatch_winrate_fav / _dog / _diff to an oriented frame."""
    K = matrix.K
    cluster_cols = [f"cluster_p_{k}" for k in range(K)]

    # Build (fighter_id, fight_id) → cluster prob vector.
    sub = style_df[["fighter_id", "fight_id", *cluster_cols]]
    cube = sub.set_index(["fight_id", "fighter_id"])

    out = oriented.copy()
    fav_idx = list(zip(out["fight_id"], out["favorite_id"]))
    dog_idx = list(zip(out["fight_id"], out["underdog_id"]))

    # Some rows won't have a valid cluster vector (debutants); those get NaN.
    fav_arr = cube.reindex(fav_idx)[cluster_cols].to_numpy(dtype=float)
    dog_arr = cube.reindex(dog_idx)[cluster_cols].to_numpy(dtype=float)

    # mismatch_winrate_fav = p_fav.T @ matrix @ p_dog ; row-wise.
    M = matrix.matrix
    fav_vals = np.einsum("ni,ij,nj->n", fav_arr, M, dog_arr)

    out["mismatch_winrate_fav"] = fav_vals
    out["mismatch_winrate_diff"] = 2.0 * (fav_vals - 0.5)
    return out


def feature_columns() -> list[str]:
    return ["mismatch_winrate_fav", "mismatch_winrate_diff"]
