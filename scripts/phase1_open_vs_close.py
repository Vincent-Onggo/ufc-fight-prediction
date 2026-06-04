"""Phase 1 sanity check: does the open->close line movement carry signal?

Uses the 939 fights already backfilled (source = bestfightodds_open /
_t24h / _close) to answer two questions before we finish the BFO scrape:

  1. How big is the open->close move, in no-vig prob terms?  If it's tiny,
     there's no edge to capture and Phase 1 is also a dud.

  2. Does the closing line systematically beat the opening line on the
     fight winner?  i.e., would a "bet whichever side the line moved
     toward" rule have positive CLV?  This is the cleanest test of
     "is the market efficient at open" -- if closes beat opens, opens
     contain capturable information.
"""
from __future__ import annotations

import sqlite3
import numpy as np
import pandas as pd


def american_to_decimal(odds: int) -> float:
    return 1 + (odds / 100 if odds > 0 else 100 / -odds)


def implied_prob(odds: int) -> float:
    d = american_to_decimal(odds)
    return 1.0 / d


def no_vig(p1: float, p2: float) -> tuple[float, float]:
    s = p1 + p2
    return p1 / s, p2 / s


def main() -> None:
    conn = sqlite3.connect("data/ufc.db")
    conn.row_factory = sqlite3.Row
    q = """
    SELECT f.fight_id, f.fighter1_id, f.fighter2_id, f.winner_id,
           e.date AS event_date,
           op.fighter1_odds AS f1_open, op.fighter2_odds AS f2_open,
           cl.fighter1_odds AS f1_close, cl.fighter2_odds AS f2_close
    FROM fights f
    JOIN events e ON f.event_id = e.event_id
    JOIN odds_moneyline op
      ON op.fight_id = f.fight_id AND op.source = 'bestfightodds_open'
    JOIN odds_moneyline cl
      ON cl.fight_id = f.fight_id AND cl.source = 'bestfightodds_close'
    WHERE f.winner_id IS NOT NULL
    """
    df = pd.DataFrame([dict(r) for r in conn.execute(q).fetchall()])
    conn.close()
    print(f"fights with open+close+winner: {len(df)}")
    if df.empty:
        return

    # No-vig probabilities, oriented to fighter1.
    p1_open_v, p2_open_v = zip(*[
        no_vig(implied_prob(a), implied_prob(b))
        for a, b in zip(df.f1_open, df.f2_open)
    ])
    p1_close_v, p2_close_v = zip(*[
        no_vig(implied_prob(a), implied_prob(b))
        for a, b in zip(df.f1_close, df.f2_close)
    ])
    df["p1_open"] = p1_open_v
    df["p1_close"] = p1_close_v
    df["move"] = df.p1_close - df.p1_open
    df["f1_won"] = (df.winner_id == df.fighter1_id).astype(int)

    # The `fights` table stores fighter1 = winner by convention, so
    # p1/f1_won is degenerate. Re-orient on "favorite-at-open" -- the
    # side with higher opening no-vig prob -- which is outcome-
    # independent. This gives genuine class variance for sections 3/4.
    fav_is_f1 = df.p1_open >= 0.5
    df["p_fav_open"] = np.where(fav_is_f1, df.p1_open, 1 - df.p1_open)
    df["p_fav_close"] = np.where(fav_is_f1, df.p1_close, 1 - df.p1_close)
    df["fav_move"] = df.p_fav_close - df.p_fav_open
    df["fav_won"] = np.where(fav_is_f1, df.f1_won, 1 - df.f1_won)

    # 1. Move magnitude  (oriented on favorite-at-open for readability)
    print("\n1) Open -> close move (favorite-at-open no-vig prob):")
    print(f"   mean abs move: {df.fav_move.abs().mean():.4f}")
    print(f"   p50 abs move:  {df.fav_move.abs().median():.4f}")
    print(f"   p90 abs move:  {df.fav_move.abs().quantile(0.9):.4f}")
    print(f"   p99 abs move:  {df.fav_move.abs().quantile(0.99):.4f}")
    print(f"   fraction |move| > 0.03: {(df.fav_move.abs() > 0.03).mean():.1%}")
    print(f"   fraction |move| > 0.05: {(df.fav_move.abs() > 0.05).mean():.1%}")
    print(f"   fraction |move| > 0.10: {(df.fav_move.abs() > 0.10).mean():.1%}")

    # 2. Brier on the favorite-at-open outcome (orientation-invariant
    # comparison since both probabilities are oriented the same way).
    brier_open = ((df.p_fav_open - df.fav_won) ** 2).mean()
    brier_close = ((df.p_fav_close - df.fav_won) ** 2).mean()
    print("\n2) Brier on fav_won (lower = better):")
    print(f"   open  Brier: {brier_open:.4f}")
    print(f"   close Brier: {brier_close:.4f}")
    print(f"   delta:       {brier_open - brier_close:+.4f}  "
          f"(positive => close is more accurate)")
    print(f"   For reference, Phase 0b had fundamentals vs market delta "
          f"= +0.0025 (n.s.).")

    # 3. Line-follower CLV: when the line moves toward a side past a
    # threshold, does that side win more often than the OPENER priced?
    th = 0.02
    move_toward_fav = df[df.fav_move > th]
    move_toward_dog = df[df.fav_move < -th]
    print(f"\n3) 'Line-follower' CLV check (threshold |move|>{th:.2f}):")
    for label, sub, side_p_open, side_won in (
        ("toward favorite",
         move_toward_fav, move_toward_fav.p_fav_open, move_toward_fav.fav_won),
        ("toward underdog",
         move_toward_dog, 1 - move_toward_dog.p_fav_open,
         1 - move_toward_dog.fav_won),
    ):
        if len(sub) == 0:
            continue
        win_rate = side_won.mean()
        opener_implied = side_p_open.mean()
        edge = win_rate - opener_implied
        print(f"   {label}: n={len(sub):4d}  win_rate={win_rate:.3f}  "
              f"opener_implied={opener_implied:.3f}  edge={edge:+.3f}")

    # 4. Does the close add info above the open? Logistic with both.
    from sklearn.linear_model import LogisticRegression
    X_open = df[["p_fav_open"]].to_numpy()
    X_both = df[["p_fav_open", "p_fav_close"]].to_numpy()
    y = df.fav_won.to_numpy()
    ll_open = LogisticRegression().fit(X_open, y).predict_proba(X_open)[:, 1]
    ll_both = LogisticRegression().fit(X_both, y).predict_proba(X_both)[:, 1]
    from sklearn.metrics import brier_score_loss, log_loss
    print("\n4) Logistic fit -- does close add info above open?")
    print(f"   open-only   Brier={brier_score_loss(y, ll_open):.4f}  "
          f"logloss={log_loss(y, ll_open):.4f}")
    print(f"   open+close  Brier={brier_score_loss(y, ll_both):.4f}  "
          f"logloss={log_loss(y, ll_both):.4f}")


if __name__ == "__main__":
    main()
