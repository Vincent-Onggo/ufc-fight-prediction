"""Replay the 3-year moneyline backtest at a $1000 starting bankroll.

Reads data/backtest_3yr.json (per-bet model_p / odds / won), looks up real
event_date for each fight_id in the DB, sorts chronologically, and
re-simulates 1/6-Kelly sizing from a $1000 start. Plots the equity curve.
"""

from __future__ import annotations

import json
import os

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from database.db import get_connection
from predict.kelly import american_to_decimal


BACKTEST_JSON = "data/backtest_3yr.json"
OUT_PNG = "data/bankroll_3yr_1k.png"
START_BANKROLL = 1000.0
KELLY_FRACTION = 1 / 6
MAX_STAKE_PCT = 0.05
MIN_WAGER = 1.0


def load_bets() -> pd.DataFrame:
    d = json.load(open(BACKTEST_JSON))
    rows = []
    for w in d["runs"]["fundamentals"]["windows"]:
        for b in w["bets"]:
            rows.append({**b, "window": w["label"], "window_start": w["start"]})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    conn = get_connection()
    ids = list(df["fight_id"].unique())
    placeholders = ",".join("?" * len(ids))
    q = (
        f"SELECT f.fight_id, e.date AS event_date "
        f"FROM fights f JOIN events e USING(event_id) "
        f"WHERE f.fight_id IN ({placeholders})"
    )
    dates = pd.DataFrame(conn.execute(q, ids).fetchall(), columns=["fight_id", "event_date"])
    df = df.merge(dates, on="fight_id", how="left")
    df["event_date"] = pd.to_datetime(df["event_date"])
    df = df.sort_values("event_date", kind="stable").reset_index(drop=True)
    return df


def simulate(bets: pd.DataFrame, bankroll: float) -> pd.DataFrame:
    curve = []
    skipped = 0
    for _, b in bets.iterrows():
        p = float(b["model_p"])
        dec = american_to_decimal(int(b["odds"]))
        b_profit = dec - 1.0
        f_kelly = max(0.0, (p * b_profit - (1 - p)) / b_profit) if b_profit > 0 else 0.0
        wager = min(bankroll * KELLY_FRACTION * f_kelly, bankroll * MAX_STAKE_PCT)
        if wager < MIN_WAGER:
            skipped += 1
            curve.append({"date": b["event_date"], "bankroll": bankroll, "took_bet": False})
            continue
        if int(b["won"]) == 1:
            bankroll += wager * b_profit
        else:
            bankroll -= wager
        curve.append({"date": b["event_date"], "bankroll": bankroll, "took_bet": True})
    print(f"skipped (sub-$1 wager): {skipped} of {len(bets)}")
    return pd.DataFrame(curve)


def plot(curve: pd.DataFrame, path: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.5))

    # Prepend starting point
    start_row = pd.DataFrame(
        [{"date": curve["date"].min() - pd.Timedelta(days=7), "bankroll": START_BANKROLL}]
    )
    plot_df = pd.concat([start_row, curve[["date", "bankroll"]]], ignore_index=True)

    ax.plot(plot_df["date"], plot_df["bankroll"], linewidth=1.8, color="#1f6feb")
    ax.axhline(START_BANKROLL, color="#999", linestyle="--", linewidth=0.8, label=f"start ${START_BANKROLL:.0f}")

    end_bankroll = curve["bankroll"].iloc[-1]
    peak_bankroll = curve["bankroll"].max()
    pct_return = (end_bankroll / START_BANKROLL - 1) * 100

    ax.set_title(
        f"Moneyline model — 3yr walk-forward backtest (1/6 Kelly)\n"
        f"${START_BANKROLL:.0f} → ${end_bankroll:.2f}  ({pct_return:+.1f}%)  •  peak ${peak_bankroll:.2f}",
        fontsize=12,
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("Bankroll ($)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    print(f"saved → {path}")


def main() -> None:
    bets = load_bets()
    print(f"loaded {len(bets)} bets, dates {bets['event_date'].min().date()} → {bets['event_date'].max().date()}")
    curve = simulate(bets, START_BANKROLL)
    plot(curve, OUT_PNG)
    print(f"final bankroll: ${curve['bankroll'].iloc[-1]:.2f}")
    print(f"max drawdown from peak: {((curve['bankroll'].cummax() - curve['bankroll']) / curve['bankroll'].cummax()).max() * 100:.2f}%")


if __name__ == "__main__":
    main()
