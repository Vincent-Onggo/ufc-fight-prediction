"""Compare bankroll curves across backtest variants at $1000 start, 1/6 Kelly."""

from __future__ import annotations

import json
from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from database.db import get_connection
from predict.kelly import american_to_decimal


VARIANTS = [
    ("A: baseline (pre-fix)",                  "data/backtest_3yr.json",          "#999"),
    ("B: + pickem gate",                       "data/backtest_3yr_B_pickem.json", "#1f6feb"),
    ("SHIPPED: pickem + no dog bets",          "data/backtest_3yr_shipped.json",  "#218838"),
]
START_BANKROLL = 1000.0
KELLY_FRACTION = 1 / 6
MAX_STAKE_PCT = 0.05


def _load(path: str) -> pd.DataFrame:
    d = json.load(open(path))
    rows: list[dict[str, Any]] = []
    for w in d["runs"]["fundamentals"]["windows"]:
        for b in w["bets"]:
            rows.append({**b, "window_start": w["start"]})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    conn = get_connection()
    ids = list(df["fight_id"].unique())
    ph = ",".join("?" * len(ids))
    dates = pd.DataFrame(
        conn.execute(
            f"SELECT f.fight_id, e.date AS event_date "
            f"FROM fights f JOIN events e USING(event_id) "
            f"WHERE f.fight_id IN ({ph})",
            ids,
        ).fetchall(),
        columns=["fight_id", "event_date"],
    )
    df = df.merge(dates, on="fight_id")
    df["event_date"] = pd.to_datetime(df["event_date"])
    return df.sort_values("event_date", kind="stable").reset_index(drop=True)


def _simulate(bets: pd.DataFrame, start: float) -> pd.DataFrame:
    bankroll = start
    curve = [{"date": bets["event_date"].min() - pd.Timedelta(days=7), "bankroll": start}]
    for _, b in bets.iterrows():
        p = float(b["model_p"])
        dec = american_to_decimal(int(b["odds"]))
        bp = dec - 1
        f_k = max(0.0, (p * bp - (1 - p)) / bp) if bp > 0 else 0.0
        wager = min(bankroll * KELLY_FRACTION * f_k, bankroll * MAX_STAKE_PCT)
        if wager < 1.0:
            continue
        bankroll += wager * bp if int(b["won"]) else -wager
        curve.append({"date": b["event_date"], "bankroll": bankroll})
    return pd.DataFrame(curve)


def main() -> None:
    fig, ax = plt.subplots(figsize=(12, 6))

    summary_lines = []
    for label, path, color in VARIANTS:
        bets = _load(path)
        curve = _simulate(bets, START_BANKROLL)
        end = curve["bankroll"].iloc[-1]
        peak = curve["bankroll"].max()
        dd = ((curve["bankroll"].cummax() - curve["bankroll"]) / curve["bankroll"].cummax()).max() * 100
        ax.plot(
            curve["date"], curve["bankroll"], linewidth=1.8, color=color,
            label=f"{label} → ${end:,.0f} (peak ${peak:,.0f}, DD {dd:.1f}%, n={len(bets)})",
        )
        summary_lines.append(f"{label}: end=${end:,.2f} peak=${peak:,.2f} dd={dd:.2f}% n_bets={len(bets)}")

    ax.axhline(START_BANKROLL, color="#999", linestyle="--", linewidth=0.8)
    ax.set_title("3yr walk-forward bankroll curves — $1000 start, 1/6 Kelly", fontsize=12)
    ax.set_xlabel("Date")
    ax.set_ylabel("Bankroll ($)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig("data/bankroll_3yr_compare.png", dpi=140)
    print("saved → data/bankroll_3yr_compare.png\n")
    for s in summary_lines:
        print(s)


if __name__ == "__main__":
    main()
