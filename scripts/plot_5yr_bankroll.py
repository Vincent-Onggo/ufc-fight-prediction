"""Plot the 5-year shipped-config bankroll curve at $1000 start, 1/6 Kelly."""

from __future__ import annotations

import json

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from database.db import get_connection
from predict.kelly import american_to_decimal


BACKTEST_JSON = "data/backtest_5yr_shipped.json"
OUT_PNG = "data/bankroll_5yr_1k.png"
START_BANKROLL = 1000.0
KELLY_FRACTION = 1 / 6
MAX_STAKE_PCT = 0.05


def load_bets() -> pd.DataFrame:
    d = json.load(open(BACKTEST_JSON))
    rows = []
    for w in d["runs"]["fundamentals"]["windows"]:
        for b in w["bets"]:
            rows.append({**b, "window": w["label"]})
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


def simulate(bets: pd.DataFrame, start: float) -> pd.DataFrame:
    bankroll = start
    rows = [{"date": bets["event_date"].min() - pd.Timedelta(days=14), "bankroll": start}]
    for _, b in bets.iterrows():
        p = float(b["model_p"])
        dec = american_to_decimal(int(b["odds"]))
        bp = dec - 1
        f_k = max(0.0, (p * bp - (1 - p)) / bp) if bp > 0 else 0.0
        wager = min(bankroll * KELLY_FRACTION * f_k, bankroll * MAX_STAKE_PCT)
        if wager < 1.0:
            continue
        bankroll += wager * bp if int(b["won"]) else -wager
        rows.append({"date": b["event_date"], "bankroll": bankroll})
    return pd.DataFrame(rows)


def main() -> None:
    bets = load_bets()
    curve = simulate(bets, START_BANKROLL)

    end = curve["bankroll"].iloc[-1]
    peak = curve["bankroll"].max()
    dd = ((curve["bankroll"].cummax() - curve["bankroll"]) / curve["bankroll"].cummax()).max() * 100
    pct = (end / START_BANKROLL - 1) * 100

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(curve["date"], curve["bankroll"], linewidth=1.8, color="#218838")
    ax.axhline(START_BANKROLL, color="#999", linestyle="--", linewidth=0.8, label=f"start ${START_BANKROLL:.0f}")

    ax.set_title(
        f"Moneyline model — 5yr walk-forward (shipped config: pickem on, dogs off)\n"
        f"${START_BANKROLL:.0f} → ${end:,.2f}  ({pct:+.1f}%)  •  peak ${peak:,.2f}  •  max DD {dd:.1f}%  •  n={len(bets)} bets",
        fontsize=12,
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("Bankroll ($)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=140)
    print(f"saved → {OUT_PNG}")
    print(f"bets: {len(bets)}, wins: {bets['won'].sum()} ({bets['won'].mean()*100:.1f}%)")
    print(f"final: ${end:.2f}  peak: ${peak:.2f}  max DD: {dd:.2f}%  return: {pct:+.1f}%")


if __name__ == "__main__":
    main()
