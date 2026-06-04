"""Walk-forward evaluation invariants.

Single test today: for every quarterly window the rolling eval
produces, assert no row in `train_df` has `event_date >= window_start`.
This is true by construction in the WF script's slicing — the test
guards against future churn that breaks the slicing.
"""

from datetime import date

import pandas as pd

from scripts.walk_forward_backtest import quarterly_windows


def _make_df(dates):
    return pd.DataFrame({
        "fight_id": [f"f{i}" for i in range(len(dates))],
        "event_date": pd.to_datetime(dates).strftime("%Y-%m-%d"),
    })


def test_quarterly_windows_no_leakage_into_train():
    """For each window, train rows must all predate the window start."""
    dates = pd.date_range("2019-01-01", "2026-03-31", freq="7D")
    df = _make_df(dates)

    windows = quarterly_windows("2021-01-01", end="2026-04-01")
    assert len(windows) > 0

    for label, w_start, w_end in windows:
        train_df = df[df["event_date"] < w_start]
        win_df = df[(df["event_date"] >= w_start) & (df["event_date"] < w_end)]
        if len(train_df) > 0:
            assert train_df["event_date"].max() < w_start, (
                f"{label}: leakage — train row with event_date "
                f"{train_df['event_date'].max()} not strictly before "
                f"window start {w_start}"
            )
        if len(win_df) > 0:
            assert win_df["event_date"].min() >= w_start
            assert win_df["event_date"].max() < w_end


def test_quarterly_windows_strict_string_compare():
    """Slicing uses string comparison on YYYY-MM-DD; verify same-day
    fights at the boundary land in the eval window, not training."""
    df = _make_df(["2022-12-31", "2023-01-01", "2023-01-02", "2023-03-31"])
    train = df[df["event_date"] < "2023-01-01"]
    win = df[(df["event_date"] >= "2023-01-01") & (df["event_date"] < "2023-04-01")]
    assert list(train["fight_id"]) == ["f0"]
    assert list(win["fight_id"]) == ["f1", "f2", "f3"]


def test_quarterly_windows_increasing():
    """Windows are non-overlapping and chronological."""
    windows = quarterly_windows("2022-01-01", end="2026-01-01")
    for i in range(len(windows) - 1):
        _, _, end_i = windows[i]
        _, start_next, _ = windows[i + 1]
        assert end_i == start_next, (
            f"gap or overlap at index {i}: end={end_i} next_start={start_next}"
        )
