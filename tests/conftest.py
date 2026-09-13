"""Shared pytest configuration.

The suite is split into two tiers:

* **Pure-logic tests**: Kelly sizing, favorite/underdog orientation maths,
  feature arithmetic, calibration. These build their fixtures in memory and run
  anywhere, including a fresh clone with no data.
* **Database-backed tests**: marked ``@pytest.mark.requires_db``. These read
  the seeded SQLite snapshot at ``config.DB_PATH``, a generated artifact that is
  deliberately not committed (see ``.gitignore``). Build it with
  ``python -m database.seed``.

Without this split a fresh clone fails ~28 tests with
``sqlite3.OperationalError: no such table``, which says nothing about the code.
They are skipped with an actionable reason instead.
"""

import os
import sqlite3

import pytest

import config as project_config

# Any one of these missing means the snapshot is not usable.
_CORE_TABLES = ("fights", "fighters", "events")


def _database_is_seeded() -> bool:
    """True only if the snapshot exists *and* carries the core schema.

    SQLite creates an empty file on first connect, so an existence check alone
    reports a freshly-created 0-row database as usable.
    """
    if not os.path.exists(project_config.DB_PATH):
        return False
    try:
        with sqlite3.connect(f"file:{project_config.DB_PATH}?mode=ro", uri=True) as conn:
            present = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
    except sqlite3.Error:
        return False
    return set(_CORE_TABLES).issubset(present)


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "requires_db: needs a seeded data/ufc.db (build with `python -m database.seed`)",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Skip database-backed tests when no seeded snapshot is present."""
    if _database_is_seeded():
        return

    skip_no_db = pytest.mark.skip(
        reason=(
            "no seeded database at data/ufc.db, "
            "build it with `python -m database.seed`"
        )
    )
    for item in items:
        if "requires_db" in item.keywords:
            item.add_marker(skip_no_db)
