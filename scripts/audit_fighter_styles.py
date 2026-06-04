"""Diagnostic audit of the fighter_styles table.

Read-only — no inserts, no recomputes. Just measures what's there.
"""

from datetime import date, timedelta
import statistics

from database.db import get_connection


def section(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def main():
    conn = get_connection()
    today = date.today().isoformat()
    one_year_ago = (date.today() - timedelta(days=365)).isoformat()

    # ------------------------------------------------------------------
    section("1. TABLE CHARACTERIZATION")
    # ------------------------------------------------------------------
    n_rows = conn.execute("SELECT COUNT(*) FROM fighter_styles").fetchone()[0]
    n_fighters = conn.execute(
        "SELECT COUNT(DISTINCT fighter_id) FROM fighter_styles"
    ).fetchone()[0]
    n_dates = conn.execute(
        "SELECT COUNT(DISTINCT as_of_date) FROM fighter_styles"
    ).fetchone()[0]
    print(f"  rows total:                {n_rows}")
    print(f"  distinct fighter_ids:      {n_fighters}")
    print(f"  distinct as_of_date values:{n_dates}")
    print(f"  rows-per-fighter avg:      "
          f"{(n_rows / n_fighters) if n_fighters else 0:.2f}  "
          f"(snapshot if ≈1, time-series if >1)")

    # Date distribution
    dates = [
        r[0] for r in conn.execute(
            "SELECT as_of_date FROM fighter_styles WHERE as_of_date IS NOT NULL"
        ).fetchall()
    ]
    if dates:
        dates_sorted = sorted(dates)
        print(f"\n  as_of_date distribution:")
        print(f"    min       : {dates_sorted[0]}")
        print(f"    max       : {dates_sorted[-1]}")
        print(f"    median    : {dates_sorted[len(dates_sorted) // 2]}")
        # Per-bucket counts
        from collections import Counter
        buckets = Counter(d[:7] for d in dates)
        print(f"\n  rows per as_of_date month (top 10):")
        for k, v in sorted(buckets.items(), key=lambda x: -x[1])[:10]:
            print(f"    {k}  {v}")

    # Distinct as_of_date values
    distinct_dates = sorted(
        r[0] for r in conn.execute(
            "SELECT DISTINCT as_of_date FROM fighter_styles"
        ).fetchall()
    )
    print(f"\n  all distinct as_of_date values:")
    for d in distinct_dates:
        cnt = sum(1 for x in dates if x == d)
        print(f"    {d}  ({cnt} rows)")

    # Schema
    print(f"\n  schema:")
    for r in conn.execute("PRAGMA table_info(fighter_styles)").fetchall():
        print(f"    col {r[0]}: {r[1]:20s} {r[2]:10s} "
              f"notnull={r[3]} pk={r[5]}")

    # ------------------------------------------------------------------
    section("2. POPULATION PIPELINE")
    # ------------------------------------------------------------------
    print("  cluster_fighters() defined in: styles/cluster.py:117")
    print("  searching for callers...")
    import subprocess
    res = subprocess.run(
        ["grep", "-rn", "cluster_fighters", "/Users/vincentonggoputra/Desktop/UFC/",
         "--include=*.py"],
        capture_output=True, text=True,
    )
    callers = [
        line for line in res.stdout.splitlines()
        if "__pycache__" not in line and "def cluster_fighters" not in line
    ]
    if not callers:
        print("    NO CALLERS FOUND. The function is dead code from the production")
        print("    pipeline standpoint — no script, scheduler, or hook invokes it.")
    else:
        for c in callers:
            print(f"    {c}")

    # Check refresh.py for any styles reference
    res = subprocess.run(
        ["grep", "-n", "styles\\|cluster",
         "/Users/vincentonggoputra/Desktop/UFC/scripts/refresh.py"],
        capture_output=True, text=True,
    )
    print(f"\n  refresh.py references to styles/cluster:")
    print(f"    {res.stdout.strip() or '(none — refresh pipeline does not invoke clustering)'}")

    # File mtime of cluster.py
    import os
    mt = os.path.getmtime("/Users/vincentonggoputra/Desktop/UFC/styles/cluster.py")
    from datetime import datetime
    print(f"\n  styles/cluster.py mtime: {datetime.fromtimestamp(mt).isoformat()}")
    db_mt = os.path.getmtime("/Users/vincentonggoputra/Desktop/UFC/data/ufc.db")
    print(f"  data/ufc.db mtime:       {datetime.fromtimestamp(db_mt).isoformat()}")

    # ------------------------------------------------------------------
    section("3. 12-MONTH COVERAGE — ALL FIGHTS")
    # ------------------------------------------------------------------
    fights_window = conn.execute(
        """SELECT fight_id, fighter1_id, fighter2_id, event_date,
                  is_main_event, card_position
           FROM fights
           WHERE event_date >= ? AND event_date <= ?
             AND COALESCE(method,'') NOT IN ('Overturned','CNC','DQ','NC')""",
        (one_year_ago, today),
    ).fetchall()
    print(f"  total fights in window [{one_year_ago} .. {today}]: {len(fights_window)}")

    # For coverage, use the same logic as predict.score_card._lookup_cluster:
    # most recent fighter_styles row where as_of_date <= event_date.
    def has_cluster(fighter_id, event_date):
        row = conn.execute(
            """SELECT cluster_id FROM fighter_styles
               WHERE fighter_id = ? AND as_of_date <= ?
               ORDER BY as_of_date DESC LIMIT 1""",
            (fighter_id, event_date),
        ).fetchone()
        return row is not None and row["cluster_id"] is not None

    both, one, none = 0, 0, 0
    missing_fighters = []  # (fighter_id, event_date)
    for f in fights_window:
        a = has_cluster(f["fighter1_id"], f["event_date"])
        b = has_cluster(f["fighter2_id"], f["event_date"])
        if a and b:
            both += 1
        elif a or b:
            one += 1
            missing_fighters.append(
                (f["fighter1_id"] if not a else f["fighter2_id"], f["event_date"])
            )
        else:
            none += 1
            missing_fighters.append((f["fighter1_id"], f["event_date"]))
            missing_fighters.append((f["fighter2_id"], f["event_date"]))

    n = len(fights_window) or 1
    print(f"  both clustered:    {both:5d} ({100*both/n:5.1f}%)")
    print(f"  exactly one miss:  {one:5d} ({100*one/n:5.1f}%)")
    print(f"  both missing:      {none:5d} ({100*none/n:5.1f}%)")

    # Are missing fighters debutants or established?
    print(f"\n  Total unique missing-fighter / event-date pairs: {len(missing_fighters)}")
    debutant = 0
    established = 0
    estab_examples = []
    seen = set()
    for fid, dt in missing_fighters:
        key = (fid, dt)
        if key in seen:
            continue
        seen.add(key)
        prior = conn.execute(
            """SELECT COUNT(*) FROM fights f
               JOIN fight_stats fs ON fs.fight_id = f.fight_id
               WHERE fs.fighter_id = ? AND f.event_date < ?""",
            (fid, dt),
        ).fetchone()[0]
        if prior <= 2:  # cluster needs ≥3 prior fights to compute style vector
            debutant += 1
        else:
            established += 1
            if len(estab_examples) < 12:
                name = conn.execute(
                    "SELECT name FROM fighters WHERE fighter_id = ?", (fid,)
                ).fetchone()
                estab_examples.append(
                    (name["name"] if name else fid, prior, dt)
                )

    print(f"  ≤2 prior fights (genuinely can't cluster): {debutant}")
    print(f"  ≥3 prior fights (SHOULD have a cluster):    {established}")
    print(f"\n  Established-but-missing examples (name, prior_ufc_fights, fight_date):")
    for n_, p, d in estab_examples:
        print(f"    {n_:30s} prior={p:3d}  fight_date={d}")

    # ------------------------------------------------------------------
    section("4. 12-MONTH COVERAGE — MAIN EVENT / CO-MAIN ONLY")
    # ------------------------------------------------------------------
    # Determine main / co-main per event (top 2 card_position per event_id)
    main_fights = conn.execute(
        """SELECT fight_id, fighter1_id, fighter2_id, event_date,
                  is_main_event, card_position
           FROM fights
           WHERE event_date >= ? AND event_date <= ?
             AND COALESCE(method,'') NOT IN ('Overturned','CNC','DQ','NC')
             AND (is_main_event = 1 OR card_position <= 2)""",
        (one_year_ago, today),
    ).fetchall()
    print(f"  main + co-main fights in window: {len(main_fights)}")
    both, one, none = 0, 0, 0
    miss_pairs = []
    for f in main_fights:
        a = has_cluster(f["fighter1_id"], f["event_date"])
        b = has_cluster(f["fighter2_id"], f["event_date"])
        if a and b:
            both += 1
        elif a or b:
            one += 1
        else:
            none += 1
            n1 = conn.execute(
                "SELECT name FROM fighters WHERE fighter_id = ?",
                (f["fighter1_id"],),
            ).fetchone()
            n2 = conn.execute(
                "SELECT name FROM fighters WHERE fighter_id = ?",
                (f["fighter2_id"],),
            ).fetchone()
            miss_pairs.append((
                n1["name"] if n1 else f["fighter1_id"],
                n2["name"] if n2 else f["fighter2_id"],
                f["event_date"],
            ))

    n = len(main_fights) or 1
    print(f"  both clustered:    {both:5d} ({100*both/n:5.1f}%)")
    print(f"  exactly one miss:  {one:5d} ({100*one/n:5.1f}%)")
    print(f"  both missing:      {none:5d} ({100*none/n:5.1f}%)")
    if miss_pairs:
        print(f"\n  Main/co-main fights where BOTH fighters have no cluster (sample 12):")
        for a, b, d in miss_pairs[:12]:
            print(f"    {d}  {a}  vs  {b}")

    # ------------------------------------------------------------------
    section("5. UPCOMING CARD CHECK")
    # ------------------------------------------------------------------
    # The fight isn't in fights table for upcoming. Use upcoming_card.json
    # / tonight_card.json instead.
    import json
    for path in (
        "/Users/vincentonggoputra/Desktop/UFC/data/tonight_card.json",
        "/Users/vincentonggoputra/Desktop/UFC/data/upcoming_card.json",
    ):
        try:
            with open(path) as f:
                card = json.load(f)
        except FileNotFoundError:
            continue
        print(f"\n  Card: {card.get('event_name')}  ({path})")
        for fight in card.get("fights", []):
            for fname in (fight["fighter1"], fight["fighter2"]):
                row = conn.execute(
                    "SELECT fighter_id FROM fighters WHERE LOWER(name) = LOWER(?)",
                    (fname,),
                ).fetchone()
                if not row:
                    print(f"    ?? unknown fighter:    {fname}")
                    continue
                fid = row["fighter_id"]
                cl = conn.execute(
                    """SELECT cluster_id, cluster_label, as_of_date
                       FROM fighter_styles WHERE fighter_id = ?
                       ORDER BY as_of_date DESC LIMIT 1""",
                    (fid,),
                ).fetchone()
                prior = conn.execute(
                    """SELECT COUNT(*) FROM fight_stats fs
                       JOIN fights f ON fs.fight_id = f.fight_id
                       WHERE fs.fighter_id = ? AND f.event_date < ?""",
                    (fid, today),
                ).fetchone()[0]
                if cl is None:
                    flag = "MISSING" if prior >= 3 else "ok-debutant"
                    print(f"    [{flag:13s}] {fname:30s}  prior_fights={prior}")
                else:
                    print(f"    [cluster {cl['cluster_id']:>2d} {cl['cluster_label']:20s}]"
                          f" {fname:30s}  prior_fights={prior}  "
                          f"as_of={cl['as_of_date']}")

    conn.close()


if __name__ == "__main__":
    main()
