"""Rebuild the database from scratch: schema + generated data.

    python scripts/build_db.py                  # defaults: seed 42, 30 days from 2027-01-01
    python scripts/build_db.py --start 2027-02-01 --days 14
"""
import argparse
from datetime import date
from pathlib import Path

import psycopg

from travel_assistant.config import settings
from travel_assistant.db.generate import TABLE_ORDER, generate, load

SCHEMA = Path(__file__).parent.parent / "src/travel_assistant/db/schema.sql"

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--start", type=date.fromisoformat, default=date(2027, 1, 1))
parser.add_argument("--days", type=int, default=30)
args = parser.parse_args()

data = generate(seed=args.seed, start=args.start, days=args.days)

with psycopg.connect(settings.database_url) as conn:
    conn.execute(SCHEMA.read_text())
    load(conn, data)

    for table in TABLE_ORDER:
        n = conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        print(f"{table:<20}{n:>8}")

    # fingerprint: identical on every run with the same arguments
    fp = conn.execute("""
        SELECT md5(string_agg(s.id || s.status || t.base_fare, ',' ORDER BY s.id))
        FROM seats s JOIN trips t ON t.id = s.trip_id
    """).fetchone()[0]
    print("fingerprint:", fp[:12])