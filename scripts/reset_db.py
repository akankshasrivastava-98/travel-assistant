from pathlib import Path
import psycopg
from travel_assistant.config import settings

SCHEMA = Path(__file__).parent.parent / "src/travel_assistant/db/schema.sql"

with psycopg.connect(settings.database_url) as conn:
    conn.execute(SCHEMA.read_text())
    tables = conn.execute(
        "SELECT table_name FROM information_schema.tables "
        "WHERE table_schema = 'public' ORDER BY table_name"
    ).fetchall()
    print("Tables:", [t[0] for t in tables])