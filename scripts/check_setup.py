import psycopg
from qdrant_client import QdrantClient
from travel_assistant.config import settings

with psycopg.connect(settings.database_url) as conn:
    print("Postgres:", conn.execute("SELECT version()").fetchone()[0][:30])

qc = QdrantClient(url=settings.qdrant_url)
print("Qdrant collections:", qc.get_collections().collections)

print("LLM key set:", bool(settings.llm_api_key))