"""Chunk all documents, embed them and load them into Qdrant.

    python scripts/build_index.py                     # bge-m3 (default)
    python scripts/build_index.py --model e5-small    # the small comparison model
    python scripts/build_index.py --recreate          # drop the collection first
"""
import argparse
import time
from pathlib import Path

from travel_assistant.ingest.chunker import chunk_all
from travel_assistant.ingest.embedder import MODELS, Embedder
from travel_assistant.ingest.index import (collection_name, delete_stale, ensure_collection,
                                           get_client, upsert_chunks)

DATA = Path(__file__).parent.parent / "data"

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="bge-m3", choices=list(MODELS))
ap.add_argument("--recreate", action="store_true")
args = ap.parse_args()

chunks = chunk_all(DATA)
print(f"{len(chunks)} chunks from {len({c.metadata['doc_file'] for c in chunks})} documents")

embedder = Embedder(args.model)
t0 = time.time()
print(f"loading {embedder.model_id} (first run downloads it) ...")
dim = embedder.dim
print(f"embedding with {embedder.model_id} ({dim} dimensions) on {embedder.model.device} ...")
vectors = embedder.embed_documents([c.text for c in chunks])
print(f"embedded in {time.time() - t0:.0f}s")

client = get_client()
name = collection_name(args.model)
ensure_collection(client, name, dim, recreate=args.recreate)
upsert_chunks(client, name, chunks, vectors)
removed = delete_stale(client, name, [c.id for c in chunks])

count = client.count(name).count
print(f"collection '{name}': {count} points ({removed} stale removed)")
assert count == len(chunks), "point count should equal chunk count"