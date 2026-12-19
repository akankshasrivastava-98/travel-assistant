"""Try a question against the index.

    python scripts/search.py "KSRTC cancel 72 hours before"
    python scripts/search.py "refund kitna milega" --operator UPSRTC
    python scripts/search.py "Neelkamal 30 hours" --all-versions
    python scripts/search.py "..." --model e5-small -k 10
"""
import argparse

from travel_assistant.ingest.embedder import MODELS, Embedder
from travel_assistant.ingest.index import collection_name, get_client, search

ap = argparse.ArgumentParser()
ap.add_argument("query")
ap.add_argument("--model", default="bge-m3", choices=list(MODELS))
ap.add_argument("-k", type=int, default=5)
ap.add_argument("--operator")
ap.add_argument("--all-versions", action="store_true",
                help="also return chunks from old policy versions")
args = ap.parse_args()

embedder = Embedder(args.model)
hits = search(get_client(), collection_name(args.model), embedder.embed_query(args.query),
              limit=args.k, operator=args.operator, current_only=not args.all_versions)

for rank, h in enumerate(hits, 1):
    p = h.payload
    body = p["text"].split("\n\n", 1)[-1].replace("\n", " ")
    print(f"{rank}. {h.score:.3f}  {p['doc_file']} #{p['chunk_index']}  ({p['kind']}, {p['language']})")
    print(f"   {p['heading_path']}")
    print(f"   {body[:180]}{'...' if len(body) > 180 else ''}\n")