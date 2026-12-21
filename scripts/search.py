"""Try a question against the index, using the same retriever as the assistant.

    python scripts/search.py "KSRTC cancel 72 hours before"
    python scripts/search.py "refund kitna milega" --operator UPSRTC
    python scripts/search.py "Neelkamal 30 hours" --all-versions
    python scripts/search.py "..." --plain -k 10      # vector search only, no reranker

By default this is the setup chosen in Step 4 (vector top 16 -> reranker -> max
2 chunks per document). Scores are then reranker scores (0..1): high means the
reranker thinks the chunk answers the question. With --plain they are cosine
similarities, which are only meaningful as a ranking.
"""
import argparse
import time

from travel_assistant.ingest.embedder import MODELS
from travel_assistant.retrieval.retriever import VectorRetriever, default_retriever

ap = argparse.ArgumentParser()
ap.add_argument("query")
ap.add_argument("-k", type=int, default=5)
ap.add_argument("--operator")
ap.add_argument("--all-versions", action="store_true",
                help="also return chunks from old policy versions")
ap.add_argument("--plain", action="store_true", help="vector search only (no reranker, no cap)")
ap.add_argument("--model", default="bge-m3", choices=list(MODELS), help="with --plain")
args = ap.parse_args()

retriever = VectorRetriever(args.model) if args.plain else default_retriever()
retriever.retrieve("warm-up", k=1)                 # load the models before timing
t0 = time.perf_counter()
hits = retriever.retrieve(args.query, k=args.k, operator=args.operator,
                          current_only=not args.all_versions)
ms = (time.perf_counter() - t0) * 1000

print(f"{retriever.name}   {ms:.0f} ms\n")
for rank, h in enumerate(hits, 1):
    p = h.metadata
    body = h.text.split("\n\n", 1)[-1].replace("\n", " ")
    print(f"{rank}. {h.score:.3f}  {h.doc_file} #{h.chunk_index}  ({p['kind']}, {p['language']})")
    print(f"   {p['heading_path']}")
    print(f"   {body[:180]}{'...' if len(body) > 180 else ''}\n")