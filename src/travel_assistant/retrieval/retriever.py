"""Retrievers: take a question, return the top chunks.

Every retriever has the same method, retrieve(query, k, operator, current_only),
and returns the same Hit objects. That way the eval script, and later the
assistant, can switch between vector, keyword (BM25) and hybrid search
without changing anything else.
"""
from dataclasses import dataclass, field

from travel_assistant.ingest.embedder import Embedder
from travel_assistant.ingest.index import collection_name, get_client, search


@dataclass
class Hit:
    chunk_id: str
    doc_file: str
    chunk_index: int
    score: float
    text: str
    metadata: dict = field(default_factory=dict)


class VectorRetriever:
    """Dense retrieval: embed the question, find the nearest chunks in Qdrant."""

    def __init__(self, model="bge-m3", client=None):
        self.name = f"vector:{model}"
        self.embedder = Embedder(model)
        self.client = client or get_client()
        self.collection = collection_name(model)

    def retrieve(self, query, k=5, operator=None, current_only=True):
        points = search(self.client, self.collection, self.embedder.embed_query(query),
                        limit=k, operator=operator, current_only=current_only)
        return [
            Hit(chunk_id=str(p.id), doc_file=p.payload["doc_file"],
                chunk_index=p.payload["chunk_index"], score=p.score,
                text=p.payload["text"], metadata=p.payload)
            for p in points
        ]