"""Retrievers: take a question, return the top chunks.

Every retriever has the same method, retrieve(query, k, operator, current_only),
and returns the same Hit objects. The eval script, and later the assistant,
can switch between them without changing anything else.

    VectorRetriever   dense search in Qdrant (embeddings)
    BM25Retriever     keyword search (exact words, rare words count more)
    HybridRetriever   both, merged with Reciprocal Rank Fusion
    DocCapRetriever   wraps any retriever: at most N chunks per document
    MMRRetriever      wraps any retriever: penalise chunks similar to ones already picked
    RerankRetriever   wraps any retriever: re-score its candidates with a cross-encoder

Build one from a short spec with build_retriever(), e.g.
    build_retriever("hybrid", cap=2)   ->  name "hybrid:bge-m3+cap2"

The assistant uses default_retriever(): the setup chosen in Step 4 on the dev
split (see evals/results/README.md for the experiments behind it).
"""
import re
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from travel_assistant.ingest.embedder import Embedder
from travel_assistant.ingest.index import collection_name, get_client, search

CANDIDATES = 30     # how many chunks the first stage hands to fusion / cap / MMR


@dataclass
class Hit:
    chunk_id: str
    doc_file: str
    chunk_index: int
    score: float
    text: str
    metadata: dict = field(default_factory=dict)


def _hit_from_payload(chunk_id, payload, score):
    return Hit(chunk_id=str(chunk_id), doc_file=payload["doc_file"],
               chunk_index=payload["chunk_index"], score=float(score),
               text=payload["text"], metadata=payload)


# ---------------------------------------------------------------- dense

class VectorRetriever:
    """Dense retrieval: embed the question, find the nearest chunks in Qdrant."""

    def __init__(self, model="bge-m3", client=None, embedder=None):
        self.name = f"vector:{model}"
        self.embedder = embedder or Embedder(model)
        self.client = client or get_client()
        self.collection = collection_name(model)

    def retrieve(self, query, k=5, operator=None, current_only=True):
        points = search(self.client, self.collection, self.embedder.embed_query(query),
                        limit=k, operator=operator, current_only=current_only)
        return [_hit_from_payload(p.id, p.payload, p.score) for p in points]


# ---------------------------------------------------------------- keyword

# \w alone splits Hindi words, because vowel signs (matras) and the virama
# are not "word characters": मिनट -> म, नट. Adding the Devanagari block keeps them whole.
_TOKEN = re.compile(r"[\w\u0900-\u097F]+")


def tokenize(text):
    return _TOKEN.findall(text.lower())


class BM25Retriever:
    """Keyword search over the same chunks that are in Qdrant.

    The corpus is read from the Qdrant collection, so BM25 and vector search
    always see exactly the same chunks. 401 chunks fit easily in memory;
    building the index takes well under a second.
    """

    def __init__(self, model="bge-m3", client=None):
        from rank_bm25 import BM25Okapi

        self.name = "bm25"
        client = client or get_client()
        self.points, offset = [], None
        while True:
            batch, offset = client.scroll(collection_name(model), limit=256, offset=offset,
                                          with_payload=True, with_vectors=False)
            self.points += batch
            if offset is None:
                break
        self.points.sort(key=lambda p: (p.payload["doc_file"], p.payload["chunk_index"]))
        self.bm25 = BM25Okapi([tokenize(p.payload["text"]) for p in self.points])

    def retrieve(self, query, k=5, operator=None, current_only=True):
        scores = self.bm25.get_scores(tokenize(query))
        ranked = []
        for i in np.argsort(-scores):
            p = self.points[i]
            if scores[i] <= 0:
                break                          # no query word in this chunk (or the rest)
            if current_only and not p.payload["is_current"]:
                continue
            if operator and p.payload["operator"] != operator:
                continue
            ranked.append(_hit_from_payload(p.id, p.payload, scores[i]))
            if len(ranked) == k:
                break
        return ranked


# ---------------------------------------------------------------- fusion

def rrf(rankings, k, c=60):
    """Reciprocal Rank Fusion: score = sum over lists of 1 / (c + rank).
    Uses only ranks, so it does not matter that cosine (0..1) and BM25 (0..25)
    are on different scales. c=60 is the value from the original paper."""
    scores, hits = {}, {}
    for ranking in rankings:
        for rank, h in enumerate(ranking, 1):
            scores[h.chunk_id] = scores.get(h.chunk_id, 0.0) + 1 / (c + rank)
            hits.setdefault(h.chunk_id, h)
    best = sorted(scores, key=scores.get, reverse=True)[:k]
    return [Hit(**{**hits[i].__dict__, "score": scores[i]}) for i in best]


class HybridRetriever:
    def __init__(self, vector, bm25, candidates=CANDIDATES):
        self.vector, self.bm25, self.candidates = vector, bm25, candidates
        self.name = f"hybrid:{vector.name.split(':', 1)[1]}"

    def retrieve(self, query, k=5, operator=None, current_only=True):
        args = dict(k=self.candidates, operator=operator, current_only=current_only)
        return rrf([self.vector.retrieve(query, **args), self.bm25.retrieve(query, **args)], k)


# ---------------------------------------------------------------- diversity

class DocCapRetriever:
    """At most `max_per_doc` chunks from the same file in the final top k.

    Fixes the failure seen in 4A: one document filling 3-4 of the 5 places
    and pushing out the second document a comparison question needs.
    The order of the base retriever is kept; extra chunks of a full document
    are skipped, not deleted, so they come back if there is still room."""

    def __init__(self, base, max_per_doc=2, candidates=CANDIDATES):
        self.base, self.max_per_doc, self.candidates = base, max_per_doc, candidates
        self.name = f"{base.name}+cap{max_per_doc}"

    def retrieve(self, query, k=5, operator=None, current_only=True):
        pool = self.base.retrieve(query, k=self.candidates, operator=operator,
                                  current_only=current_only)
        picked, skipped, per_doc = [], [], {}
        for h in pool:
            if per_doc.get(h.doc_file, 0) < self.max_per_doc:
                picked.append(h)
                per_doc[h.doc_file] = per_doc.get(h.doc_file, 0) + 1
            else:
                skipped.append(h)
        return (picked + skipped)[:k]


class MMRRetriever:
    """Maximal Marginal Relevance over the base retriever's candidates.

    Picks one chunk at a time, maximising
        lam * sim(query, chunk) - (1 - lam) * max sim(chunk, already picked)
    Similarities are cosines between the stored chunk vectors (normalised,
    so a dot product). lam=1 is plain relevance order."""

    def __init__(self, base, vector, lam=0.7, candidates=CANDIDATES):
        self.base, self.vector, self.lam, self.candidates = base, vector, lam, candidates
        self.name = f"{base.name}+mmr{lam}"

    def retrieve(self, query, k=5, operator=None, current_only=True):
        pool = self.base.retrieve(query, k=self.candidates, operator=operator,
                                  current_only=current_only)
        if not pool:
            return []
        stored = self.vector.client.retrieve(self.vector.collection,
                                             ids=[h.chunk_id for h in pool], with_vectors=True)
        vec = {str(p.id): np.array(p.vector) for p in stored}
        q = np.array(self.vector.embedder.embed_query(query))
        rel = {h.chunk_id: float(vec[h.chunk_id] @ q) for h in pool}

        picked, remaining = [], list(pool)
        while remaining and len(picked) < k:
            def mmr(h):
                redundancy = max((float(vec[h.chunk_id] @ vec[p.chunk_id]) for p in picked),
                                 default=0.0)
                return self.lam * rel[h.chunk_id] - (1 - self.lam) * redundancy
            best = max(remaining, key=mmr)
            picked.append(best)
            remaining.remove(best)
        return picked


# ---------------------------------------------------------------- reranking

RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"     # multilingual, like bge-m3


class RerankRetriever:
    """Two-stage retrieval: the base retriever finds `candidates` chunks
    (recall), a cross-encoder reads question + chunk TOGETHER and re-scores
    them (precision). Only the order changes; nothing outside the candidate
    pool can be found, so the pool must already contain the right chunks.

    `scorer` can be passed in for tests: a function (list of (query, text)
    pairs) -> list of scores. By default the cross-encoder model is loaded."""

    def __init__(self, base, candidates=CANDIDATES, model_id=RERANKER_MODEL, scorer=None,
                 batch_size=16, fp16=False):
        self.base, self.candidates, self.model_id = base, candidates, model_id
        self._scorer = scorer
        self.batch_size, self.fp16 = batch_size, fp16
        # speed settings go into the name, so each variant gets its own results file
        extra = (f"b{batch_size}" if batch_size != 16 else "") + ("fp16" if fp16 else "")
        self.name = f"{base.name}+rerank{candidates}{'_' + extra if extra else ''}"

    @cached_property
    def scorer(self):
        if self._scorer:
            return self._scorer
        import torch
        from sentence_transformers import CrossEncoder

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        model = CrossEncoder(self.model_id, max_length=512, device=device)
        if self.fp16:
            # half precision: half the memory traffic, usually much faster on a GPU.
            # Scores shift very slightly; the eval tells us if the ranking changes.
            model.half()
        return lambda pairs: model.predict(pairs, batch_size=self.batch_size,
                                           show_progress_bar=False)

    def retrieve(self, query, k=5, operator=None, current_only=True):
        # Rerank ONLY the first `candidates` chunks. If the caller asks for more
        # (the eval asks for 30 to measure recall@30; the cap wrapper asks for 30
        # to have spare chunks), the rest follow in their original order, unscored.
        pool = self.base.retrieve(query, k=max(k, self.candidates), operator=operator,
                                  current_only=current_only)
        head, tail = pool[:self.candidates], pool[self.candidates:]
        if not head:
            return []
        scores = self.scorer([(query, h.text) for h in head])
        ranked = sorted(zip(scores, head), key=lambda sh: float(sh[0]), reverse=True)
        reranked = [Hit(**{**h.__dict__, "score": float(s)}) for s, h in ranked]
        return (reranked + tail)[:k]


# ---------------------------------------------------------------- factory

def build_retriever(kind="vector", model="bge-m3", cap=None, mmr=None, rerank=None,
                    rerank_batch=16, fp16=False):
    """kind: vector | bm25 | hybrid; then optionally a reranker over `rerank`
    candidates, then a per-document cap or MMR on top."""
    vector = VectorRetriever(model) if kind in ("vector", "hybrid") or mmr else None
    if kind == "vector":
        r = vector
    elif kind == "bm25":
        r = BM25Retriever(model, client=vector.client if vector else None)
    elif kind == "hybrid":
        r = HybridRetriever(vector, BM25Retriever(model, client=vector.client))
    else:
        raise ValueError(f"unknown retriever {kind!r}")
    if rerank:
        r = RerankRetriever(r, candidates=rerank, batch_size=rerank_batch, fp16=fp16)
    if cap and mmr:
        raise ValueError("use either cap or mmr, not both")
    if cap:
        r = DocCapRetriever(r, max_per_doc=cap)
    if mmr:
        r = MMRRetriever(r, vector, lam=mmr)
    return r


# ---------------------------------------------------------------- the chosen setup

# Chosen on the dev split in Step 4 (experiment #16 in evals/results/README.md):
#   bge-m3 vector search -> top 16 -> bge-reranker-v2-m3 (fp16) -> max 2 per document
# Change it only together with a new eval run and a new row in the experiment log.
DEFAULT_RETRIEVER = dict(kind="vector", model="bge-m3", rerank=16, fp16=True, cap=2)


def default_retriever():
    return build_retriever(**DEFAULT_RETRIEVER)