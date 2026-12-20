"""Retrieval metrics. Pure functions, no I/O, so they are easy to test.

`retrieved` is the list of doc files of the top-k chunks, in rank order
(the same file can appear more than once). `relevant` is the question's
source_files. We judge at document level: a chunk counts as relevant if it
comes from one of the source files.

Translations of the same page (upsrtc_cancellation_en.md / _hi.md) count as
ONE document: either language answers the question, so finding one of them
is enough.
"""
import re

_LANG_SUFFIX = re.compile(r"_(en|hi)(?=\.md$)")


def doc_group(path):
    """'public/upsrtc_cancellation_hi.md' -> 'public/upsrtc_cancellation.md'"""
    return _LANG_SUFFIX.sub("", path)


def _groups(paths):
    return [doc_group(p) for p in paths]


def hit_at_k(retrieved, relevant, k):
    """1 if at least one relevant document is in the top k, else 0."""
    rel = set(_groups(relevant))
    return int(any(d in rel for d in _groups(retrieved[:k])))


def recall_at_k(retrieved, relevant, k):
    """Share of the relevant documents that appear in the top k.
    Matters for questions that need two sources (comparison, conflict)."""
    if not relevant:
        return None
    rel = set(_groups(relevant))
    return len(set(_groups(retrieved[:k])) & rel) / len(rel)


def reciprocal_rank(retrieved, relevant):
    """1/rank of the first relevant document; 0 if none was retrieved.
    Rewards putting the right chunk at rank 1, not just somewhere in the list."""
    rel = set(_groups(relevant))
    for rank, d in enumerate(_groups(retrieved), 1):
        if d in rel:
            return 1 / rank
    return 0.0


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else float("nan")