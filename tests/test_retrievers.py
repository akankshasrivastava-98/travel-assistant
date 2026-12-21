"""Tests for fusion, the per-document cap and the tokenizer. They use tiny
fake retrievers, so no model download and no Qdrant are needed."""
from travel_assistant.retrieval.retriever import DocCapRetriever, Hit, rrf, tokenize


def hit(cid, doc, score=1.0):
    return Hit(chunk_id=cid, doc_file=doc, chunk_index=0, score=score, text="")


class Fixed:
    """A fake retriever that always returns the same list."""
    name = "fixed"

    def __init__(self, hits):
        self.hits = hits

    def retrieve(self, query, k=5, operator=None, current_only=True):
        return self.hits[:k]


def test_tokenizer_keeps_hindi_words_whole():
    assert tokenize("रद्द करूँ तो रिफंड?") == ["रद्द", "करूँ", "तो", "रिफंड"]
    assert tokenize("KSRTC 72-hour") == ["ksrtc", "72", "hour"]


def test_rrf_prefers_chunks_ranked_well_in_both_lists():
    dense = [hit("a", "x"), hit("b", "x"), hit("c", "x")]
    bm25 = [hit("b", "x"), hit("d", "x"), hit("e", "x")]
    ids = [h.chunk_id for h in rrf([dense, bm25], k=5)]
    assert ids[0] == "b"             # found by both lists beats 1st in one list only
    assert ids[1] == "a"             # then the top of each single list
    assert set(ids) == {"a", "b", "c", "d", "e"}


def test_rrf_ignores_raw_score_scale():
    dense = [hit("a", "x", 0.9)]
    bm25 = [hit("b", "x", 25.0)]     # a huge BM25 score must not dominate
    fused = rrf([dense, bm25], k=2)
    assert fused[0].score == fused[1].score


def test_doc_cap_limits_chunks_per_document():
    pool = [hit("1", "a.md"), hit("2", "a.md"), hit("3", "a.md"), hit("4", "a.md"),
            hit("5", "b.md"), hit("6", "c.md")]
    top = DocCapRetriever(Fixed(pool), max_per_doc=2).retrieve("q", k=5)
    assert [h.chunk_id for h in top] == ["1", "2", "5", "6", "3"]


def test_doc_cap_keeps_order_when_nothing_to_cap():
    pool = [hit("1", "a.md"), hit("2", "b.md"), hit("3", "c.md")]
    top = DocCapRetriever(Fixed(pool), max_per_doc=2).retrieve("q", k=3)
    assert [h.chunk_id for h in top] == ["1", "2", "3"]


def test_reranker_reorders_by_cross_encoder_score():
    from travel_assistant.retrieval.retriever import RerankRetriever
    pool = [hit("1", "a.md"), hit("2", "b.md"), hit("3", "c.md")]
    # fake cross-encoder: likes chunk 3 best, then 1
    scores = {"1": 0.5, "2": 0.1, "3": 0.9}
    r = RerankRetriever(Fixed(pool), candidates=3,
                        scorer=lambda pairs: [scores[t] for _, t in pairs])
    for h in pool:
        h.text = h.chunk_id              # let the fake scorer see which chunk it is
    top = r.retrieve("q", k=2)
    assert [h.chunk_id for h in top] == ["3", "1"]
    assert top[0].score == 0.9


def test_reranker_asks_base_for_the_full_pool():
    from travel_assistant.retrieval.retriever import RerankRetriever
    pool = [hit(str(i), f"{i}.md") for i in range(30)]
    asked = {}

    class Spy(Fixed):
        def retrieve(self, query, k=5, **kw):
            asked["k"] = k
            return super().retrieve(query, k)

    RerankRetriever(Spy(pool), candidates=30, scorer=lambda p: [0] * len(p)).retrieve("q", k=5)
    assert asked["k"] == 30


def test_reranker_scores_only_its_candidates():
    """Regression test: with candidates=2 and a caller asking for 4 (as the
    cap wrapper and the eval do), only 2 pairs may reach the model."""
    from travel_assistant.retrieval.retriever import RerankRetriever
    pool = [hit(str(i), f"{i}.md") for i in range(4)]
    for h in pool:
        h.text = h.chunk_id
    seen = []

    def scorer(pairs):
        seen.extend(t for _, t in pairs)
        return [int(t) for _, t in pairs]      # higher id = better

    top = RerankRetriever(Fixed(pool), candidates=2, scorer=scorer).retrieve("q", k=4)
    assert seen == ["0", "1"]                          # only the first 2 were scored
    assert [h.chunk_id for h in top] == ["1", "0", "2", "3"]   # reranked head, then the rest


def test_default_retriever_is_the_chosen_setup():
    """Guards against the default silently drifting from what Step 4 measured."""
    from travel_assistant.retrieval.retriever import DEFAULT_RETRIEVER
    assert DEFAULT_RETRIEVER == dict(kind="vector", model="bge-m3", rerank=16, fp16=True, cap=2)