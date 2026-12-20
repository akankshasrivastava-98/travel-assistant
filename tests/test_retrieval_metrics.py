from travel_assistant.evals.retrieval_metrics import hit_at_k, recall_at_k, reciprocal_rank

RETRIEVED = ["a.md", "b.md", "a.md", "c.md", "d.md"]


def test_hit_at_k():
    assert hit_at_k(RETRIEVED, ["c.md"], 5) == 1
    assert hit_at_k(RETRIEVED, ["c.md"], 3) == 0


def test_recall_counts_documents_not_chunks():
    # a.md appears twice but is one document; only 1 of the 2 relevant docs found
    assert recall_at_k(RETRIEVED, ["a.md", "z.md"], 5) == 0.5
    assert recall_at_k(RETRIEVED, ["a.md", "c.md"], 5) == 1.0
    assert recall_at_k(RETRIEVED, [], 5) is None


def test_reciprocal_rank():
    assert reciprocal_rank(RETRIEVED, ["b.md"]) == 0.5
    assert reciprocal_rank(RETRIEVED, ["a.md", "b.md"]) == 1.0
    assert reciprocal_rank(RETRIEVED, ["z.md"]) == 0.0


def test_translations_count_as_one_document():
    en, hi = "public/upsrtc_cancellation_en.md", "public/upsrtc_cancellation_hi.md"
    # finding only the Hindi page is enough for a question listing both
    assert recall_at_k(["x.md", hi], [en, hi], 5) == 1.0
    assert reciprocal_rank(["x.md", hi], [en, hi]) == 0.5
    # but two different documents are still both needed
    assert recall_at_k(["a.md"], ["a.md", "b_en.md"], 5) == 0.5