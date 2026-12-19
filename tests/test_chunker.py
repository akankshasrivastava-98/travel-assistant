"""Run with: pytest tests/test_chunker.py"""
from pathlib import Path

from travel_assistant.ingest.chunker import MAX_CHARS, SEPARATOR_ROW, chunk_all, chunk_document

DATA = Path(__file__).parent.parent / "data"


def test_ids_are_stable_and_unique():
    a, b = chunk_all(DATA), chunk_all(DATA)
    assert [c.id for c in a] == [c.id for c in b]          # same input -> same ids
    assert len({c.id for c in a}) == len(a)


def test_no_chunk_is_oversized():
    for c in chunk_all(DATA):
        assert c.metadata["n_chars"] <= MAX_CHARS * 1.2, c.metadata


def test_split_tables_repeat_their_header():
    for c in chunk_all(DATA):
        if c.metadata["kind"] == "table_part":
            body = c.text.split("\n\n", 1)[1].splitlines()
            if len(body) > 1 and SEPARATOR_ROW.match(body[1]):
                assert body[0].startswith("|")              # header row first


def test_table_rows_are_never_cut(tmp_path):
    rows = "\n".join(f"| row {i} | " + "x" * 120 + " |" for i in range(20))
    doc = tmp_path / "t.md"
    doc.write_text("---\noperator: Test\n---\n# T\n\n| A | B |\n|---|---|\n" + rows)
    for c in chunk_document(doc, "t.md"):
        for line in c.text.split("\n\n", 1)[1].splitlines():
            assert line.startswith("|") and line.endswith("|")   # whole rows only


def test_old_policy_versions_are_not_current():
    chunks = chunk_all(DATA)
    v1 = [c for c in chunks if c.metadata["doc_file"] == "policies/neelkamal-roadways_v1.md"]
    v2 = [c for c in chunks if c.metadata["doc_file"] == "policies/neelkamal-roadways_v2.md"]
    assert v1 and not any(c.metadata["is_current"] for c in v1)
    assert v2 and all(c.metadata["is_current"] for c in v2)


def test_every_chunk_starts_with_its_heading_path():
    for c in chunk_all(DATA):
        assert c.text.startswith(c.metadata["heading_path"])


def test_faq_question_stays_with_its_answer():
    for c in chunk_all(DATA):
        lines = [l for l in c.text.split("\n\n", 1)[1].splitlines() if l.strip()]
        last = lines[-1]
        if c.metadata["kind"] == "text" and last.endswith("?") and len(last) < 300:
            raise AssertionError(f"question cut from answer: {c.metadata['doc_file']} "
                                 f"#{c.metadata['chunk_index']}: {last!r}")