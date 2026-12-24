"""Tests for prompt building, citation parsing, the answer pipeline and the LLM
client (retries, cache, empty replies). No real LLM is called."""
from types import SimpleNamespace

import pytest

from travel_assistant.generation import llm as llm_module
from travel_assistant.generation.answer import Assistant, parse_citations
from travel_assistant.generation.llm import LLMError, LLMResult, complete
from travel_assistant.generation.prompt import build_messages
from travel_assistant.retrieval.retriever import Hit


def hit(doc, text="text", **meta):
    return Hit(chunk_id=doc, doc_file=doc, chunk_index=0, score=0.9, text=text,
               metadata={"operator": "KSRTC Karnataka", **meta})


# ------------------------------------------------------------- citations

def test_parse_citations_handles_common_formats():
    assert parse_citations("10% [2]. Claim within 24 h [1, 3]. See [1][4].") == [2, 1, 3, 4]
    assert parse_citations("No sources cited.") == []


# ------------------------------------------------------------- prompt

def test_prompt_numbers_sources_and_shows_versions():
    hits = [hit("a.md", "A text"),
            hit("b.md", "B text", policy_version=1, effective_from="2026-06-01", is_current=False)]
    system, user = build_messages("Q?", hits, today="2026-12-21")
    assert "Today's date is 2026-12-21" in system["content"]
    assert '<source id="1">' in user["content"] and "[2] file: b.md" in user["content"]
    assert "policy version 1, effective 2026-06-01 (NOT current)" in user["content"]
    assert user["content"].endswith("Question: Q?")


# ------------------------------------------------------------- pipeline

class FakeRetriever:
    def __init__(self, hits):
        self.hits = hits

    def retrieve(self, query, k=5, **kw):
        return self.hits[:k]


def fake_llm(text):
    def llm(messages, model=None, use_cache=True):
        return LLMResult(text=text, model="fake", input_tokens=10, output_tokens=5, latency_ms=1)
    return llm


def test_assistant_maps_citations_to_documents():
    hits = [hit("a.md"), hit("b.md"), hit("c.md")]
    reply = Assistant(FakeRetriever(hits), fake_llm("Yes [3], and [1]. Also [7]."), today="x") \
        .ask("Q?")
    assert reply.cited == [3, 1, 7]
    assert reply.cited_docs == ["a.md", "c.md"]
    assert reply.invalid_citations == [7]          # the model cited a source that doesn't exist


# ------------------------------------------------------------- LLM client

def fake_response(text, finish="stop"):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish)],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20))


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    """Cache in a temp folder, no real sleeping, and a counter for API calls."""
    import litellm
    monkeypatch.setattr(llm_module, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(llm_module.time, "sleep", lambda s: None)
    calls = []
    return litellm, calls


def test_cache_returns_same_answer_without_calling_again(isolated, monkeypatch):
    litellm, calls = isolated
    monkeypatch.setattr(litellm, "completion", lambda **kw: calls.append(1) or fake_response("Hi"))
    msgs = [{"role": "user", "content": "hello"}]
    first = complete(msgs, model="gemini/x")
    second = complete(msgs, model="gemini/x")
    assert len(calls) == 1 and second.cached and second.text == first.text == "Hi"


def test_retries_on_rate_limit_then_succeeds(isolated, monkeypatch):
    litellm, calls = isolated

    def flaky(**kw):
        calls.append(1)
        if len(calls) < 3:
            raise litellm.RateLimitError("429 too many requests", llm_provider="gemini", model="x")
        return fake_response("ok")

    monkeypatch.setattr(litellm, "completion", flaky)
    assert complete([{"role": "user", "content": "q"}], model="gemini/x").text == "ok"
    assert len(calls) == 3


def test_empty_reply_is_an_error_not_a_blank_answer(isolated, monkeypatch):
    litellm, _ = isolated
    monkeypatch.setattr(litellm, "completion", lambda **kw: fake_response("", finish="length"))
    with pytest.raises(LLMError, match="finish_reason=length"):
        complete([{"role": "user", "content": "q"}], model="gemini/x")


def test_model_without_temperature_is_retried_without_it(isolated, monkeypatch):
    litellm, calls = isolated
    monkeypatch.setattr(llm_module, "_NO_TEMPERATURE", set())

    def strict(**kw):
        calls.append(kw)
        if "temperature" in kw:
            raise litellm.UnsupportedParamsError(
                "gemini does not support parameters: ['temperature']", llm_provider="gemini")
        return fake_response("ok")

    monkeypatch.setattr(litellm, "completion", strict)
    msgs = [{"role": "user", "content": "q"}]
    assert complete(msgs, model="gemini/new").text == "ok"
    assert "temperature" in calls[0] and "temperature" not in calls[1]
    # remembered: the next call for this model goes without temperature straight away
    complete(msgs, model="gemini/new", use_cache=False)
    assert len(calls) == 3 and "temperature" not in calls[2]


def test_retry_after_is_read_from_provider_errors():
    from travel_assistant.generation.llm import retry_after_seconds
    assert retry_after_seconds('... "retryDelay": "34735s" ...') == 34735
    assert retry_after_seconds("Please retry in 9h38m55.5s.") == 9 * 3600 + 38 * 60 + 55.5
    assert retry_after_seconds("Please try again in 7.66s.") == 7.66
    assert retry_after_seconds("Please try again in 2m10s.") == 130
    assert retry_after_seconds("no hint here") is None


def test_daily_quota_stops_at_once(isolated, monkeypatch):
    from travel_assistant.generation.llm import QuotaExhausted
    litellm, calls = isolated

    def daily(**kw):
        calls.append(1)
        raise litellm.RateLimitError('per day limit. "retryDelay": "34735s"',
                                     llm_provider="gemini", model="x")

    monkeypatch.setattr(litellm, "completion", daily)
    with pytest.raises(QuotaExhausted):
        complete([{"role": "user", "content": "q"}], model="gemini/x")
    assert len(calls) == 1                     # no pointless retries