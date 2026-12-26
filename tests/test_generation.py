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
    def llm(messages, model=None, use_cache=True, **kw):
        return LLMResult(text=text, model="fake", input_tokens=10, output_tokens=5, latency_ms=1)
    return llm


def test_assistant_maps_citations_to_documents():
    hits = [hit("a.md"), hit("b.md"), hit("c.md")]
    reply = Assistant(FakeRetriever(hits), fake_llm("Yes [3], and [1]. Also [7]."), today="x",
                      prompt_version="v1").ask("Q?")        # plain-text reply, no JSON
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


# ------------------------------------------------------------- prompt versions

FROZEN = {"v1": "0b2a92657391", "v2": "a910575b9a06", "v3": "bfaed09f1035", "v4": "2fa2de32730c",
          "v5": "0abf7e9fe3a0"}   # sha256, first 12 characters

def test_split_working_hides_reasoning_from_the_user():
    from travel_assistant.generation.answer import split_working
    w, a = split_working("<working>23 hours -> 24h-2h band</working>\n50% is deducted [1].")
    assert w == "23 hours -> 24h-2h band" and a == "50% is deducted [1]."
    assert split_working("Plain v1 answer [2].") == ("", "Plain v1 answer [2].")
    # forgotten closing tag: nothing leaks to the user
    assert split_working("<working>thinking about slabs...")[1] == ""
    # an "Answer:" label after the working is dropped
    assert split_working("<working>x</working>\nAnswer: Yes [1].")[1] == "Yes [1]."


def test_split_working_tolerates_a_wrong_closing_tag():
    """Real case (q045, prompt v2): the model closed the working with </script>."""
    from travel_assistant.generation.answer import split_working
    text = ("<working>\nd) 30 hours is more than 24 hours.\ne) 95% of Rs 800 = Rs 760.\n"
            "f) No conflicting sources.\n</script>\n\nYou will get a refund of Rs 760 [1].")
    working, answer = split_working(text)
    assert answer == "You will get a refund of Rs 760 [1]."
    assert "Rs 760" in working and "</script>" not in answer
    # no closing tag at all, but an Answer: line
    assert split_working("<working>steps\nAnswer: No [2].")[1] == "No [2]."


def test_split_working_real_closing_tag_variants():
    """All seen in real prompt-v2 runs (q002, q008)."""
    from travel_assistant.generation.answer import split_working
    for close in ("</>", "</s working>", "</ working>", "</working>"):
        w, a = split_working(f"<working>\nf) Sources agree.\n{close}\n\nNo, you cannot [1].")
        assert a == "No, you cannot [1].", close
        assert "Sources agree" in w


def test_split_working_falls_back_to_the_step_structure():
    """No closing marker at all: the answer starts after step f)'s paragraph."""
    from travel_assistant.generation.answer import split_working
    text = ("<working>\na) KSRTC\nb) 23 hours\nf) No conflicts.\n\n"
            "KSRTC mein 50% basic fare katega [3].\n\n- Reservation fee wapas nahi milegi [3].")
    w, a = split_working(text)
    assert a.startswith("KSRTC mein 50%") and "Reservation fee" in a
    assert "23 hours" in w and "50%" not in w


def test_citations_in_the_working_are_not_counted():
    hits = [hit("a.md"), hit("b.md")]
    reply = Assistant(FakeRetriever(hits), fake_llm("<working>see [2]</working>Yes [1]."),
                      today="x", prompt_version="v2").ask("Q?")
    assert reply.cited == [1] and reply.working == "see [2]"


def test_prompt_versions_are_selectable_and_old_ones_are_frozen():
    import hashlib
    from travel_assistant.generation.prompt import PROMPTS, build_messages
    system_v2 = build_messages("Q?", [hit("a.md")], today="2026-12-22", version="v2")[0]
    assert "<working>" in system_v2["content"]
    # Evaluated versions must never change: their cached answers and saved results
    # were made with exactly this text. If this fails, restore the old text and put
    # the change in a new version.
    for version, expected in FROZEN.items():
        digest = hashlib.sha256(PROMPTS[version].encode()).hexdigest()[:12]
        assert digest == expected, f"prompt {version} changed (now {digest})"


def test_stray_answer_tags_are_removed():
    from travel_assistant.generation.answer import split_working
    assert split_working("<working>f) ok</working>\n<ans>\nYes [1].\n</ans>")[1] == "Yes [1]."


def test_model_invented_structure_is_cleaned_out():
    """Real prompt-v4 replies (q001, q014, q028, q035)."""
    from travel_assistant.generation.answer import split_working
    # stray tag line before / after the answer
    assert split_working("<working>f) ok</working>\n<working>\nUPSRTC deducts 10% [1].")[1] \
        == "UPSRTC deducts 10% [1]."
    assert split_working("<working>f) ok</working>\n</working>\nA 25% deduction [1].")[1] \
        == "A 25% deduction [1]."
    assert split_working("<working>f) ok</working>\n</closed>\nAPSRTC: 1 hour [2].")[1] \
        == "APSRTC: 1 hour [2]."
    # an <analysis> block instead of <working>, answer wrapped in <output>
    w, a = split_working("<analysis>\n- Operator: TNSTC\n</analysis>\n<output>\n"
                         "The sources don't cover counter tickets [1].\n</output>")
    assert a == "The sources don't cover counter tickets [1]."
    assert "Operator: TNSTC" in w and "<" not in a


def test_cleaning_leaves_normal_answers_alone():
    from travel_assistant.generation.answer import split_working
    text = "<working>f) ok</working>\nRefund: 95% [2].\n\n- Fee: Rs 100 [1].\n- Once per booking [1]."
    assert split_working(text)[1] == "Refund: 95% [2].\n\n- Fee: Rs 100 [1].\n- Once per booking [1]."
    assert split_working("नहीं, कैंसिल नहीं कर सकते [1]।")[1] == "नहीं, कैंसिल नहीं कर सकते [1]।"


# ------------------------------------------------------------- structured output (v5)

def test_structured_reply_is_parsed_and_validated():
    from travel_assistant.generation.answer import parse_structured
    ok = '{"working": "a) RSRTC b) 30 h", "answer": "Rs 760 back [1].", "answerable": true}'
    assert parse_structured(ok) == ("a) RSRTC b) 30 h", "Rs 760 back [1].", True, True)
    # not valid JSON: falls back to the tag parser, nothing leaks, flagged
    w, a, answerable, fmt_ok = parse_structured("<working>x</working>\nRs 760 [1].")
    assert a == "Rs 760 [1]." and answerable is None and fmt_ok is False


def test_assistant_requests_structured_output_only_for_structured_versions():
    from travel_assistant.generation.answer import StructuredReply
    seen = {}

    def llm(messages, model=None, use_cache=True, **kw):
        seen.update(kw)
        return LLMResult(text='{"working": "w", "answer": "No [1].", "answerable": false}',
                         model="fake", input_tokens=1, output_tokens=1, latency_ms=1)

    reply = Assistant(FakeRetriever([hit("a.md")]), llm, today="x", prompt_version="v5").ask("Q?")
    assert seen["response_format"] is StructuredReply
    assert reply.text == "No [1]." and reply.answerable is False and reply.cited == [1]
    seen.clear()
    Assistant(FakeRetriever([hit("a.md")]), llm, today="x", prompt_version="v4").ask("Q?")
    assert "response_format" not in seen


def test_cache_key_unchanged_for_calls_without_a_schema():
    """Adding structured output must not invalidate existing cached answers."""
    import hashlib
    import json
    from travel_assistant.generation.answer import StructuredReply
    from travel_assistant.generation.llm import _cache_key
    msgs = [{"role": "user", "content": "q"}]
    old = hashlib.sha256(json.dumps(["m", msgs, 0.0, None], ensure_ascii=False).encode()).hexdigest()
    assert _cache_key("m", msgs, 0.0, None) == old
    assert _cache_key("m", msgs, 0.0, None, StructuredReply.model_json_schema()) != old


def test_response_format_is_passed_to_the_provider(isolated, monkeypatch):
    from travel_assistant.generation.answer import StructuredReply
    litellm, calls = isolated
    monkeypatch.setattr(litellm, "completion",
                        lambda **kw: calls.append(kw) or fake_response('{"a": 1}'))
    complete([{"role": "user", "content": "q"}], model="gemini/x", response_format=StructuredReply)
    assert calls[0]["response_format"] is StructuredReply