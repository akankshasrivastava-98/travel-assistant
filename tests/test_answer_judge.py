"""Tests for the answer judge's parsing, exact checks and scoring."""
from types import SimpleNamespace

import pytest

from travel_assistant.evals.answer_judge import (
    exact_checks, parse_judge_json, script_ok, summarise)


def test_parse_judge_json_survives_fences_and_chatter():
    raw = 'Sure!\n```json\n{"correct": "partial", "key_facts": [true], "abstained": false,' \
          ' "unsupported_claims": [], "contradicts_itself": true, "language_ok": true}\n```'
    assert parse_judge_json(raw)["correct"] == "partial"


def test_parse_judge_json_rejects_bad_verdicts():
    with pytest.raises(ValueError):
        parse_judge_json('{"correct": "maybe"}')
    with pytest.raises(ValueError):
        parse_judge_json("I think it's fine.")


def test_script_check():
    assert script_ok("कोई रिफंड नहीं मिलेगा [3, 4]।", "hi")
    assert not script_ok("No refund will be given [1].", "hi")
    assert script_ok("UPI se refund 2 din mein aata hai [1].", "hinglish")
    assert not script_ok("यूपीआई से रिफंड 2 दिन में", "hinglish")


def test_exact_checks_use_translation_groups():
    q = {"language": "en", "source_files": ["public/upsrtc_cancellation_en.md"]}
    a = SimpleNamespace(text="10% [1].", cited=[1], invalid_citations=[],
                        cited_docs=["public/upsrtc_cancellation_hi.md"])
    checks = exact_checks(q, a)
    assert checks["cited_right_doc"] is True        # the Hindi twin counts as the same document
    assert checks["has_citation"] and checks["script_ok"]


def row(answerable, correct, abstained=False, facts=(True,), unsupported=()):
    return {"answerable": answerable,
            "checks": {"script_ok": True, "has_citation": True, "cited_right_doc": True,
                       "invalid_citations": []},
            "judge": {"correct": correct, "key_facts": list(facts), "abstained": abstained,
                      "unsupported_claims": list(unsupported), "contradicts_itself": False,
                      "language_ok": True}}


def test_summarise_separates_refusal_rates():
    rows = [row(True, "yes"), row(True, "partial", facts=(True, False)),
            row(True, "no", abstained=True),                 # wrongly refused
            row(False, "yes", abstained=True),               # correctly refused
            row(False, "no", unsupported=("invented rule",)),  # answered the unanswerable
            {"answerable": True, "judge": None}]             # judge failed
    s = summarise(rows)
    assert s["judge_errors"] == 1
    assert s["correct"] == round((1 + 0.5 + 0 + 1 + 0) / 5, 3)
    assert s["false_refusal"] == round(1 / 3, 3)
    assert s["correct_refusal"] == 0.5
    assert s["faithful"] == 0.8


def test_format_leak_catches_what_users_should_never_see():
    from travel_assistant.evals.answer_judge import format_leak
    # real leaks from prompt v3 runs
    assert format_leak("Answer language: English.\nFirst sentence must give the conclusion.")
    assert format_leak("<ans>\nYes, you can move it [1].")
    assert format_leak("a) Operator: KSRTC\nYes [1].")
    # normal answers, including Hindi and bullet lists, are fine
    assert not format_leak("Yes, you can reschedule up to 12 hours before departure [1].")
    assert not format_leak("- Refund: 95% of base fare [2].\n- Fee: Rs 100 [1].")
    assert not format_leak("नहीं, 45 मिनट पहले कैंसिल नहीं कर सकते [1, 2]।")