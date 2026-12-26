"""Grading an answer: an LLM judge for what needs understanding, plain code
for what can be checked exactly.

LLM judge (needs to understand meaning):
    correct            yes / partial / no, against the reference answer
    key_facts          which of the question's key facts the answer states
    abstained          did the answer say it cannot answer?
    unsupported_claims facts in the answer that its cited sources do not state
    contradicts_itself does the answer say one thing and then another?
    language_ok        same language and style as the question?

Code (exact, free, never wrong):
    script_ok          Devanagari for Hindi questions, Latin letters otherwise
    has_citation       at least one [n]
    invalid_citations  [n] that point to no source
    cited_right_doc    does any cited source come from the question's source_files?
"""
import json
import re

from travel_assistant.evals.retrieval_metrics import doc_group

JUDGE_PROMPT_VERSION = "j1"

JUDGE_SYSTEM = """\
You grade answers of a customer-support assistant for Indian bus and train
ticket cancellations. You are strict, fair and consistent. Reply with JSON only."""

JUDGE_TEMPLATE = """\
Grade the ASSISTANT ANSWER.

QUESTION ({language}): {question}
QUESTION TYPE: {category}
ANSWERABLE FROM THE DOCUMENTS: {answerable}

REFERENCE ANSWER (written by a human, treat as correct):
{expected}

KEY FACTS a good answer must contain:
{key_facts}

SOURCES the assistant was given (it cites them as [n]):
{sources}

ASSISTANT ANSWER:
{answer}

Grading rules:
- "correct": "yes" if the answer's conclusion matches the reference answer and it
  states nothing materially wrong; "partial" if the conclusion is right but an
  important part is missing, or it is right but wrapped in confusing or wrong
  statements; "no" if the conclusion is wrong, or it answers when the reference
  says the documents do not cover it, or it refuses when the reference gives an answer.
  Numbers, percentages, time limits and dates must match exactly.
- Wording and length do not matter. Extra correct detail is fine.
- "key_facts": for EACH key fact, true if the answer states it (any wording or language).
- "abstained": true if the answer says it does not have the information or cannot
  answer (fully or for the main question).
- "unsupported_claims": factual claims in the answer (rules, numbers, deadlines,
  contacts) that the sources it cites do NOT state. Empty list if none.
- "contradicts_itself": true if the answer states one conclusion and later a
  different one (e.g. corrects itself mid-answer).
- "language_ok": true if the answer uses the question's language and style
  (English -> English, Hindi -> Hindi in Devanagari, Hinglish -> Hinglish in Latin letters).

Reply with exactly this JSON:
{{"correct": "yes|partial|no", "key_facts": [true, false, ...], "abstained": false,
  "unsupported_claims": [], "contradicts_itself": false, "language_ok": true,
  "reason": "one sentence"}}"""


def judge_messages(q, answer):
    sources = "\n\n".join(f"[{i}] ({h.doc_file})\n{h.text}" for i, h in enumerate(answer.hits, 1))
    facts = "\n".join(f"{i}. {f}" for i, f in enumerate(q["key_facts"], 1)) or "(none)"
    user = JUDGE_TEMPLATE.format(
        language=q["language"], question=q["question"], category=q["category"],
        answerable="yes" if q["answerable"] else "no", expected=q["expected_answer"],
        key_facts=facts, sources=sources or "(none)", answer=answer.text)
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


def parse_judge_json(text):
    """The judge should reply with bare JSON, but models often wrap it in
    ```json fences or add a sentence. Take the outermost {...} and parse it."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError(f"no JSON object in judge reply: {text[:200]!r}")
    data = json.loads(text[start:end + 1])
    if data.get("correct") not in ("yes", "partial", "no"):
        raise ValueError(f"judge 'correct' must be yes/partial/no, got {data.get('correct')!r}")
    return data


# ------------------------------------------------------------------ exact checks

_DEVANAGARI = re.compile(r"[\u0900-\u097F]")
_LETTER = re.compile(r"[A-Za-z\u0900-\u097F]")


def devanagari_share(text):
    letters = _LETTER.findall(text)
    return len(_DEVANAGARI.findall(text)) / len(letters) if letters else 0.0


def script_ok(text, language):
    """Hindi answers should be mostly Devanagari; English and Hinglish mostly Latin.
    (English vs Hinglish can't be told apart by script; the judge checks that.)"""
    share = devanagari_share(re.sub(r"\[[\d,\s]+\]", "", text))
    return share >= 0.5 if language == "hi" else share < 0.2


# Signs that the model's working or its notes about the instructions reached the
# user: leftover tags, or talk about rules/steps (seen: "Answer language: English.
# First sentence must give the conclusion ...").
_LEAK = re.compile(
    r"</?\s*[a-z_]{1,12}\s*>"                                   # any leftover tag
    r"|\b(?:first sentence must|answer language\s*:|rule \d+\b|step [a-f]\))"
    r"|^\s*[a-f]\)\s", re.I | re.M)


def format_leak(text):
    return bool(_LEAK.search(text))


def exact_checks(q, answer):
    relevant = {doc_group(d) for d in q["source_files"]}
    cited = {doc_group(d) for d in answer.cited_docs}
    return {
        "script_ok": script_ok(answer.text, q["language"]),
        "format_leak": format_leak(answer.text),
        "has_citation": bool(answer.cited),
        "invalid_citations": answer.invalid_citations,
        "cited_right_doc": bool(cited & relevant) if relevant else None,
    }


# ------------------------------------------------------------------ scoring

CORRECT_SCORE = {"yes": 1.0, "partial": 0.5, "no": 0.0}


def summarise(rows):
    """rows: one dict per graded question (see eval_answers.py). Returns rates."""
    def rate(values):
        values = [v for v in values if v is not None]
        return round(sum(values) / len(values), 3) if values else None

    graded = [r for r in rows if r.get("judge")]
    ans = [r for r in graded if r["answerable"]]
    unans = [r for r in graded if not r["answerable"]]
    return {
        "n": len(rows),
        "judge_errors": len(rows) - len(graded),
        "correct": rate([CORRECT_SCORE[r["judge"]["correct"]] for r in graded]),
        "fully_correct": rate([r["judge"]["correct"] == "yes" for r in graded]),
        "key_fact_recall": rate([sum(r["judge"]["key_facts"]) / len(r["judge"]["key_facts"])
                                 for r in graded if r["judge"].get("key_facts")]),
        "faithful": rate([not r["judge"]["unsupported_claims"] for r in graded]),
        "self_contradiction": rate([r["judge"]["contradicts_itself"] for r in graded]),
        "language_ok": rate([r["judge"]["language_ok"] and r["checks"]["script_ok"]
                             for r in graded]),
        "correct_refusal": rate([r["judge"]["abstained"] for r in unans]),
        "false_refusal": rate([r["judge"]["abstained"] for r in ans]),
        "has_citation": rate([r["checks"]["has_citation"] for r in ans]),
        "cited_right_doc": rate([r["checks"]["cited_right_doc"] for r in ans]),
        "invalid_citation": rate([bool(r["checks"]["invalid_citations"]) for r in graded]),
        "format_leak": rate([r["checks"].get("format_leak", False) for r in graded]),
    }