"""Retrieval + generation: question in, cited answer out.

    from travel_assistant.generation.answer import Assistant
    reply = Assistant().ask("KSRTC cancel 72 hours before, how much is deducted?")
    print(reply.text, reply.cited_docs)
"""
import re
import time
from dataclasses import dataclass, field
from datetime import date

from travel_assistant.generation.llm import complete
from pydantic import BaseModel, ValidationError

from travel_assistant.generation.prompt import DEFAULT_PROMPT_VERSION, STRUCTURED, build_messages

# [2]  [1, 3]  [1][4]  -> the numbers inside the brackets
_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


# Where the working ends. Models write all sorts of "closing tags" (seen in real
# runs: </working>, </script>, </>, </s working>), so any </...> counts, as does
# an "Answer:" line.
_OPEN = re.compile(r"<\s*working\s*>", re.I)
_END = re.compile(r"</[^>\n]{0,30}>|\n\s*\**\s*(?:final answer|answer)\s*\**\s*:", re.I)
_LAST_STEP = re.compile(r"(?m)^\s*\**\s*f\)")


# Models also invent their own structure (seen in real runs: an <analysis> block
# instead of <working>, the answer wrapped in <output>, stray "</working>" or
# "</closed>" lines). These are cleaned out of the answer after the split.
_REASONING_BLOCK = re.compile(
    r"<\s*(analysis|thinking|thoughts|reasoning|scratchpad|notes)\s*>(.*?)"
    r"(?:</\s*\1\s*>|(?=<\s*(?:output|answer|reply|response|final)\s*>)|$)", re.S | re.I)
_WRAPPER_TAG = re.compile(r"</?\s*(?:output|answer|reply|response|final|ans)\s*>", re.I)
_TAG_ONLY_LINE = re.compile(r"(?m)^[ \t]*</?[^<>\n]{0,30}>[ \t]*\n?")


def _clean_answer(answer, working):
    """Remove model-invented structure from the answer; return (answer, working)."""
    extra = []

    def take(m):
        extra.append(m.group(2).strip())
        return ""

    answer = _REASONING_BLOCK.sub(take, answer)
    answer = _WRAPPER_TAG.sub("", answer)
    answer = _TAG_ONLY_LINE.sub("", answer)
    working = "\n\n".join(x for x in [working, *extra] if x)
    return answer.strip(), working


def split_working(text):
    """Separate the model's working (prompt v2+) from the answer the user sees.

    1. Working = from <working> to the first closing tag or "Answer:" line.
    2. No such marker: the working is a fixed list of steps a) to f), so the
       answer starts at the first blank line after step f).
    3. Still nothing: everything is treated as working and the answer is empty,
       so the eval shows a failure instead of the working leaking to the user.
    No <working> at all (prompt v1): the whole text is the answer."""
    start = _OPEN.search(text)
    if not start:
        answer, working = _clean_answer(text, "")
        return working, answer
    before, rest = text[:start.start()], text[start.end():]

    end = _END.search(rest)
    if end:
        working, answer = rest[:end.start()], before + rest[end.end():]
    else:
        last = list(_LAST_STEP.finditer(rest))
        parts = re.split(r"\n\s*\n", rest[last[-1].start():], maxsplit=1) if last else []
        if len(parts) == 2 and parts[1].strip():
            working, answer = rest[:last[-1].start()] + parts[0], before + parts[1]
        else:
            answer, working = _clean_answer(before, rest.strip())
            return working, answer

    answer = re.sub(r"^\s*\**\s*(answer|final answer)\s*\**\s*:\s*\**", "", answer.strip(),
                    flags=re.I)
    answer = re.sub(r"\s*-+\s*answer\s*-+\s*$", "", answer, flags=re.I)
    answer, working = _clean_answer(answer, working.strip())
    return working, answer


class StructuredReply(BaseModel):
    """The shape the LLM must reply in for structured prompt versions (v5+).
    Sent to the provider as a JSON schema, and used here to validate the reply."""
    working: str
    answer: str
    answerable: bool


def parse_structured(text):
    """(working, answer, answerable, ok). If the reply is somehow not valid JSON of
    the right shape, fall back to the tolerant tag parser so nothing is lost or leaked."""
    try:
        r = StructuredReply.model_validate_json(text)
        return r.working.strip(), r.answer.strip(), r.answerable, True
    except ValidationError:
        working, answer = split_working(text)
        return working, answer, None, False


def parse_citations(text):
    """All source numbers cited in the answer, in order of first use."""
    seen = []
    for group in _CITATION.findall(text):
        for n in group.split(","):
            n = int(n)
            if n not in seen:
                seen.append(n)
    return seen


@dataclass
class Answer:
    question: str
    text: str
    hits: list                       # the chunks the LLM was given, in source order
    cited: list                      # source numbers the answer cites
    invalid_citations: list          # cited numbers that don't exist (a red flag)
    model: str
    prompt_version: str
    retrieval_ms: float
    llm_ms: float
    input_tokens: int
    output_tokens: int
    cached: bool = False
    working: str = ""                # the model's hidden working (prompt v2+), for debugging
    answerable: bool | None = None   # the model's own verdict (structured versions only)
    format_ok: bool = True           # False if a structured reply was not valid JSON
    meta: dict = field(default_factory=dict)

    @property
    def cited_docs(self):
        return sorted({self.hits[n - 1].doc_file for n in self.cited if 1 <= n <= len(self.hits)})


class Assistant:
    """retriever and llm are passed in (or defaulted), so tests can use fakes."""

    def __init__(self, retriever=None, llm=complete, k=5, model=None, today=None,
                 prompt_version=DEFAULT_PROMPT_VERSION):
        if retriever is None:
            from travel_assistant.retrieval.retriever import default_retriever
            retriever = default_retriever()
        self.retriever, self.llm, self.k, self.model = retriever, llm, k, model
        self.today = today or date.today().isoformat()
        self.prompt_version = prompt_version

    def ask(self, question, use_cache=True):
        t0 = time.perf_counter()
        hits = self.retriever.retrieve(question, k=self.k)
        retrieval_ms = (time.perf_counter() - t0) * 1000

        structured = self.prompt_version in STRUCTURED
        kwargs = {"response_format": StructuredReply} if structured else {}
        result = self.llm(build_messages(question, hits, self.today, self.prompt_version),
                          model=self.model, use_cache=use_cache, **kwargs)
        if structured:
            working, text, answerable, format_ok = parse_structured(result.text)
        else:
            (working, text), answerable, format_ok = split_working(result.text), None, True
        cited = parse_citations(text)                  # citations in the answer only
        return Answer(
            question=question, text=text, hits=hits, cited=cited, working=working,
            answerable=answerable, format_ok=format_ok,
            invalid_citations=[n for n in cited if not 1 <= n <= len(hits)],
            model=result.model, prompt_version=self.prompt_version,
            retrieval_ms=round(retrieval_ms, 1), llm_ms=result.latency_ms,
            input_tokens=result.input_tokens, output_tokens=result.output_tokens,
            cached=result.cached)