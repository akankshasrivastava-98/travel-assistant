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
from travel_assistant.generation.prompt import PROMPT_VERSION, build_messages

# [2]  [1, 3]  [1][4]  -> the numbers inside the brackets
_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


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
    meta: dict = field(default_factory=dict)

    @property
    def cited_docs(self):
        return sorted({self.hits[n - 1].doc_file for n in self.cited if 1 <= n <= len(self.hits)})


class Assistant:
    """retriever and llm are passed in (or defaulted), so tests can use fakes."""

    def __init__(self, retriever=None, llm=complete, k=5, model=None, today=None):
        if retriever is None:
            from travel_assistant.retrieval.retriever import default_retriever
            retriever = default_retriever()
        self.retriever, self.llm, self.k, self.model = retriever, llm, k, model
        self.today = today or date.today().isoformat()

    def ask(self, question, use_cache=True):
        t0 = time.perf_counter()
        hits = self.retriever.retrieve(question, k=self.k)
        retrieval_ms = (time.perf_counter() - t0) * 1000

        result = self.llm(build_messages(question, hits, self.today),
                          model=self.model, use_cache=use_cache)
        cited = parse_citations(result.text)
        return Answer(
            question=question, text=result.text, hits=hits, cited=cited,
            invalid_citations=[n for n in cited if not 1 <= n <= len(hits)],
            model=result.model, prompt_version=PROMPT_VERSION,
            retrieval_ms=round(retrieval_ms, 1), llm_ms=result.latency_ms,
            input_tokens=result.input_tokens, output_tokens=result.output_tokens,
            cached=result.cached)