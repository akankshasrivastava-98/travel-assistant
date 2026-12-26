"""Ask the assistant a question.

    python scripts/ask.py "KSRTC cancel 72 hours before departure, how much is deducted?"
    python scripts/ask.py "upi refund kab tak aayega?" --sources     # also show what it read
    python scripts/ask.py "..." --model groq/llama-3.3-70b-versatile
    python scripts/ask.py "..." --no-cache                          # force a fresh LLM call
"""
import argparse

from travel_assistant.generation.answer import Assistant

ap = argparse.ArgumentParser()
ap.add_argument("question")
ap.add_argument("--sources", action="store_true", help="print the retrieved sources")
ap.add_argument("--model", help="LiteLLM model string; default: LLM_MODEL from .env")
ap.add_argument("--no-cache", action="store_true")
ap.add_argument("--prompt", help="prompt version, e.g. v2 (default: DEFAULT_PROMPT_VERSION)")
ap.add_argument("--working", action="store_true", help="also print the model's hidden working")
args = ap.parse_args()

from travel_assistant.generation.prompt import DEFAULT_PROMPT_VERSION
assistant = Assistant(model=args.model, prompt_version=args.prompt or DEFAULT_PROMPT_VERSION)
assistant.retriever.retrieve("warm-up", k=1)       # load models before timing
reply = assistant.ask(args.question, use_cache=not args.no_cache)

if args.working and reply.working:
    print("--- working (hidden from the user) ---\n" + reply.working + "\n--- answer ---")
print(reply.text)
print("\n---")
for n, h in enumerate(reply.hits, 1):
    mark = "cited" if n in reply.cited else "     "
    print(f"[{n}] {mark}  {h.score:.3f}  {h.doc_file} #{h.chunk_index}")
    if args.sources:
        body = h.text.split("\n\n", 1)[-1].replace("\n", " ")
        print(f"         {body[:200]}{'...' if len(body) > 200 else ''}")
if reply.invalid_citations:
    print(f"WARNING: cites sources that don't exist: {reply.invalid_citations}")
print(f"\n{reply.model} | prompt {reply.prompt_version} | retrieval {reply.retrieval_ms:.0f} ms"
      f" | llm {reply.llm_ms:.0f} ms{' (cached)' if reply.cached else ''}"
      f" | tokens in {reply.input_tokens}, out {reply.output_tokens}")