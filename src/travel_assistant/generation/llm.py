"""The ONE place where the project talks to an LLM.

Everything else calls complete(). That gives us, in one spot:
  - provider switching: the model is a LiteLLM string like "gemini/gemini-2.5-flash"
    or "groq/llama-3.3-70b-versatile", so changing provider is a config change
  - retries with backoff when the free tier says "too many requests" (HTTP 429)
  - a disk cache, so re-running an evaluation does not spend free-tier quota
    and gives exactly the same answers
  - one record of tokens and latency per call
"""
import hashlib
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from travel_assistant.config import settings

CACHE_DIR = Path(__file__).resolve().parents[3] / "data" / "cache" / "llm"   # gitignored
MAX_ATTEMPTS = 5

# Models that rejected `temperature` (some Gemini 3+ models no longer accept it).
# Filled at run time the first time a model refuses, so we ask once per model.
_NO_TEMPERATURE = set()


@dataclass
class LLMResult:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cached: bool = False


class LLMError(RuntimeError):
    pass


def _api_key(model):
    provider = model.split("/", 1)[0]
    return {"gemini": settings.llm_api_key, "groq": settings.groq_api_key}.get(provider) or None


def _cache_key(model, messages, temperature, max_tokens):
    payload = json.dumps([model, messages, temperature, max_tokens], ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def complete(messages, model=None, temperature=0.0, max_tokens=None, use_cache=True):
    """Send a chat to the LLM and return its reply.

    messages:    [{"role": "system"|"user"|"assistant", "content": "..."}]
    temperature: 0 = (almost) always the same answer for the same input; what we
                 want for a support assistant and for repeatable evaluation.
                 Sent only to models that accept it; the cache keeps evals
                 repeatable either way.
    max_tokens:  None = provider default. Careful with small values: Gemini 2.5+
                 "thinking" tokens count against this limit, and a reply can come
                 back empty if the model spends the budget on thinking.
    """
    import litellm           # imported here so the rest of the package loads without it
    litellm.suppress_debug_info = True          # no "Give Feedback / Get Help" on every error

    model = model or settings.llm_model
    key = _cache_key(model, messages, temperature, max_tokens)
    cache_file = CACHE_DIR / f"{key}.json"
    if use_cache and cache_file.exists():
        return LLMResult(**{**json.loads(cache_file.read_text(encoding="utf-8")), "cached": True})

    retryable = (litellm.RateLimitError, litellm.ServiceUnavailableError,
                 litellm.InternalServerError, litellm.Timeout, litellm.APIConnectionError)
    response = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        t0 = time.perf_counter()
        params = {"max_tokens": max_tokens} if max_tokens else {}
        if model not in _NO_TEMPERATURE:
            params["temperature"] = temperature
        try:
            response = litellm.completion(model=model, messages=messages,
                                          api_key=_api_key(model), timeout=60, **params)
            break
        except litellm.UnsupportedParamsError as e:
            # raised by LiteLLM before anything is sent, so it costs no quota
            if "temperature" in str(e) and model not in _NO_TEMPERATURE:
                print(f"  note: {model} does not accept temperature; sending without it")
                _NO_TEMPERATURE.add(model)
                continue
            raise
        except retryable as e:
            if attempt == MAX_ATTEMPTS:
                raise LLMError(f"{model}: gave up after {attempt} attempts: {e}") from e
            # exponential backoff with jitter: ~2, 4, 8, 16 s (+ random), so many
            # clients retrying at once don't all hit the API at the same moment
            wait = 2 ** attempt + random.uniform(0, 1)
            print(f"  LLM busy ({type(e).__name__}), retry {attempt}/{MAX_ATTEMPTS - 1} in {wait:.0f}s")
            time.sleep(wait)
    if response is None:
        raise LLMError(f"{model}: no response after {MAX_ATTEMPTS} attempts")
    latency_ms = (time.perf_counter() - t0) * 1000

    choice = response.choices[0]
    text = (choice.message.content or "").strip()
    if not text:
        raise LLMError(f"{model} returned an empty reply (finish_reason={choice.finish_reason}). "
                       "If finish_reason is 'length', raise max_tokens.")
    usage = getattr(response, "usage", None)
    result = LLMResult(text=text, model=model,
                       input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                       output_tokens=getattr(usage, "completion_tokens", 0) or 0,
                       latency_ms=round(latency_ms, 1))
    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(asdict(result), ensure_ascii=False), encoding="utf-8")
    return result