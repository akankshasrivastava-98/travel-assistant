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
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from travel_assistant.config import settings

CACHE_DIR = Path(__file__).resolve().parents[3] / "data" / "cache" / "llm"   # gitignored
MAX_ATTEMPTS = 5
MAX_WAIT_S = 120     # a provider asking us to wait longer than this is a daily quota: stop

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


class QuotaExhausted(LLMError):
    """The provider's DAILY quota is used up. Retrying now cannot help;
    callers should stop and resume after the reset."""


_DURATION = re.compile(r"(?:(\d+)h)?(?:(\d+)m(?!s))?(?:([\d.]+)s)?")


def retry_after_seconds(message):
    """How long the provider asks us to wait, if the error says so.

    Gemini: '"retryDelay": "34735s"' or 'Please retry in 9h38m55.2s'
    Groq:   'Please try again in 7.66s'
    """
    m = re.search(r'"retryDelay":\s*"([\d.]+)s"', message)
    if m:
        return float(m.group(1))
    m = re.search(r"(?:retry|try again) in ((?:\d+h)?(?:\d+m(?!s))?(?:[\d.]+s)?)", message)
    if m and m.group(1):
        h, mnt, sec = _DURATION.fullmatch(m.group(1)).groups()
        return int(h or 0) * 3600 + int(mnt or 0) * 60 + float(sec or 0)
    return None


def _api_key(model):
    provider = model.split("/", 1)[0]
    return {"gemini": settings.llm_api_key, "groq": settings.groq_api_key}.get(provider) or None


def _cache_key(model, messages, temperature, max_tokens, schema=None):
    parts = [model, messages, temperature, max_tokens]
    if schema is not None:          # only added when used, so older cache entries stay valid
        parts.append(schema)
    payload = json.dumps(parts, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def complete(messages, model=None, temperature=0.0, max_tokens=None, use_cache=True,
             response_format=None):
    """Send a chat to the LLM and return its reply.

    messages:    [{"role": "system"|"user"|"assistant", "content": "..."}]
    temperature: 0 = (almost) always the same answer for the same input; what we
                 want for a support assistant and for repeatable evaluation.
                 Sent only to models that accept it; the cache keeps evals
                 repeatable either way.
    response_format: a Pydantic model class for structured output. The provider then
                 constrains the reply to valid JSON of that shape ("schema-enforced").
    max_tokens:  None = provider default. Careful with small values: Gemini 2.5+
                 "thinking" tokens count against this limit, and a reply can come
                 back empty if the model spends the budget on thinking.
    """
    import litellm           # imported here so the rest of the package loads without it
    litellm.suppress_debug_info = True          # no "Give Feedback / Get Help" on every error

    model = model or settings.llm_model
    schema = response_format.model_json_schema() if response_format is not None else None
    key = _cache_key(model, messages, temperature, max_tokens, schema)
    cache_file = CACHE_DIR / f"{key}.json"
    if use_cache and cache_file.exists():
        return LLMResult(**{**json.loads(cache_file.read_text(encoding="utf-8")), "cached": True})

    retryable = (litellm.RateLimitError, litellm.ServiceUnavailableError,
                 litellm.InternalServerError, litellm.Timeout, litellm.APIConnectionError)
    response = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        t0 = time.perf_counter()
        params = {"max_tokens": max_tokens} if max_tokens else {}
        if response_format is not None:
            params["response_format"] = response_format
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
            asked = retry_after_seconds(str(e))
            if asked is not None and asked > MAX_WAIT_S:
                hours = asked / 3600
                raise QuotaExhausted(f"{model}: daily quota used up; the provider says retry in "
                                     f"{hours:.1f} h. Stopping instead of retrying.") from e
            if attempt == MAX_ATTEMPTS:
                raise LLMError(f"{model}: gave up after {attempt} attempts: {e}") from e
            # Wait as long as the provider asks, if it says; otherwise exponential
            # backoff with jitter (~2, 4, 8, 16 s + random), so many clients retrying
            # at once don't all hit the API at the same moment.
            wait = max(asked or 0, 2 ** attempt) + random.uniform(0, 1)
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