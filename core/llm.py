"""Shared LLM client helpers, bounded retries, and persistent content-addressed caching."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
from typing import Any, Callable, TypeVar

from config import CACHE_DIR, PROMPT_VERSION, SCHEMA_VERSION, get_api_key

T = TypeVar("T")

CACHE_FILE = Path(CACHE_DIR) / "llm_cache.json"


def make_cache_key(task: str, model: str, content: str) -> str:
    """Create a deterministic cache key from task, model, prompt/schema versions, and content."""
    raw = f"{task}|{model}|{PROMPT_VERSION}|{SCHEMA_VERSION}|{content}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_cache(cache_path: Path | None = None) -> dict[str, Any]:
    path = cache_path or CACHE_FILE
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def get_cached_value(key: str, cache_path: Path | None = None) -> Any | None:
    cache = load_cache(cache_path)
    return cache.get(key)


def set_cached_value(key: str, value: Any, cache_path: Path | None = None) -> None:
    path = cache_path or CACHE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    cache = load_cache(path)
    cache[key] = value
    path.write_text(json.dumps(cache, indent=2), encoding="utf-8")


def retry_with_backoff(
    fn: Callable[[], T],
    max_attempts: int = 3,
    base_delay_sec: float = 0.8,
) -> T:
    """Execute fn with bounded exponential backoff on transient/rate-limit errors."""
    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt == max_attempts - 1:
                break
            time.sleep(base_delay_sec * (2**attempt))
    assert last_exc is not None
    raise last_exc


def call_groq_chat(
    messages: list[dict[str, str]],
    model: str,
    temperature: float = 0.0,
    max_tokens: int = 1024,
) -> str:
    """Call Groq chat completions with bounded retries. Raises RuntimeError if key missing."""
    api_key = get_api_key("groq")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not configured.")

    from groq import Groq

    client = Groq(api_key=api_key, timeout=25.0)
    effective_max_tokens = max(max_tokens, 1024) if "gpt-oss" in model.lower() else max_tokens

    def _invoke() -> str:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": effective_max_tokens,
        }
        if "gpt-oss" in model.lower():
            kwargs["reasoning_effort"] = "low"
        resp = client.chat.completions.create(**kwargs)
        content = (resp.choices[0].message.content or "").strip()
        if not content:
            raise ValueError("Groq returned empty content.")
        return content

    return retry_with_backoff(_invoke, max_attempts=3, base_delay_sec=0.8)


def extract_json_object(text: str) -> Any:
    """Parse JSON from raw model text, stripping markdown code fences if present."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return json.loads(cleaned)
