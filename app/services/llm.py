"""One thin client for ANY OpenAI-compatible endpoint:
Groq (free tier), Ollama (local, unlimited), OpenRouter free models, Gemini's OpenAI endpoint."""
import json
import re
from functools import lru_cache

from openai import BadRequestError, OpenAI

from ..config import settings


def llm_enabled() -> bool:
    # a key is needed for hosted providers; local Ollama (http://...) needs none
    return bool(settings.llm_api_key) or settings.llm_base_url.startswith("http://")


@lru_cache
def _client() -> OpenAI:
    return OpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key or "not-needed",
        max_retries=6,        # SDK backs off on 429s (free tiers rate-limit a lot)
        timeout=120,
    )


def chat(system: str, user: str, json_mode: bool = False, max_tokens: int = 1500) -> str:
    kw = dict(
        model=settings.llm_model,
        temperature=0,
        max_tokens=max_tokens,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    if json_mode:
        kw["response_format"] = {"type": "json_object"}
    try:
        r = _client().chat.completions.create(**kw)
    except BadRequestError:
        if not json_mode:
            raise
        kw.pop("response_format")          # provider without JSON mode: rely on the prompt
        r = _client().chat.completions.create(**kw)
    text = r.choices[0].message.content or ""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def parse_json(text: str) -> dict:
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        a, b = t.find("{"), t.rfind("}")
        if a != -1 and b > a:
            return json.loads(t[a : b + 1])
        raise ValueError("LLM did not return valid JSON")
