"""Wait out Groq rate limits instead of scoring them as model errors.

The upstream ADF Groq adapter makes one request and raises on any non-200
reply, so on the free plan (30 requests and 8,000 tokens per minute, 1,000
requests and 200,000 tokens per day) a long run turns rate limits into
``api_error`` outcomes. A 429 says nothing about the model, so this wrapper:

* waits for the time Groq asks for, then sends the same request again
  (per-minute limits and flex ``capacity_exceeded`` replies);
* on a per-day limit, marks the run as paused so the runner saves and stops
  without scoring the unfinished problem. Re-run with ``--resume`` later.

It can also send an optional ``service_tier`` (for example ``flex`` on a paid
Groq plan) and a different Groq model. Without these options the upstream
``chat_groq`` request is sent unchanged.
"""

from __future__ import annotations

import json
import random
import re
import time
from typing import Any, Callable

import requests

WAIT_PATTERN = re.compile(r"try again in\s+(?:(\d+)h)?(?:(\d+)m(?!s))?(?:([\d.]+)(ms|s))?", re.IGNORECASE)


class RateLimitState:
    """Shared between the wrapper and the runner for one run."""

    def __init__(self) -> None:
        self.daily_limit_reached = False
        self.waited_seconds = 0.0
        self.retries = 0


def wait_seconds(message: str, default: float = 10.0) -> float:
    match = WAIT_PATTERN.search(message)
    if not match or not any(match.groups()):
        return default
    hours, minutes, amount, unit = match.groups()
    seconds = float(hours or 0) * 3600 + float(minutes or 0) * 60
    if amount:
        seconds += float(amount) / (1000 if unit == "ms" else 1)
    return seconds


def is_daily_limit(message: str) -> bool:
    lowered = message.lower()
    return "per day" in lowered or "(rpd)" in lowered or "(tpd)" in lowered


def chat_groq_options(messages, tools, temperature, cfg: dict[str, Any], model: str, service_tier: str | None):
    """Same request as upstream ``chat_groq`` plus an optional model and service tier."""

    payload = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "temperature": temperature,
        "max_tokens": cfg.get("max_tokens", 256),
        "top_p": cfg.get("top_p", 1.0),
    }
    if service_tier:
        payload["service_tier"] = service_tier
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {cfg['api_key']}"}
    r = requests.post(cfg["url"], headers=headers, json=payload, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text}")
    data = r.json()
    message = data["choices"][0]["message"]
    content = (message.get("content") or "").strip()
    raw_calls = message.get("tool_calls") or []
    tool_calls = [
        {"id": c["id"], "name": c["function"]["name"], "args": json.loads(c["function"]["arguments"])}
        for c in raw_calls
    ]
    assistant_message = {"role": "assistant", "content": content}
    if raw_calls:
        assistant_message["tool_calls"] = raw_calls
    usage = data.get("usage", {})
    stats = {k: usage.get(k, 0) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
    return assistant_message, content, tool_calls, stats


def with_rate_limit_waits(
    chat: Callable[..., Any],
    state: RateLimitState,
    max_wait_seconds: float = 300.0,
    sleep: Callable[[float], None] = time.sleep,
) -> Callable[..., Any]:
    def wrapped(messages, tools):
        while True:
            if state.daily_limit_reached:
                raise RuntimeError("Groq daily limit reached; run paused.")
            try:
                return chat(messages, tools)
            except RuntimeError as error:
                text = str(error)
                if not (text.startswith("HTTP 429") or text.startswith("HTTP 498")):
                    raise
                if is_daily_limit(text):
                    state.daily_limit_reached = True
                    raise RuntimeError("Groq daily limit reached; run paused.") from None
                delay = min(wait_seconds(text), max_wait_seconds) + random.uniform(0.2, 1.0)
                state.retries += 1
                state.waited_seconds += delay
                sleep(delay)

    return wrapped
