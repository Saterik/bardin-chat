"""Minimal OpenAI-compatible LLM client (NVIDIA API by default)."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx


class LLMError(Exception):
    """Base LLM error."""


class LLMNotConfigured(LLMError):
    """No API key configured."""


@dataclass
class LLMResponse:
    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    model: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


def estimate_tokens(text: str) -> int:
    """Conservative token estimate for mixed Russian/English text."""
    if not text:
        return 0
    return max(1, int(len(text) / 2.5) + 1)


def estimate_messages_tokens(messages: list[dict[str, str]]) -> int:
    return sum(estimate_tokens(m.get("content", "")) + 6 for m in messages)


_THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)


def clean_content(text: str) -> str:
    """Remove reasoning blocks some models wrap around the final answer."""
    if not text:
        return ""
    cleaned = _THINK_RE.sub("", text)
    cleaned = re.sub(r"^```(?:json|markdown|text)?\s*", "", cleaned.strip())
    cleaned = re.sub(r"\s*```$", "", cleaned.strip())
    return cleaned.strip()


def extract_json(text: str) -> Any:
    """Extract the first valid JSON object/array from a model answer.

    Handles markdown fences, leading prose and reasoning preambles.
    """
    if not text:
        raise ValueError("empty answer")
    fenced = re.findall(r"```(?:json)?\s*(.*?)```", text, re.S | re.I)
    # Prefer fenced blocks and reasoning-stripped text over the raw answer, so a
    # JSON-looking fragment inside <think> is not picked instead of the real one.
    candidates = fenced + [clean_content(text), text.strip()]
    decoder = json.JSONDecoder()
    for cand in candidates:
        if not cand:
            continue
        try:
            return json.loads(cand)
        except ValueError:
            pass
        for idx, ch in enumerate(cand):
            if ch not in "{[":
                continue
            try:
                obj, _ = decoder.raw_decode(cand[idx:])
                return obj
            except ValueError:
                continue
    raise ValueError("no valid JSON found in answer")


class LLMClient:
    """Synchronous chat-completions client with retries and JSON fallback."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://integrate.api.nvidia.com/v1",
        model: str = "nvidia/nemotron-3-ultra-550b-a55b",
        *,
        timeout: float = 120.0,
        max_retries: int = 2,
        max_tokens: int = 3000,
        disable_thinking: bool = True,
        fallback_model: str = "",
        on_model_fallback: Callable[[str, str], None] | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.api_key = (api_key or "").strip()
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.fallback_model = (fallback_model or "").strip()
        self.on_model_fallback = on_model_fallback
        self.model_switched = False
        self.timeout = timeout
        self.max_retries = max(0, max_retries)
        self.max_tokens = max_tokens
        self.disable_thinking = disable_thinking
        self._client = httpx.Client(timeout=timeout, transport=transport)
        self._sleep = sleep

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.3,
        max_tokens: int | None = None,
        json_mode: bool = False,
        timeout: float | None = None,
    ) -> LLMResponse:
        if not self.api_key:
            raise LLMNotConfigured("LLM API key не настроен (NVIDIA_API_KEY)")
        url = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": int(max_tokens or self.max_tokens),
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        last_error: Exception | None = None
        use_json_mode = json_mode
        use_thinking = self.disable_thinking
        attempt = 0
        while attempt <= self.max_retries:
            body = dict(payload)
            if not use_json_mode:
                body.pop("response_format", None)
            if use_thinking:
                # Reasoning models (e.g. Nemotron Lightning) otherwise spend most
                # of the budget on hidden reasoning and answer slowly / empty.
                body["chat_template_kwargs"] = {"enable_thinking": False}
            try:
                resp = self._client.post(
                    url, headers=self._headers(), json=body, timeout=timeout or self.timeout
                )
            except httpx.TimeoutException as exc:
                last_error = LLMError(f"LLM timeout после {timeout or self.timeout:.0f}с")
                last_error.__cause__ = exc
                attempt += 1
                if attempt <= self.max_retries:
                    self._sleep(min(2 * attempt, 6))
                continue
            except httpx.HTTPError as exc:
                last_error = LLMError(f"LLM сетевая ошибка: {type(exc).__name__}")
                last_error.__cause__ = exc
                attempt += 1
                if attempt <= self.max_retries:
                    self._sleep(min(2 * attempt, 6))
                continue

            if resp.status_code == 404 and self.fallback_model and self.model != self.fallback_model:
                low = resp.text.lower()
                if "not found for account" in low or ("function" in low and "not found" in low):
                    # The model is listed in /v1/models but not enabled for this account:
                    # transparently switch to the fallback model once.
                    old_model = self.model
                    self.model = self.fallback_model
                    payload["model"] = self.model
                    self.model_switched = True
                    if self.on_model_fallback is not None:
                        try:
                            self.on_model_fallback(old_model, self.model)
                        except Exception:  # noqa: BLE001
                            pass
                    use_json_mode = json_mode
                    use_thinking = self.disable_thinking
                    continue
            if resp.status_code in (400, 404, 422) and use_json_mode:
                # Provider may not support response_format — retry once without it.
                use_json_mode = False
                last_error = LLMError(f"LLM отклонил response_format (HTTP {resp.status_code})")
                continue
            if resp.status_code in (400, 404, 422) and use_thinking:
                # Provider/model may not support chat_template_kwargs — retry without it.
                use_thinking = False
                last_error = LLMError(f"LLM отклонил chat_template_kwargs (HTTP {resp.status_code})")
                continue
            if resp.status_code in (401, 403):
                raise LLMError(f"LLM авторизация не прошла (HTTP {resp.status_code}) — проверьте NVIDIA_API_KEY")
            if resp.status_code == 429 or resp.status_code >= 500:
                last_error = LLMError(f"LLM временно недоступен (HTTP {resp.status_code})")
                attempt += 1
                if attempt <= self.max_retries:
                    self._sleep(min(3 * attempt, 10))
                continue
            if resp.status_code != 200:
                snippet = resp.text[:200].replace("\n", " ")
                raise LLMError(f"LLM ошибка HTTP {resp.status_code}: {snippet}")

            try:
                data = resp.json()
                choice = (data.get("choices") or [{}])[0]
                message = choice.get("message") or {}
                content = clean_content(message.get("content") or "")
                if not content:
                    # Reasoning models may spend all tokens on hidden reasoning.
                    if message.get("reasoning_content"):
                        last_error = LLMError("LLM вернул пустой ответ (токены ушли на рассуждение)")
                        payload["max_tokens"] = min(int(payload["max_tokens"]) * 2, 8192)
                        attempt += 1
                        continue
                    raise LLMError("LLM вернул пустой ответ")
                usage = data.get("usage") or {}
                prompt_tokens = int(usage.get("prompt_tokens") or estimate_messages_tokens(messages))
                completion_tokens = int(
                    usage.get("completion_tokens") or estimate_tokens(content)
                )
                total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
                return LLMResponse(
                    content=content,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    model=str(data.get("model") or self.model),
                    raw=data,
                )
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                last_error = LLMError(f"LLM вернул некорректный ответ: {type(exc).__name__}")
                attempt += 1
                if attempt <= self.max_retries:
                    self._sleep(min(2 * attempt, 6))
                continue

        raise last_error or LLMError("LLM недоступен")

    def close(self) -> None:
        self._client.close()
