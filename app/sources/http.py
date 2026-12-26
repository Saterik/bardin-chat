"""Shared HTTP helper with sane defaults and retries."""

from __future__ import annotations

import time
from typing import Any, Callable

import httpx

DEFAULT_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
)
DEFAULT_HEADERS = {
    "User-Agent": DEFAULT_UA,
    "Accept-Language": "ru-RU,ru;q=0.9,en;q=0.8",
}


class HttpError(Exception):
    def __init__(self, message: str, status: int | None = None, url: str = ""):
        super().__init__(message)
        self.status = status
        self.url = url


class HttpClient:
    """Thin synchronous wrapper around httpx with retries and timeouts."""

    def __init__(
        self,
        *,
        timeout: float = 25.0,
        transport: httpx.BaseTransport | None = None,
        headers: dict[str, str] | None = None,
        max_retries: int = 2,
        sleep: Callable[[float], None] = time.sleep,
    ):
        merged = dict(DEFAULT_HEADERS)
        if headers:
            merged.update(headers)
        self._client = httpx.Client(
            follow_redirects=True,
            timeout=timeout,
            transport=transport,
            headers=merged,
        )
        self.max_retries = max(0, max_retries)
        self._sleep = sleep

    def get(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> httpx.Response:
        last_exc: Exception | None = None
        attempt = 0
        while attempt <= self.max_retries:
            try:
                resp = self._client.get(url, params=params, headers=headers, timeout=timeout)
            except httpx.TimeoutException as exc:
                last_exc = HttpError(f"Таймаут запроса: {url}")
                last_exc.__cause__ = exc
            except httpx.HTTPError as exc:
                last_exc = HttpError(f"Сетевая ошибка ({type(exc).__name__}): {url}")
                last_exc.__cause__ = exc
            else:
                if resp.status_code == 429 or resp.status_code >= 500:
                    last_exc = HttpError(f"HTTP {resp.status_code}: {url}", resp.status_code, url)
                elif resp.status_code >= 400:
                    raise HttpError(f"HTTP {resp.status_code}: {url}", resp.status_code, url)
                else:
                    return resp
            attempt += 1
            if attempt <= self.max_retries:
                self._sleep(min(1.5 * attempt, 4))
        raise last_exc or HttpError(f"Запрос не удался: {url}")

    def get_text(self, url: str, **kwargs: Any) -> str:
        resp = self.get(url, **kwargs)
        return resp.text

    def get_json(self, url: str, **kwargs: Any) -> Any:
        resp = self.get(url, **kwargs)
        try:
            return resp.json()
        except ValueError as exc:
            raise HttpError(f"Некорректный JSON от {url}") from exc

    def close(self) -> None:
        self._client.close()
