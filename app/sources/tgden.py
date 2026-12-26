"""tgden.com public Telegram catalog (free, no API key).

REST endpoint: GET https://tgden.com/api/catalog?q=...&type=channel&limit=N
Used as cheap reconnaissance before TGStat. Hourly budget is enforced locally.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Any, Callable

from .common import Candidate, SourceError
from .http import HttpClient

API_URL = "https://tgden.com/api/catalog"


class TgdenSource:
    name = "tgden"
    title = "tgden — публичный каталог Telegram"

    def __init__(
        self,
        http: HttpClient,
        *,
        min_interval: float = 0.5,
        hourly_limit: int = 240,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.http = http
        self.min_interval = min_interval
        self.hourly_limit = hourly_limit
        self._clock = clock
        self._sleep = sleep
        self._calls: deque[float] = deque()
        self._last_call = 0.0

    def _throttle(self) -> None:
        now = self._clock()
        while self._calls and now - self._calls[0] > 3600:
            self._calls.popleft()
        if len(self._calls) >= self.hourly_limit:
            wait = max(0.0, 3600 - (now - self._calls[0]))
            raise SourceError(f"tgden: исчерпан лимит {self.hourly_limit} запросов/час, пауза {int(wait)}с")
        wait = self.min_interval - (now - self._last_call)
        if wait > 0:
            self._sleep(wait)
            now = self._clock()
        self._calls.append(now)
        self._last_call = now

    def search(self, query: str, limit: int = 20, entity_type: str = "channel") -> list[Candidate]:
        query = (query or "").strip()
        if not query:
            return []
        self._throttle()
        try:
            data = self.http.get_json(
                API_URL,
                params={"q": query, "type": entity_type, "limit": max(1, min(limit, 50))},
                headers={"Accept": "application/json"},
            )
        except Exception as exc:  # noqa: BLE001
            raise SourceError(f"tgden недоступен: {exc}") from exc
        items = data.get("items") if isinstance(data, dict) else None
        if not isinstance(items, list):
            raise SourceError("tgden вернул неожиданный формат ответа")
        candidates: list[Candidate] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            if item.get("is_private"):
                continue
            username = (item.get("username") or "").strip().lstrip("@")
            if not username:
                continue
            title = (item.get("title") or username).strip()
            description = (
                item.get("description_ai_summary")
                or item.get("description")
                or ""
            ).strip()
            subscribers = item.get("subscribers_count")
            if subscribers is None:
                subscribers = item.get("members_count")
            try:
                subscribers = int(subscribers) if subscribers is not None else None
            except (TypeError, ValueError):
                subscribers = None
            candidates.append(
                Candidate(
                    source="tgden",
                    source_id=str(item.get("id") or username),
                    name=title,
                    description=description,
                    tg_username=username,
                    subscribers=subscribers,
                    url=f"https://t.me/{username}",
                    source_title=self.title,
                    raw={
                        "tgden": item,
                        "query": query,
                    },
                    sources=[
                        {
                            "type": "tgden",
                            "title": f"tgden: {title}",
                            "url": f"https://t.me/{username}",
                        }
                    ],
                )
            )
        return candidates
