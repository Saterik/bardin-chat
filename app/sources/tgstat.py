"""TGStat API source (paid, optional). Requires TGSTAT_API_TOKEN in local config."""

from __future__ import annotations

from typing import Any

from .common import Candidate, SourceError
from .http import HttpClient

API_URL = "https://api.tgstat.ru/channels/search"


class TgstatSource:
    name = "tgstat"
    title = "TGStat"

    def __init__(self, http: HttpClient, token: str = ""):
        self.http = http
        self.token = (token or "").strip()

    @property
    def configured(self) -> bool:
        return bool(self.token)

    def search(self, query: str, limit: int = 20) -> list[Candidate]:
        if not self.token:
            return []
        query = (query or "").strip()
        if not query:
            return []
        try:
            data = self.http.get_json(
                API_URL,
                params={
                    "token": self.token,
                    "q": query,
                    "limit": max(1, min(limit, 100)),
                    "country": "ru",
                    "language": "ru",
                },
            )
        except Exception as exc:  # noqa: BLE001
            # Never include the token in error text.
            raise SourceError(f"TGStat недоступен: {type(exc).__name__}") from exc
        if not isinstance(data, dict):
            raise SourceError("TGStat вернул неожиданный формат ответа")
        if data.get("status") == "error":
            err = data.get("error") or {}
            raise SourceError(f"TGStat ошибка: {err.get('code', 'unknown')}")
        items: Any = (data.get("response") or {}).get("items") or []
        candidates: list[Candidate] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            username = (item.get("username") or "").strip().lstrip("@")
            if not username:
                continue
            title = (item.get("title") or username).strip()
            description = (item.get("about") or item.get("description") or "").strip()
            participants = item.get("participants_count") or item.get("members_count")
            try:
                subscribers = int(participants) if participants is not None else None
            except (TypeError, ValueError):
                subscribers = None
            candidates.append(
                Candidate(
                    source="tgstat",
                    source_id=str(item.get("id") or username),
                    name=title,
                    description=description,
                    tg_username=username,
                    subscribers=subscribers,
                    url=f"https://t.me/{username}",
                    source_title=self.title,
                    raw={"tgstat": item, "query": query},
                    sources=[
                        {
                            "type": "tgstat",
                            "title": f"TGStat: {title}",
                            "url": f"https://t.me/{username}",
                        }
                    ],
                )
            )
        return candidates
