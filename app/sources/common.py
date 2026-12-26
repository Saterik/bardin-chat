"""Common dataclasses for discovery sources."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str = ""


@dataclass
class Candidate:
    source: str
    source_id: str = ""
    name: str = ""
    description: str = ""
    tg_username: str | None = None
    subscribers: int | None = None
    website: str | None = None
    url: str = ""
    source_title: str = ""
    raw: dict[str, Any] = field(default_factory=dict)
    sources: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "source_id": self.source_id,
            "name": self.name,
            "description": self.description,
            "tg_username": self.tg_username,
            "subscribers": self.subscribers,
            "website": self.website,
            "url": self.url,
            "source_title": self.source_title,
            "raw": self.raw,
            "sources": self.sources,
        }


class SourceError(Exception):
    """Data source is temporarily unavailable / rate-limited."""
