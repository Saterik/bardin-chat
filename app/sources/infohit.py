"""InfoHit (info-hit.ru) — catalogue of online schools and courses.

Discovery is read-only HTML parsing of the site search page. InfoHit entries
are schools/experts without a Telegram username, so enrichment looks for their
website, socials and direct contact via web search.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from .common import Candidate, SourceError
from .http import HttpClient

BASE = "https://info-hit.ru"
SEARCH_URL = "https://info-hit.ru/search/"


def parse_infohit_search(html: str, limit: int = 12) -> list[Candidate]:
    soup = BeautifulSoup(html or "", "html.parser")
    unique: dict[str, Candidate] = {}
    for a in soup.find_all("a", href=re.compile(r"^/company-")):
        href = a.get("href") or ""
        name = re.sub(r"\s+", " ", a.get_text(" ", strip=True)).strip()
        if not href or not name or len(name) < 2:
            continue
        slug = href.strip("/").removeprefix("company-")
        if slug in unique:
            continue
        # Some cards repeat the same name with rating noise; keep a clean title.
        url = urljoin(BASE, href)
        unique[slug] = Candidate(
            source="infohit",
            source_id=slug,
            name=name,
            description="",
            url=url,
            source_title="InfoHit — каталог онлайн-школ",
            raw={"infohit": {"slug": slug, "url": url, "name": name}},
            sources=[{"type": "info-hit", "title": f"InfoHit: {name}", "url": url}],
        )
        if len(unique) >= limit:
            break
    return list(unique.values())


def parse_infohit_company(html: str) -> dict[str, Any]:
    """Extract description + external links from an InfoHit company page."""
    soup = BeautifulSoup(html or "", "html.parser")
    title_node = soup.select_one("h1")
    og_desc = soup.find("meta", attrs={"property": "og:description"})
    description = ""
    if og_desc and og_desc.get("content"):
        description = og_desc.get("content", "").strip()
    if not description:
        desc_node = soup.select_one(".ih-company-description")
        if desc_node:
            description = re.sub(r"\s+", " ", desc_node.get_text(" ", strip=True))
    links: list[str] = []
    for a in soup.select("a[href]"):
        href = (a.get("href") or "").strip()
        if href.startswith("/go/") or href.startswith("/redirect"):
            continue
        if not href.startswith("http"):
            continue
        if any(x in href for x in ("info-hit.ru", "telegram.org", "t.me/IHCourseFinderBot")):
            continue
        if href not in links:
            links.append(href)
    return {
        "title": title_node.get_text(" ", strip=True) if title_node else "",
        "description": description,
        "links": links,
    }


class InfoHitSource:
    name = "infohit"
    title = "InfoHit — каталог онлайн-школ"

    def __init__(self, http: HttpClient):
        self.http = http

    def search(self, query: str, limit: int = 12) -> list[Candidate]:
        query = (query or "").strip()
        if not query:
            return []
        try:
            html = self.http.get_text(SEARCH_URL, params={"q": query})
        except Exception as exc:  # noqa: BLE001
            raise SourceError(f"InfoHit недоступен: {exc}") from exc
        return parse_infohit_search(html, limit=limit)
