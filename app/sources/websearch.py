"""Free web search without API keys.

Yahoo Search (Bing-powered index, good Russian results) is the primary engine;
DuckDuckGo HTML and Bing HTML are fallbacks. Engines are queried in order and
the first non-empty result set wins. Bot-challenge pages are treated as errors
so the next engine is tried.
"""

from __future__ import annotations

import base64
import re
import time
from typing import Any, Callable
from urllib.parse import parse_qs, unquote, urlparse

from bs4 import BeautifulSoup

from .common import SearchResult, SourceError
from .http import HttpClient

DDG_HTML_URL = "https://html.duckduckgo.com/html/"
DDG_LITE_URL = "https://lite.duckduckgo.com/lite/"
YAHOO_URL = "https://search.yahoo.com/search"
BING_URL = "https://www.bing.com/search"


def _decode_ddg_url(href: str) -> str:
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    try:
        parsed = urlparse(href)
    except ValueError:
        return href
    if "duckduckgo.com" in (parsed.hostname or "") and parsed.path.startswith("/l/"):
        qs = parse_qs(parsed.query)
        if qs.get("uddg"):
            return unquote(qs["uddg"][0])
    return href


def _decode_yahoo_url(href: str) -> str:
    if not href:
        return ""
    m = re.search(r"/RU=([^/]+)/", href)
    if m:
        return unquote(m.group(1))
    if href.startswith("//"):
        return "https:" + href
    return href


def _decode_bing_url(href: str) -> str:
    if not href:
        return ""
    if "bing.com/ck/a" not in href:
        return href
    m = re.search(r"[?&]u=a1([^&]+)", href)
    if not m:
        return href
    raw = m.group(1)
    raw += "=" * (-len(raw) % 4)
    try:
        return base64.urlsafe_b64decode(raw).decode("utf-8", "replace")
    except Exception:  # noqa: BLE001
        return href


def parse_yahoo_html(html: str, max_results: int = 8) -> list[SearchResult]:
    soup = BeautifulSoup(html or "", "html.parser")
    results: list[SearchResult] = []
    seen: set[str] = set()
    for block in soup.select("div.algo"):
        classes = " ".join(block.get("class") or []).lower()
        if "algo-ad" in classes or "ads" in classes.split():
            continue
        a = block.select_one("h3 a") or block.select_one("a[href]")
        if not a:
            continue
        url = _decode_yahoo_url((a.get("href") or "").strip())
        title = a.get_text(" ", strip=True)
        if not url.startswith(("http://", "https://")) or not title:
            continue
        if any(x in url for x in ("search.yahoo.com", "r.search.yahoo.com", "yahoo.com/search")):
            continue
        if url in seen:
            continue
        seen.add(url)
        sn = block.select_one(".compText") or block.select_one(".fc-falcon") or block.select_one("p")
        snippet = sn.get_text(" ", strip=True) if sn else ""
        results.append(SearchResult(title=title, url=url, snippet=snippet))
        if len(results) >= max_results:
            break
    return results


def parse_ddg_html(html: str, max_results: int = 8) -> list[SearchResult]:
    soup = BeautifulSoup(html or "", "html.parser")
    results: list[SearchResult] = []
    seen: set[str] = set()
    for block in soup.select("div.result"):
        classes = " ".join(block.get("class") or [])
        if "result--ad" in classes:
            continue
        a = block.select_one("a.result__a")
        if not a:
            continue
        url = _decode_ddg_url(a.get("href") or "")
        title = a.get_text(" ", strip=True)
        if not url or not title or url in seen:
            continue
        seen.add(url)
        snippet_node = block.select_one(".result__snippet")
        snippet = snippet_node.get_text(" ", strip=True) if snippet_node else ""
        results.append(SearchResult(title=title, url=url, snippet=snippet))
        if len(results) >= max_results:
            break
    return results


def parse_ddg_lite(html: str, max_results: int = 8) -> list[SearchResult]:
    soup = BeautifulSoup(html or "", "html.parser")
    results: list[SearchResult] = []
    for a in soup.select("a.result-link"):
        url = _decode_ddg_url(a.get("href") or "")
        title = a.get_text(" ", strip=True)
        if not url or not title:
            continue
        snippet = ""
        tr = a.find_parent("tr")
        if tr:
            nxt = tr.find_next_sibling("tr")
            if nxt:
                sn = nxt.select_one(".result-snippet")
                if sn:
                    snippet = sn.get_text(" ", strip=True)
        results.append(SearchResult(title=title, url=url, snippet=snippet))
        if len(results) >= max_results:
            break
    return results


def parse_bing_html(html: str, max_results: int = 8) -> list[SearchResult]:
    soup = BeautifulSoup(html or "", "html.parser")
    results: list[SearchResult] = []
    seen: set[str] = set()
    for block in soup.select("li.b_algo"):
        a = block.select_one("h2 a") or block.select_one("a[href]")
        if not a:
            continue
        url = _decode_bing_url((a.get("href") or "").strip())
        title = a.get_text(" ", strip=True)
        if not url.startswith(("http://", "https://")) or not title or url in seen:
            continue
        seen.add(url)
        sn = block.select_one(".b_caption p") or block.select_one("p")
        snippet = sn.get_text(" ", strip=True) if sn else ""
        results.append(SearchResult(title=title, url=url, snippet=snippet))
        if len(results) >= max_results:
            break
    return results


class DuckDuckGoSource:
    """Multi-engine free web search (kept class name for backwards compatibility)."""

    name = "websearch"
    title = "Веб-поиск (Yahoo / DuckDuckGo / Bing)"

    def __init__(self, http: HttpClient, max_results: int = 8, sleep: Callable[[float], None] = time.sleep):
        self.http = http
        self.max_results = max_results
        self._sleep = sleep

    def _search_yahoo(self, query: str, limit: int) -> list[SearchResult]:
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                html = self.http.get_text(YAHOO_URL, params={"p": query})
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt == 0:
                    self._sleep(1.0)
                continue
            results = parse_yahoo_html(html, limit)
            if results:
                return results
            if "verifying" in html.lower() or "captcha" in html.lower():
                raise SourceError("Yahoo показал проверку на бота")
            return []
        raise SourceError(f"Yahoo недоступен: {last_exc}")

    def _search_ddg(self, query: str, limit: int) -> list[SearchResult]:
        html = self.http.get_text(DDG_HTML_URL, params={"q": query, "kl": "ru-ru"})
        low = html.lower()
        if "anomaly" in low or "bots use duckduckgo" in low or "challenge" in low:
            raise SourceError("DuckDuckGo заблокировал запрос (бот-проверка)")
        results = parse_ddg_html(html, limit)
        if results:
            return results
        html = self.http.get_text(DDG_LITE_URL, params={"q": query, "kl": "ru-ru"})
        low = html.lower()
        if "anomaly" in low or "bots use duckduckgo" in low:
            raise SourceError("DuckDuckGo Lite заблокировал запрос")
        return parse_ddg_lite(html, limit)

    def _search_bing(self, query: str, limit: int) -> list[SearchResult]:
        html = self.http.get_text(BING_URL, params={"q": query, "setlang": "ru"})
        low = html.lower()
        if "captcha" in low or "unusual traffic" in low:
            raise SourceError("Bing показал проверку на бота")
        return parse_bing_html(html, limit)

    def search(self, query: str, max_results: int | None = None) -> list[SearchResult]:
        query = (query or "").strip()
        if not query:
            return []
        limit = max_results or self.max_results
        errors: list[str] = []
        valid_empty = False
        for engine in (self._search_yahoo, self._search_ddg, self._search_bing):
            try:
                results = engine(query, limit)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{engine.__name__.replace('_search_', '')}: {str(exc)[:80]}")
                continue
            if results:
                return results
            valid_empty = True
        if valid_empty:
            return []
        raise SourceError("Веб-поиск недоступен: " + "; ".join(errors))

    def search_many(self, queries: list[str], max_results: int | None = None) -> list[SearchResult]:
        seen: set[str] = set()
        out: list[SearchResult] = []
        for q in queries:
            try:
                for r in self.search(q, max_results=max_results):
                    if r.url not in seen:
                        seen.add(r.url)
                        out.append(r)
            except SourceError:
                continue
        return out
