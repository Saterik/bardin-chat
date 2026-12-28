"""Public t.me pages: channel/user validation and contact extraction over plain HTTP.

Telegram accounts are never used here, so validation cannot trigger FloodWait.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from bs4 import BeautifulSoup

from ..db import normalize_username
from .http import HttpError, HttpClient

_GENERIC_TITLE = "Telegram – a new era of messaging"
_MENTION_RE = re.compile(r"@([A-Za-z][A-Za-z0-9_]{3,31})")
_SUFFIX_RE = re.compile(
    r"(\d[\d\s\u00a0\u202f.,]*)\s*(тыс[а-я]*|млн|млрд|k|m|b|к|м)?", re.I
)


def parse_count(text: str | None) -> int | None:
    """Parse '9.62M', '5 400', '5,4 тыс.', '1.2K' into an integer."""
    if not text:
        return None
    s = str(text).lower().replace("\xa0", " ").replace("\u202f", " ")
    m = _SUFFIX_RE.search(s)
    if not m:
        return None
    raw = m.group(1).replace(" ", "")
    suffix = (m.group(2) or "").lower()
    if not raw:
        return None
    mult = 1
    if suffix.startswith(("k", "к", "тыс")):
        mult = 1_000
    elif suffix.startswith(("m", "млн", "м")):
        mult = 1_000_000
    elif suffix.startswith(("b", "млрд")):
        mult = 1_000_000_000
    try:
        if mult > 1 and ("," in raw or "." in raw):
            num = float(raw.replace(",", "."))
        elif mult > 1:
            num = float(raw)
        else:
            # Plain integer may contain thousands separators: "5 400", "5,400", "5.400"
            cleaned = raw.replace(",", "").replace(".", "")
            num = float(cleaned)
    except ValueError:
        return None
    return int(num * mult)


@dataclass
class TmeProfile:
    username: str
    kind: str = "unknown"  # channel | user | bot | group | dead | unknown
    title: str = ""
    description: str = ""
    subscribers: int | None = None
    posts: list[dict[str, Any]] = field(default_factory=list)
    links: list[str] = field(default_factory=list)
    mentions: list[str] = field(default_factory=list)
    is_alive: bool = False
    url: str = ""

    @property
    def posts_text(self) -> str:
        return "\n".join(p.get("text", "") for p in self.posts if p.get("text"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "username": self.username,
            "kind": self.kind,
            "title": self.title,
            "description": self.description,
            "subscribers": self.subscribers,
            "posts": self.posts,
            "links": self.links,
            "mentions": self.mentions,
            "is_alive": self.is_alive,
            "url": self.url,
        }


def _clean_text(node: Any) -> str:
    if node is None:
        return ""
    text = node.get_text(" ", strip=True)
    return re.sub(r"\s+", " ", text).strip()


def parse_tme_page(html: str, username: str = "") -> TmeProfile:
    """Parse a public t.me page (either /s/<name> preview or /<name> profile)."""
    soup = BeautifulSoup(html or "", "html.parser")
    profile = TmeProfile(username=normalize_username(username) or "")
    og_title = soup.find("meta", attrs={"property": "og:title"})
    og_desc = soup.find("meta", attrs={"property": "og:description"})
    title = (og_title.get("content") if og_title else "") or ""
    description = (og_desc.get("content") if og_desc else "") or ""
    title = title.strip()
    description = description.strip()

    channel_title = _clean_text(soup.select_one(".tgme_channel_info_header_title"))
    page_title = _clean_text(soup.select_one(".tgme_page_title"))
    channel_desc = _clean_text(soup.select_one(".tgme_channel_info_description"))
    page_desc = _clean_text(soup.select_one(".tgme_page_description"))
    page_extra = _clean_text(soup.select_one(".tgme_page_extra"))
    action = _clean_text(soup.select_one(".tgme_page_action"))

    if not title:
        title = channel_title or page_title
    if not description:
        description = channel_desc or page_desc or page_extra

    counters = soup.select(".tgme_channel_info_counter")
    subscribers: int | None = None
    for counter in counters:
        ctype = _clean_text(counter.select_one(".counter_type")).lower()
        cval = _clean_text(counter.select_one(".counter_value"))
        if "subscriber" in ctype or "подписчик" in ctype or (subscribers is None and not ctype):
            subscribers = parse_count(cval)
            if subscribers is not None:
                break
    if subscribers is None and page_extra and any(
        w in page_extra.lower() for w in ("subscriber", "подписчик", "member", "участник")
    ):
        subscribers = parse_count(page_extra)

    posts: list[dict[str, Any]] = []
    for block in soup.select(".tgme_widget_message"):
        text_node = block.select_one(".tgme_widget_message_text")
        if text_node is None:
            continue
        text = _clean_text(text_node)
        if not text:
            continue
        time_node = block.select_one("time[datetime]")
        views_node = block.select_one(".tgme_widget_message_views")
        post_id = block.get("data-post") or ""
        block_cls = " ".join(block.get("class") or []).lower()
        posts.append(
            {
                "id": post_id,
                "text": text,
                "date": time_node.get("datetime") if time_node else None,
                "views": _clean_text(views_node) or None,
                "pinned": ("pinned" in block_cls) or text.lower().startswith("закреплённое сообщение"),
            }
        )

    links: list[str] = []
    # Only take links from the channel description and posts — NOT from the
    # page footer (telegram.org/faq, t.me/durov, t.me/premium, etc.).
    content_roots = []
    for sel in (".tgme_channel_info_description", ".tgme_page_description"):
        node = soup.select_one(sel)
        if node is not None:
            content_roots.append(node)
    content_roots.extend(soup.select(".tgme_widget_message_text"))
    content_roots.extend(soup.select(".tgme_widget_message_link_preview"))
    for root in content_roots:
        anchors = list(root.select("a[href]")) if hasattr(root, "select") else []
        if getattr(root, "name", None) == "a" and root.get("href"):
            anchors.append(root)
        for a in anchors:
            href = (a.get("href") or "").strip()
            if not href or href.startswith(("#", "javascript:")):
                continue
            if href.startswith("//"):
                href = "https:" + href
            if href.startswith("/"):
                href = "https://t.me" + href
            if "telegram.org/dl" in href or "t.me/share" in href or "telegram.org/" in href:
                continue
            if href not in links:
                links.append(href)
        # URLs mentioned as plain text in the description/posts are links too.
        text = root.get_text(" ", strip=True) if hasattr(root, "get_text") else ""
        for m in re.findall(r"https?://[^\s<>\"'«»()\[\]]+", text or "", re.I):
            url = m.rstrip(".,;:!?)]}»\"'")
            if url not in links and "telegram.org/" not in url and "t.me/share" not in url:
                links.append(url)
        for m in re.findall(r"(?<![\w/])t\.me/[A-Za-z][A-Za-z0-9_]{3,31}", text or "", re.I):
            url = "https://" + m
            if url not in links:
                links.append(url)

    mentions: list[str] = []
    _tme_link_re = re.compile(r"(?:t\.me|telegram\.me)/([A-Za-z][A-Za-z0-9_]{3,31})", re.I)
    for text in [description, channel_desc, page_desc, page_extra, *[p["text"] for p in posts]]:
        for m in _MENTION_RE.findall(text or "") + _tme_link_re.findall(text or ""):
            low = m.lower()
            if low not in mentions:
                mentions.append(low)

    has_channel_info = bool(soup.select_one(".tgme_channel_info")) or bool(posts)
    has_page_title = bool(page_title or channel_title)

    generic = (not title) or title == _GENERIC_TITLE
    if generic and not has_channel_info and not has_page_title:
        profile.kind = "dead"
        profile.is_alive = False
        profile.title = ""
        profile.description = ""
        profile.url = f"https://t.me/{profile.username}" if profile.username else ""
        return profile

    low_extra = page_extra.lower()
    if has_channel_info:
        profile.kind = "channel"
    elif "bot" in low_extra:
        profile.kind = "bot"
    elif "send message" in action.lower() or (page_extra.startswith("@") and not subscribers):
        profile.kind = "user"
    elif "view in telegram" in action.lower() or "group" in low_extra or "chat" in low_extra:
        profile.kind = "group" if not subscribers else "channel"
    elif "subscriber" in low_extra or "подписчик" in low_extra:
        profile.kind = "channel"
    else:
        profile.kind = "unknown"

    profile.title = title or channel_title or page_title
    profile.description = description or channel_desc or page_desc
    profile.subscribers = subscribers
    profile.posts = posts
    profile.links = links
    profile.mentions = mentions
    profile.is_alive = True
    profile.url = f"https://t.me/{profile.username}" if profile.username else ""
    return profile


def fetch_tme(http: HttpClient, username: str) -> TmeProfile:
    """Validate a public username via t.me/s/<name> (channel preview) or t.me/<name>."""
    u = normalize_username(username)
    if not u:
        return TmeProfile(username="", kind="dead", is_alive=False)
    preview_html = ""
    try:
        preview_html = http.get_text(f"https://t.me/s/{u}")
    except HttpError:
        preview_html = ""
    profile = parse_tme_page(preview_html, u)
    if profile.kind == "channel" and profile.is_alive:
        return profile
    # Fall back to the profile page: distinguishes users/bots from dead usernames.
    page_html = ""
    try:
        page_html = http.get_text(f"https://t.me/{u}")
    except HttpError:
        pass
    page_profile = parse_tme_page(page_html, u)
    if page_profile.is_alive:
        # Merge any useful preview fields (e.g. subscribers) into the profile page result.
        if profile.subscribers and not page_profile.subscribers:
            page_profile.subscribers = profile.subscribers
        if profile.posts and not page_profile.posts:
            page_profile.posts = profile.posts
        for link in profile.links:
            if link not in page_profile.links:
                page_profile.links.append(link)
        return page_profile
    return profile if profile.is_alive else page_profile


def tme_username_from_url(url: str | None) -> str | None:
    """Extract a username from t.me/<username> or t.me/s/<username> links."""
    if not url:
        return None
    try:
        parsed = urlparse(url if "://" in url else "https://" + url)
    except ValueError:
        return None
    host = (parsed.hostname or "").lower()
    if host not in {"t.me", "telegram.me", "www.t.me"}:
        return None
    parts = [p for p in parsed.path.split("/") if p]
    if not parts:
        return None
    if parts[0] == "s" and len(parts) > 1:
        parts = parts[1:]
    username = parts[0]
    if username.startswith("+") or username in {"joinchat", "c", "addstickers", "proxy"}:
        return None
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{3,31}", username):
        return None
    return username
