"""Lead enrichment: collect evidence about an expert from public sources.

No LLM is used here on purpose: we only record verifiable data (links, metrics,
texts, prices) and store it as evidence for the analyst step. Direct contact
selection validates Telegram usernames via public t.me pages (HTTP only).
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup

from .db import domain_of, normalize_username, now_iso
from .sources.common import SourceError
from .sources.infohit import parse_infohit_company
from .sources.tme import TmeProfile, fetch_tme, tme_username_from_url
from .sources.websearch import DuckDuckGoSource

NO_DATA = "данных нет"

SOCIAL_HOSTS: list[tuple[str, tuple[str, ...]]] = [
    ("telegram", ("t.me", "telegram.me", "telegram.dog")),
    ("vk", ("vk.com", "vk.ru", "m.vk.com")),
    ("youtube", ("youtube.com", "youtu.be", "m.youtube.com")),
    ("instagram", ("instagram.com",)),
    ("tiktok", ("tiktok.com",)),
    ("rutube", ("rutube.ru",)),
    ("dzen", ("dzen.ru", "zen.yandex.ru")),
    ("ok", ("ok.ru",)),
    ("max", ("max.ru", "max.me", "web.max.ru")),  # TODO: уточнить все форматы ссылок MAX (наблюдаются max.ru/<name> и max.ru/u/<id>)
    ("facebook", ("facebook.com", "fb.com")),
    ("boosty", ("boosty.to",)),
    ("teletype", ("teletype.in",)),
]

AGGREGATOR_DOMAINS = {
    "yoloco.io", "tgstat.ru", "tgstat.com", "telemetr.io", "telemetr.me", "tlgrm.ru",
    "telegramchannels.me", "t.me", "telegram.me", "smart-lab.ru", "b17.ru", "info-hit.ru",
    "vc.ru", "habr.com", "wikipedia.org", "ru.wikipedia.org", "wildberries.ru", "ozon.ru",
    "litres.ru", "ridero.ru", "avito.ru", "rusprofile.ru", "checko.ru", "list-org.com",
    "zachestnyibiznes.ru", "spark-interfax.ru", "sbis.ru", "2gis.ru", "yandex.ru",
    "zen.yandex.ru", "google.com", "youtube.com", "youtu.be", "vk.com", "instagram.com",
    "tiktok.com", "rutube.ru", "ok.ru", "facebook.com", "dzen.ru", "max.ru", "teletype.in",
    "boosty.to", "pikabu.ru", "vc.com", "forbes.ru", "rbc.ru", "kommersant.ru", "vedomosti.ru",
    "banki.ru", "sravni.ru", "finam.ru", "moex.com", "tinkoff.ru", "alfabank.ru",
    "telegram.org", "core.telegram.org", "sur.ly", "tgpoisk.com", "telegram.menu",
    "telegram-store.com", "tlgrm.eu", "telemetr.org", "brand analytics.ru", "liveinternet.ru",
    "similarweb.com", "rusprofile.ru", "vbr.ru", "beboss.ru", "klerk.ru", "kontur.ru",
    "vkvideo.ru", "ok.ru", "tvgram.ru", "teletop.org", "24smi.org", "hubspeakers.ru",
    "psyradar.com", "ru.psyradar.com",
}

IGNORED_TELEGRAM_USERNAMES = {
    "durov", "telegram", "telegramtips", "premium", "premiumbot", "telegrambot",
    "support", "spam", "spambot", "telegrampassport", "wallet", "botfather",
    "username_bot", "tg", "telegram_ru",
}

_URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"'«»()\[\]{}]+", re.I)
_BARE_TME_RE = re.compile(r"(?<![\w/])(?:t\.me|telegram\.me)/[A-Za-z][A-Za-z0-9_]{3,31}", re.I)
_MENTION_RE = re.compile(r"(?<![\w@])@([A-Za-z][A-Za-z0-9_]{3,31})")
_EMOJI_RE = re.compile(
    "[" "\U0001F000-\U0001FAFF" "\U00002600-\U000027BF" "\U0001F1E6-\U0001F1FF" "\u200d\uFE0F" "]",
    flags=re.UNICODE,
)
_PRICE_RE = re.compile(
    r"(?:от\s+)?\d[\d\s\u00a0\u202f]{1,9}\s*(?:₽|руб(?:\.|лей|ля)?|rub|rur|р\.)"
    r"|(?:\$|€)\s?\d[\d\s.,]{1,9}"
    r"|\d[\d\s.,]{1,9}\s*(?:\$|€|usd|eur)",
    re.I,
)
_ROLE_PREFIX_RE = re.compile(
    r"^(?:психолог|психотерапевт|коуч|трейдер|эксперт|астролог|таролог|нумеролог|нутрициолог|"
    r"фитнес[- ]тренер|тренер|юрист|бухгалтер|маркетолог|продюсер|врач|диетолог|мастер|"
    r"онлайн[- ]школа|школа|институт|академия|центр|студия|клуб)\s+",
    re.I,
)
_CONTACT_KEYWORDS = (
    "связь", "связаться", "написать", "пишите", "писать", "личк", "контакт", "автор",
    "основател", "по всем вопросам", "сотрудничеств", "предложен", "обратная связь",
    "телеграм", "telegram", "тг", "личный",
)
_SERVICE_WORDS = ("менеджер", "админ", "поддержк", "помощник", "куратор", "бот", "bot", "рекрут")
_INTERNAL_PAGE_HINTS = (
    "about", "o-nas", "o-proekte", "catalog", "katalog", "course", "kurs", "product", "uslugi",
    "tarif", "price", "club", "school", "shop", "program", "obuchenie", "onlajn", "online",
    "services", "magazin", "ceny", "stoimost", "pricing",
)
_GENERIC_NAME_WORDS = {
    "психолог", "психология", "психологии", "психотерапевт", "коуч", "тренер", "фитнес",
    "эксперт", "эксперты", "онлайн", "школа", "школы", "институт", "академия", "центр",
    "студия", "клуб", "канал", "официальный", "сайт", "курс", "курсы", "обучение", "отзывы",
    "проект", "блог", "блогер", "мастер", "академия", "университет", "компания", "агентство",
    "наставник", "преподаватель", "врач", "диетолог", "нутрициолог", "астролог", "таролог",
    "нумеролог", "эзотерик", "маркетолог", "продюсер", "предприниматель", "инвестор", "трейдер",
}


def significant_name_tokens(name: str | None) -> list[str]:
    """Distinctive words of a person/project name for relevance filtering."""
    if not name:
        return []
    text = clean_name(name).lower().replace("ё", "е")
    tokens = [t for t in re.findall(r"[a-zа-я0-9]{3,}", text) if t not in _GENERIC_NAME_WORDS]
    return list(dict.fromkeys(tokens))


def is_relevant_result(text: str, tokens: list[str]) -> bool:
    """All distinctive name tokens must appear in the result (title/snippet/url)."""
    if not tokens:
        return True
    low = (text or "").lower().replace("ё", "е")
    return all(tok in low for tok in tokens)


def extract_urls(text: str | None) -> list[str]:
    """Return normalized URLs found in text (including bare t.me links)."""
    if not text:
        return []
    found: list[str] = []
    for m in _URL_RE.finditer(text):
        url = m.group(0).rstrip(".,;:!?)]}»\"'")
        if url.startswith("www."):
            url = "https://" + url
        if url not in found:
            found.append(url)
    for m in _BARE_TME_RE.finditer(text):
        url = "https://" + m.group(0)
        if url not in found:
            found.append(url)
    return found


def clean_name(title: str | None) -> str:
    if not title:
        return ""
    text = _EMOJI_RE.sub("", str(title))
    text = re.sub(r"\s+", " ", text).strip(" -—|•·:,")
    return text[:120]


def search_name(title: str | None) -> str:
    """Name used for web queries: first meaningful part of a channel title."""
    cleaned = clean_name(title)
    if not cleaned:
        return ""
    for sep in ("|", " — ", " – ", " • "):
        if sep in cleaned:
            first = cleaned.split(sep, 1)[0].strip()
            if len(first) >= 4:
                return first
    return cleaned


def greeting_name(name: str | None) -> str:
    text = clean_name(name).strip("«»\"'")
    text = _ROLE_PREFIX_RE.sub("", text).strip("«»\"' ")
    return text or clean_name(name)


def classify_url(url: str) -> tuple[str, str]:
    """Return (kind, canonical_url). kind: social type | website | aggregator | other."""
    if not url:
        return "other", ""
    url = url.strip().rstrip(".,;:!?)]}»\"'")
    if url.startswith("//"):
        url = "https:" + url
    if not url.startswith("http"):
        if url.startswith("www.") or "." in url.split("/")[0]:
            url = "https://" + url
        else:
            return "other", url
    try:
        parsed = urlparse(url)
    except ValueError:
        return "other", url
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    if not host:
        return "other", url
    for kind, hosts in SOCIAL_HOSTS:
        if host in hosts or any(host.endswith("." + h) for h in hosts):
            path = parsed.path.rstrip("/")
            low_path = path.lower()
            if kind == "telegram":
                u = tme_username_from_url(url)
                if not u or u.lower() in IGNORED_TELEGRAM_USERNAMES:
                    return "other", url
                return "telegram", f"https://t.me/{u}"
            if kind == "youtube":
                # Only channels/profiles are socials; individual videos are noise.
                if host == "youtu.be" or any(
                    low_path.startswith(p) for p in ("/watch", "/shorts", "/embed", "/live", "/playlist")
                ):
                    return "other", url
                parts = [p for p in path.split("/") if p]
                if not parts:
                    return "other", url
                first = parts[0]
                if first.startswith("@"):
                    return kind, f"https://www.youtube.com/{first}"
                if first in {"channel", "c", "user"} and len(parts) > 1:
                    return kind, f"https://www.youtube.com/{first}/{parts[1]}"
                return "other", url
            if kind == "rutube":
                if any(low_path.startswith(p) for p in ("/video", "/shorts", "/play", "/live", "/embed")):
                    return "other", url
                if not low_path:
                    return "other", url
                return kind, f"https://rutube.ru{path}"
            if kind == "instagram":
                if any(low_path.startswith(p) for p in ("/p/", "/reel/", "/tv/", "/stories/", "/explore/")):
                    return "other", url
                parts = [p for p in path.split("/") if p]
                if not parts:
                    return "other", url
                return kind, f"https://www.instagram.com/{parts[0]}"
            if kind == "tiktok":
                m = re.match(r"^/@([A-Za-z0-9_.]+)", path)
                if not m:
                    return "other", url
                return kind, f"https://www.tiktok.com/@{m.group(1)}"
            if kind == "vk":
                parts = [p for p in path.split("/") if p]
                if not parts:
                    return "other", url
                if parts[0].lower().startswith(
                    ("wall", "video", "photo", "doc", "feed", "im", "away", "write", "topic", "market", "clip", "story")
                ):
                    return "other", url
                return kind, f"https://vk.com/{parts[0]}"
            if not path:
                return "other", url
            return kind, f"https://{host}{path}"
    if host in AGGREGATOR_DOMAINS or any(host.endswith("." + d) for d in AGGREGATOR_DOMAINS):
        return "aggregator", url
    return "website", url


_NON_EXPERT_STRONG_RE = re.compile(
    r"(?i)(?:\bбанк\b|\bбанка\b|\bбанком\b|сбербанк|сбер\b|альфа[- ]?банк|альфа[- ]?инвест|"
    r"alfa[- ]?bank|alfa[- ]?capital|втб\b|тинькофф|т[- ]?банк|газпромбанк|росбанк|промсвязьбанк|\bпсб\b|"
    r"совкомбанк|райффайзен|россельхозбанк|московский кредитный банк|\bмкб\b|открытие брокер|\bброкер\b|"
    r"управляющая компания|инвестиционная компания|финансовая компания|страховая компания|"
    r"микрофинансовая|ломбард|биржа|мосбиржа|moex|\bбкс\b|\bфинам\b|\bатон\b|арсагера|доходъ|"
    r"кит финанс|\bвелес\b|\bцерера\b|лермонтов|холдинг|корпорац|\bпао\b|\bоао\b|\bзао\b|\bооо\b|\bао\b|"
    r"группа компаний|\bгк\b|министерство|ведомство|администрация|правительство)",
)
_NON_EXPERT_PREFIX_RE = re.compile(
    r"(?i)^\s*(?:институт|университет|академия|ассоциация|палата|фонд|министерство|ведомство|"
    r"администрация|правительство|школа|онлайн[- ]школа|учебный центр|центр)\b",
)


def is_non_expert_organization(lead: dict[str, Any]) -> bool:
    """True for banks/brokers/companies/institutions that are not individual experts."""
    parts: list[str] = [str(lead.get("name") or "")]
    activity = str(lead.get("activity") or "")
    if activity and activity.lower() != NO_DATA:
        parts.append(activity[:300])
    raw = lead.get("raw") or {}
    evidence = raw.get("evidence") if isinstance(raw.get("evidence"), dict) else {}
    tme = evidence.get("tme") if isinstance(evidence.get("tme"), dict) else {}
    if tme:
        parts.append(str(tme.get("title") or ""))
        parts.append(str(tme.get("description") or "")[:500])
    candidate = raw.get("candidate") if isinstance(raw.get("candidate"), dict) else {}
    if candidate:
        parts.append(str(candidate.get("name") or ""))
        parts.append(str(candidate.get("description") or "")[:500])
    text = " ".join(p for p in parts if p).strip()
    if not text:
        return False
    if _NON_EXPERT_STRONG_RE.search(text):
        return True
    # Weak org markers (institute/university/academy) only if the card/title itself
    # starts with them: «Артём Тарасов | Трейдинг Академия» is a person, not an org.
    lead_name = str(lead.get("name") or "").strip()
    tme_title = str(tme.get("title") or "").strip() if tme else ""
    return bool(_NON_EXPERT_PREFIX_RE.match(lead_name) or _NON_EXPERT_PREFIX_RE.match(tme_title))


def extract_prices(text: str | None) -> list[str]:
    if not text:
        return []
    prices: list[str] = []
    for m in _PRICE_RE.finditer(text):
        p = re.sub(r"\s+", " ", m.group(0)).strip()
        if p not in prices:
            prices.append(p)
        if len(prices) >= 15:
            break
    return prices


def _context_around(text: str, needle: str, radius: int = 90) -> str:
    low = text.lower()
    idx = low.find(needle.lower())
    if idx < 0:
        return ""
    return low[max(0, idx - radius): idx + len(needle) + radius]


def _is_service_username(username: str, context: str) -> bool:
    u = username.lower()
    if u.endswith("bot"):
        return True
    if any(w in u for w in ("admin", "manager", "support", "help", "moder", "reklama", "ads")):
        return True
    return any(w in context for w in _SERVICE_WORDS)


def _normalize_price_token(token: str) -> str:
    return re.sub(r"\s+", "", token.lower().replace("\u00a0", ""))


class Enricher:
    def __init__(self, db, http, settings, websearch: DuckDuckGoSource | None = None, tg_runtime=None):
        self.db = db
        self.http = http
        self.settings = settings
        self.websearch = websearch or DuckDuckGoSource(http)
        self.tg_runtime = tg_runtime

    # ------------------------------------------------------------------ website
    def fetch_website(self, url: str, max_pages: int = 3) -> dict[str, Any] | None:
        if not url:
            return None
        try:
            html = self.http.get_text(url)
        except Exception:  # noqa: BLE001
            return None
        result = self._parse_page(html, url)
        pages = [url]
        texts = [result["text"]]
        links = list(result["links"])
        prices = list(result["prices"])
        if "info-hit.ru" in url:
            info = parse_infohit_company(html)
            if info.get("description") and len(info["description"]) > len(result["description"]):
                result["description"] = info["description"]
            for link in info.get("links", []):
                if link not in links:
                    links.append(link)
        # Follow a couple of internal product/about pages for prices and facts.
        base_host = domain_of(url)
        internal: list[str] = []
        for link in result["links"]:
            if domain_of(link) != base_host or link.rstrip("/") == url.rstrip("/"):
                continue
            low = link.lower()
            if any(h in low for h in _INTERNAL_PAGE_HINTS) and link not in internal:
                internal.append(link)
            if len(internal) >= max_pages - 1:
                break
        for link in internal:
            try:
                sub_html = self.http.get_text(link)
            except Exception:  # noqa: BLE001
                continue
            sub = self._parse_page(sub_html, link)
            pages.append(link)
            if len("\n".join(texts)) < 9000:
                texts.append(sub["text"][:3500])
            for l in sub["links"]:
                if l not in links:
                    links.append(l)
            for p in sub["prices"]:
                if p not in prices:
                    prices.append(p)
        text = re.sub(r"\s+", " ", "\n".join(texts)).strip()[:10000]
        return {
            "url": url,
            "title": result["title"],
            "description": result["description"],
            "text": text,
            "links": links[:80],
            "prices": prices[:20],
            "pages": pages,
        }

    @staticmethod
    def _parse_page(html: str, url: str) -> dict[str, Any]:
        soup = BeautifulSoup(html or "", "html.parser")
        title = ""
        if soup.title:
            title = soup.title.get_text(" ", strip=True)
        og = soup.find("meta", attrs={"property": "og:title"})
        if og and og.get("content"):
            title = og.get("content", "").strip()
        description = ""
        meta_desc = soup.find("meta", attrs={"name": "description"}) or soup.find(
            "meta", attrs={"property": "og:description"}
        )
        if meta_desc and meta_desc.get("content"):
            description = meta_desc.get("content", "").strip()
        links: list[str] = []
        for a in soup.select("a[href]"):
            href = (a.get("href") or "").strip()
            if not href or href.startswith(("#", "javascript:", "mailto:", "tel:")):
                continue
            absolute = urljoin(url, href)
            if absolute.startswith(("http://", "https://")) and absolute not in links:
                links.append(absolute)
        for tag in soup(["script", "style", "noscript", "svg", "template"]):
            tag.decompose()
        text = re.sub(r"\s+", " ", soup.get_text(" ", strip=True)).strip()
        prices = extract_prices(text)
        return {
            "title": title,
            "description": description,
            "text": text[:6000],
            "links": links[:120],
            "prices": prices,
        }

    # ------------------------------------------------------------------ queries
    def build_queries(self, lead: dict[str, Any], niche_name: str) -> list[str]:
        raw_name = search_name(lead.get("name")) or ""
        short_name = greeting_name(raw_name).strip("«»\"' ") if raw_name else ""
        name = raw_name or (lead.get("tg_username") or "")
        person = short_name if len(short_name) >= 3 else name
        queries: list[str] = []
        if raw_name:
            queries.append(f'"{raw_name}" {niche_name}'.strip())
        if person:
            queries.append(f'"{person}" telegram')
            queries.append(f'"{person}" vk')
            queries.append(f'"{person}" сайт OR курс OR услуги')
        elif lead.get("tg_username"):
            queries.append(f'"{lead["tg_username"]}" telegram')
        max_q = max(1, int(getattr(self.settings, "search_max_web_queries_per_lead", 4)))
        # Keep order, drop duplicates.
        return list(dict.fromkeys(queries))[:max_q]

    # ------------------------------------------------------------------ enrich
    def enrich(self, lead_id: int) -> dict[str, Any]:
        lead = self.db.get_lead(lead_id)
        if not lead:
            raise ValueError(f"Лид #{lead_id} не найден")
        niche = self.db.get_niche(lead["niche_id"]) or {}
        niche_name = niche.get("name") or lead.get("niche_label") or ""
        raw = dict(lead.get("raw") or {})
        candidate = dict(raw.get("candidate") or {})

        evidence: dict[str, Any] = {
            "candidate": candidate,
            "tme": None,
            "search_results": [],
            "website": None,
            "contact_candidates": [],
            "enriched_at": now_iso(),
        }

        # 1. Validate the Telegram channel/user via public t.me pages (HTTP only).
        profile: TmeProfile | None = None
        tg_username = normalize_username(lead.get("tg_username"))
        if tg_username:
            try:
                profile = fetch_tme(self.http, tg_username)
                evidence["tme"] = profile.to_dict()
            except Exception:  # noqa: BLE001
                profile = None

        # 1b. If a Telegram account is connected, pull more channel posts and the
        # pinned post via MTProto (the public preview often omits pinned posts).
        if profile is not None and profile.is_alive and tg_username and self.tg_runtime is not None:
            try:
                connected = self.tg_runtime.connected_accounts() if hasattr(self.tg_runtime, "connected_accounts") else []
                fetcher = getattr(self.tg_runtime, "fetch_channel_posts", None)
                if connected and callable(fetcher):
                    extra = fetcher(tg_username, limit=25) or {}
                    pinned = list(extra.get("pinned_posts") or [])
                    fresh_posts = list(extra.get("posts") or [])
                    seen_ids: set[str] = set()
                    merged: list[dict[str, Any]] = []
                    for p in [*pinned, *fresh_posts]:
                        pid = str(p.get("id") or p.get("text") or "")[:80]
                        if not str(p.get("text") or "").strip() or pid in seen_ids:
                            continue
                        seen_ids.add(pid)
                        merged.append(p)
                    for p in profile.posts:
                        pid = str(p.get("id") or p.get("text") or "")[:80]
                        if pid in seen_ids:
                            continue
                        seen_ids.add(pid)
                        merged.append(p)
                    if merged:
                        profile.posts = merged[:35]
                        evidence["tme"] = profile.to_dict()
                    if pinned:
                        evidence["tme"]["pinned_posts"] = pinned
            except Exception as exc:  # noqa: BLE001
                raw.setdefault("tg_posts_errors", []).append(str(exc)[:200])

        # 2. Collect URLs from existing card data + t.me profile.
        url_contexts: list[tuple[str, str]] = []  # (url, where)

        def add_urls_from(text: str, where: str) -> None:
            for u in extract_urls(text):
                url_contexts.append((u, where))

        for src in lead.get("sources") or []:
            if src.get("url"):
                url_contexts.append((src["url"], "source"))
        if lead.get("website"):
            url_contexts.append((lead["website"], "candidate"))
        if profile:
            add_urls_from(profile.description, "t.me описание")
            for link in profile.links:
                url_contexts.append((link, "t.me ссылки"))
            for post in profile.posts:
                add_urls_from(post.get("text", ""), "t.me пост")

        # 3. Web search for socials, site, products and the direct contact.
        search_title = profile.title if profile and profile.title else lead.get("name")
        name_tokens = significant_name_tokens(search_title) or significant_name_tokens(lead.get("name"))
        queries = self.build_queries({**lead, "name": search_title}, niche_name)
        skipped_irrelevant = 0
        for q in queries:
            try:
                results = self.websearch.search(q, max_results=8)
            except SourceError as exc:
                raw.setdefault("search_errors", []).append(str(exc))
                continue
            for r in results:
                # Relevance guard: a result about a different person/company with a
                # similar generic word must not pollute the card (e.g. another psychologist).
                haystack = f"{r.title} {r.snippet} {r.url}"
                if name_tokens and not is_relevant_result(haystack, name_tokens):
                    skipped_irrelevant += 1
                    continue
                item = {"title": r.title, "url": r.url, "snippet": r.snippet, "query": q}
                if item not in evidence["search_results"]:
                    evidence["search_results"].append(item)
                url_contexts.append((r.url, f"поиск: {r.title} — {r.snippet}"))
                add_urls_from(r.snippet, f"поиск: {r.snippet}")
        if skipped_irrelevant:
            raw["irrelevant_results_skipped"] = skipped_irrelevant

        # 4. Choose and fetch the primary website / info page.
        classified: list[dict[str, Any]] = []

        def classify_all(contexts: list[tuple[str, str]]) -> list[dict[str, Any]]:
            out: list[dict[str, Any]] = []
            seen: set[str] = set()
            for u, where in contexts:
                kind, canon = classify_url(u)
                if not canon or kind == "other":
                    continue
                key = canon.lower()
                if key in seen:
                    # keep the most informative context (prefer bio/search over posts)
                    continue
                seen.add(key)
                out.append({"kind": kind, "url": canon, "where": where, "raw_url": u})
            return out

        classified = classify_all(url_contexts)

        website_candidates = [c for c in classified if c["kind"] == "website"]
        # Prefer a site from web search / candidate data over links scraped from
        # random channel posts; also prefer external sites over InfoHit pages.
        def _site_priority(c: dict[str, Any]) -> tuple[int, int]:
            where = c["where"]
            if where == "candidate":
                rank = 0
            elif where.startswith("поиск"):
                rank = 1
            elif where.startswith("сайт"):
                rank = 2
            else:
                rank = 3
            agg = 1 if "info-hit.ru" in c["url"] else 0
            return (rank, agg)

        website_url: str | None = None
        if website_candidates:
            website_url = sorted(website_candidates, key=_site_priority)[0]["url"]
        elif lead.get("website") and "info-hit.ru" in lead.get("website", ""):
            website_url = lead["website"]
        elif any("info-hit.ru" in (s.get("url") or "") for s in lead.get("sources") or []):
            website_url = next(s["url"] for s in lead["sources"] if "info-hit.ru" in (s.get("url") or ""))

        if website_url:
            site = self.fetch_website(website_url)
            if site:
                evidence["website"] = site
                for link in site.get("links", []):
                    url_contexts.append((link, f"сайт {website_url}"))
                # If we fetched an aggregator/info-hit page, use its external links to find the real site.
                if domain_of(website_url) == "info-hit.ru" or "info-hit.ru" in website_url:
                    classified_now = classify_all(url_contexts)
                    ext = [
                        c for c in classified_now
                        if c["kind"] == "website" and "info-hit.ru" not in c["url"]
                    ]
                    if ext and not any(c["kind"] == "website" for c in classified):
                        website_url = ext[0]["url"]
                        site2 = self.fetch_website(website_url)
                        if site2:
                            evidence["website"] = site2
                            for link in site2.get("links", []):
                                url_contexts.append((link, f"сайт {website_url}"))
            else:
                evidence["website"] = None

        classified = classify_all(url_contexts)

        # 5. Build socials list (excluding the direct-contact user account for now).
        socials: list[dict[str, Any]] = []
        social_seen: set[str] = set()

        def add_social(kind: str, url: str, title: str = "", followers: int | None = None, role: str = "") -> None:
            key = url.lower().rstrip("/")
            if key in social_seen:
                return
            social_seen.add(key)
            entry: dict[str, Any] = {"type": kind, "url": url}
            if title:
                entry["title"] = title
            if followers is not None:
                entry["followers"] = followers
            if role:
                entry["role"] = role
            socials.append(entry)

        if tg_username and profile and profile.is_alive:
            role = "channel" if profile.kind == "channel" else profile.kind
            add_social(
                "telegram",
                f"https://t.me/{tg_username}",
                title=clean_name(profile.title or lead.get("name") or tg_username),
                followers=profile.subscribers if profile.kind == "channel" else None,
                role=role,
            )
        for c in classified:
            if c["kind"] == "telegram":
                u = tme_username_from_url(c["url"])
                if not u:
                    continue
                if u != tg_username:
                    add_social("telegram", f"https://t.me/{u}", title=f"@{u}", role="channel_or_account")
            elif c["kind"] not in {"website", "aggregator"}:
                add_social(c["kind"], c["url"])

        # 6. Choose the direct contact (validated Telegram user → VK → MAX).
        excluded_usernames: set[str] = set()
        if tg_username:
            excluded_usernames.add(tg_username.lower())
        if profile and profile.kind == "channel":
            # Usernames linked from a channel are usually other channels, not the owner's DM.
            pass
        direct_profile: TmeProfile | None = None
        contact_username: str | None = None
        contact_candidates: list[dict[str, Any]] = []

        def collect_username_candidates() -> None:
            scores: dict[str, dict[str, Any]] = {}

            def consider(u: str, source: str, context: str, base: int) -> None:
                u = (u or "").lower().lstrip("@")
                if not re.fullmatch(r"[a-z][a-z0-9_]{3,31}", u):
                    return
                if u in excluded_usernames or u.endswith("bot"):
                    return
                if u in IGNORED_TELEGRAM_USERNAMES:
                    return
                ctx = (context or "").lower()
                score = base
                if any(k in ctx for k in _CONTACT_KEYWORDS):
                    score += 4
                if _is_service_username(u, ctx):
                    score -= 6
                entry = scores.setdefault(u, {"username": u, "score": 0, "sources": []})
                entry["score"] = max(entry["score"], score) + 0.1 * len(entry["sources"])
                if source not in entry["sources"]:
                    entry["sources"].append(source)

            if profile:
                for text, where, base in [
                    (profile.description, "t.me описание", 6),
                    *[(p.get("text", ""), "t.me пост", 2) for p in profile.posts],
                ]:
                    for m in _MENTION_RE.findall(text or ""):
                        consider(m, where, _context_around(text, "@" + m), base)
                    for url in extract_urls(text):
                        u = tme_username_from_url(url)
                        if u:
                            consider(u, where, _context_around(text, url), base)
                for m in profile.mentions:
                    consider(m, "t.me упоминание", profile.description, 5)
            for r in evidence["search_results"]:
                for text, where, base in [
                    (r["url"], "веб-поиск (ссылка)", 4),
                    (r["snippet"], "веб-поиск (сниппет)", 3),
                    (r["title"], "веб-поиск (заголовок)", 3),
                ]:
                    for m in _MENTION_RE.findall(text or ""):
                        consider(m, where, text, base)
                    for url in extract_urls(text):
                        u = tme_username_from_url(url)
                        if u:
                            consider(u, where, text, base)
            if evidence.get("website"):
                site_text = (evidence["website"].get("description") or "") + " " + (evidence["website"].get("text") or "")
                for url in extract_urls(site_text):
                    u = tme_username_from_url(url)
                    if u:
                        consider(u, "сайт", _context_around(site_text, url), 4)
                for m in _MENTION_RE.findall(site_text):
                    consider(m, "сайт", _context_around(site_text, "@" + m), 3)
            for c in classified:
                if c["kind"] == "telegram":
                    u = tme_username_from_url(c["url"])
                    if u:
                        consider(u, c["where"], c["where"], 3)
            return scores  # type: ignore[return-value]

        def validate_candidates(scores: dict[str, dict[str, Any]]) -> None:
            nonlocal direct_profile, contact_username
            ordered = sorted(scores.values(), key=lambda x: (-x["score"], x["username"]))
            # Direct contact may be the discovered entity itself if it is a user account.
            if profile and profile.kind == "user" and not profile.username.lower().endswith("bot"):
                contact_candidates.append(
                    {"username": profile.username, "score": 99, "kind": "user", "reason": "карточка — личный аккаунт"}
                )
                direct_profile = profile
                contact_username = profile.username.lower()
                return
            validated = 0
            for cand in ordered:
                if validated >= 5:
                    break
                u = cand["username"]
                if u in excluded_usernames:
                    continue
                validated += 1
                try:
                    p = fetch_tme(self.http, u)
                except Exception:  # noqa: BLE001
                    continue
                kind = p.kind if p.is_alive else "dead"
                entry = {
                    "username": u,
                    "score": round(cand["score"], 2),
                    "kind": kind,
                    "sources": cand["sources"],
                }
                contact_candidates.append(entry)
                if kind == "channel":
                    add_social("telegram", f"https://t.me/{u}", title=clean_name(p.title or u), followers=p.subscribers, role="channel")
                elif kind == "user" and direct_profile is None and cand["score"] >= 2:
                    direct_profile = p
                    contact_username = u
                    # Do not stop: continue to record channel info, but keep the best-scored user.
            if direct_profile is not None:
                # Add the contact as a Telegram social entry too.
                add_social(
                    "telegram",
                    f"https://t.me/{contact_username}",
                    title=clean_name(direct_profile.title or contact_username or ""),
                    role="contact",
                )

        scores = collect_username_candidates()
        if profile and profile.kind == "user":
            validate_candidates({})
        elif scores:
            validate_candidates(scores)
        evidence["contact_candidates"] = contact_candidates

        contact_type = "none"
        contact_url: str | None = None
        if contact_username and direct_profile is not None:
            contact_type = "telegram"
            contact_url = f"https://t.me/{contact_username}"
            contact_title = clean_name(direct_profile.title or contact_username or "")
            if contact_title.lower().startswith(("telegram: contact", "telegram: view", "telegram –", "telegram -")):
                contact_title = f"@{contact_username}"
            add_social("telegram", contact_url, title=contact_title, role="contact")
        else:
            vk_socials = [s for s in socials if s["type"] == "vk"]
            max_socials = [s for s in socials if s["type"] == "max"]
            if vk_socials:
                contact_type = "vk"
                contact_url = vk_socials[0]["url"]
            elif max_socials:
                contact_type = "max"
                contact_url = max_socials[0]["url"]

        # 7. Assemble card fields from evidence.
        title = clean_name((profile.title if profile and profile.is_alive else "") or lead.get("name") or "")
        if direct_profile and direct_profile.title and contact_type == "telegram":
            # A personal account title ("Andrei Chaplyuk") is usually a better name than a channel title.
            pname = clean_name(direct_profile.title)
            if 2 <= len(pname) <= 60 and not pname.lower().startswith("telegram"):
                title = pname
        if not title and tg_username:
            title = tg_username
        description = ""
        if profile and profile.is_alive and profile.description:
            description = profile.description
        if not description and evidence.get("website"):
            description = evidence["website"].get("description") or ""
        if not description:
            description = lead.get("activity") or candidate.get("description") or ""
        description = re.sub(r"\s+", " ", description).strip()[:600]

        subscribers = lead.get("subscribers")
        if profile and profile.subscribers:
            subscribers = profile.subscribers
        if subscribers is None and candidate.get("subscribers"):
            subscribers = candidate.get("subscribers")

        external_sites = [
            c for c in classified if c["kind"] == "website" and "info-hit.ru" not in c["url"]
        ]
        website_final: str | None = None
        if external_sites:
            website_final = sorted(external_sites, key=_site_priority)[0]["url"]
        elif website_url and "info-hit.ru" not in website_url:
            website_final = website_url

        # 8. Sources list.
        sources: list[dict[str, Any]] = []
        src_seen: set[str] = set()

        def add_source(entry: dict[str, Any]) -> None:
            key = (entry.get("url") or entry.get("title") or "").lower()
            if not key or key in src_seen:
                return
            src_seen.add(key)
            sources.append(entry)

        for s in lead.get("sources") or []:
            add_source(s)
        if profile and profile.is_alive:
            add_source({"type": "t.me", "title": f"Публичная страница t.me/{tg_username}", "url": f"https://t.me/{tg_username}"})
        if evidence.get("website"):
            add_source({"type": "website", "title": evidence["website"].get("title") or website_url, "url": evidence["website"].get("url")})
        for r in evidence["search_results"][:6]:
            add_source({"type": "web", "title": r["title"][:120], "url": r["url"]})

        # 9. Persist everything.
        raw["evidence"] = evidence
        raw["candidate"] = candidate
        raw["enriched_at"] = evidence["enriched_at"]
        raw["prices"] = (evidence.get("website") or {}).get("prices", [])
        raw.pop("search_errors", None)

        updates: dict[str, Any] = {
            "name": title or lead.get("name") or "",
            "activity": description or "данных нет",
            "contact_type": contact_type,
            "contact_url": contact_url,
            "socials": socials[:20],
            "website": website_final,
            "subscribers": subscribers,
            "sources": sources,
            "raw": raw,
            "last_error": None,
        }
        if contact_type == "none":
            updates["status"] = "unusable"
        updated = self.db.update_lead(lead_id, **updates)
        # Register the direct-contact username as an identity key so replies/dedupe match.
        if contact_username:
            self.db.add_lead_keys(lead_id, [f"tg:{contact_username}"])
        if contact_type == "telegram" and contact_url:
            self.db.log(
                lead_id=lead_id, session_id=lead.get("session_id"), event_type="contact_found",
                message=f"Найден прямой контакт: {contact_url}",
            )
        elif contact_type == "none":
            self.db.log(
                lead_id=lead_id, session_id=lead.get("session_id"), event_type="contact_missing",
                message=f"Контакт не найден — лид помечен как непригодный ({title or lead_id})",
                level="warn",
            )
        return updated or self.db.get_lead(lead_id)  # type: ignore[return-value]
