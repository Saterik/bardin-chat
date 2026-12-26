"""Discovery pipeline: cheap recon → precise metrics → validation → lead cards.

Sources are queried through a deterministic list of steps. A cursor stored in
the session context checkpoint lets the agent resume after a context reset
without re-processing the same step or creating duplicate leads.
"""

from __future__ import annotations

import threading
from typing import Any

from .db import normalize_username
from .enrichment import clean_name, extract_urls
from .sources.common import Candidate, SourceError
from .sources.infohit import InfoHitSource
from .sources.tgden import TgdenSource
from .sources.tgstat import TgstatSource
from .sources.tme import TmeProfile, fetch_tme, tme_username_from_url
from .sources.websearch import DuckDuckGoSource


class SearchService:
    def __init__(
        self,
        db,
        http,
        settings,
        *,
        tgden: TgdenSource | None = None,
        tgstat: TgstatSource | None = None,
        infohit: InfoHitSource | None = None,
        websearch: DuckDuckGoSource | None = None,
    ):
        self.db = db
        self.http = http
        self.settings = settings
        self.tgden = tgden or TgdenSource(http, min_interval=settings.tgden_min_interval, hourly_limit=settings.tgden_hourly_limit)
        self.tgstat = tgstat or TgstatSource(http, token=settings.tgstat_token)
        self.infohit = infohit or InfoHitSource(http)
        self.websearch = websearch or DuckDuckGoSource(http)
        self._profile_cache: dict[str, TmeProfile] = {}
        self._cache_lock = threading.Lock()

    # ------------------------------------------------------------------ steps
    def build_steps(self, niche: dict[str, Any]) -> list[dict[str, str]]:
        keywords = [k for k in (niche.get("keywords") or []) if k and k.strip()]
        if not keywords:
            keywords = [niche.get("name") or ""]
        steps: list[dict[str, str]] = []
        for idx, kw in enumerate(keywords):
            kw = kw.strip()
            steps.append({"source": "tgden", "query": kw})
            if self.tgstat.configured:
                steps.append({"source": "tgstat", "query": kw})
            steps.append({"source": "infohit", "query": kw})
            # Web discovery is the broadest but noisiest — run it for the first two queries.
            if idx < 2:
                steps.append({"source": "websearch", "query": f"site:t.me {kw}"})
                steps.append({"source": "websearch", "query": f'"{kw}" telegram канал эксперт'})
        return steps

    # ------------------------------------------------------------------ t.me validation
    def _get_profile(self, username: str) -> TmeProfile | None:
        u = normalize_username(username)
        if not u:
            return None
        with self._cache_lock:
            cached = self._profile_cache.get(u)
        if cached is not None:
            return cached
        try:
            profile = fetch_tme(self.http, u)
        except Exception:  # noqa: BLE001
            return None
        with self._cache_lock:
            if len(self._profile_cache) > 800:
                self._profile_cache.clear()
            self._profile_cache[u] = profile
        return profile

    def _validate_telegram_candidate(self, cand: Candidate) -> tuple[bool, TmeProfile | None]:
        profile = self._get_profile(cand.tg_username or "")
        if profile is None or not profile.is_alive or profile.kind in {"dead", "bot"}:
            return False, profile
        if profile.subscribers:
            cand.subscribers = max(int(cand.subscribers or 0), int(profile.subscribers))
        elif cand.subscribers is None:
            cand.subscribers = profile.subscribers
        if profile.title and (not cand.name or cand.source == "websearch"):
            cand.name = clean_name(profile.title)
        if profile.description and not cand.description:
            cand.description = profile.description[:500]
        if cand.subscribers is not None and cand.subscribers < int(getattr(self.settings, "min_subscribers", 0)):
            return False, profile
        return True, profile

    # ------------------------------------------------------------------ discovery
    def _raw_candidates(self, source: str, query: str) -> list[Candidate]:
        if source == "tgden":
            return self.tgden.search(query, limit=15)
        if source == "tgstat":
            return self.tgstat.search(query, limit=15)
        if source == "infohit":
            return self.infohit.search(query, limit=8)
        if source == "websearch":
            results = self.websearch.search(query, max_results=10)
            out: list[Candidate] = []
            for r in results:
                urls = [r.url] + extract_urls(r.snippet)
                for url in urls:
                    username = tme_username_from_url(url)
                    if not username:
                        continue
                    out.append(
                        Candidate(
                            source="websearch",
                            source_id=username.lower(),
                            name=clean_name(r.title),
                            description=r.snippet[:400],
                            tg_username=username,
                            url=f"https://t.me/{username}",
                            source_title="Веб-поиск (DuckDuckGo)",
                            raw={"websearch": {"title": r.title, "url": r.url, "snippet": r.snippet, "query": query}},
                            sources=[{"type": "web", "title": r.title[:120], "url": r.url}],
                        )
                    )
                    break  # one candidate per search result
            return out
        return []

    def discover_batch(
        self,
        niche_id: int,
        session_id: int | None,
        *,
        limit: int = 10,
        cursor: dict[str, Any] | None = None,
        stop_event: threading.Event | None = None,
        ctx=None,
    ) -> tuple[list[int], bool]:
        """Process discovery steps until ``limit`` new leads are found or steps end.

        Returns (new_lead_ids, exhausted). Updates ``cursor`` in place and in ctx state.
        """
        niche = self.db.get_niche(niche_id)
        if not niche:
            raise ValueError(f"Ниша #{niche_id} не найдена")
        steps = self.build_steps(niche)
        cursor = cursor if cursor is not None else {}
        step_index = int(cursor.get("step", 0))
        offset = int(cursor.get("offset", 0))
        created_ids: list[int] = []
        validated_ok = 0
        validated_skip = 0

        def save_cursor() -> None:
            cursor["step"] = step_index
            cursor["offset"] = offset
            cursor["total_steps"] = len(steps)
            if ctx is not None:
                state = ctx.state.setdefault("cursor", {})
                state.update({"step": step_index, "offset": offset, "total_steps": len(steps)})

        while step_index < len(steps):
            if stop_event is not None and stop_event.is_set():
                save_cursor()
                return created_ids, False
            step = steps[step_index]
            source, query = step["source"], step["query"]
            try:
                candidates = self._raw_candidates(source, query)
            except SourceError as exc:
                self.db.log(
                    session_id=session_id, lead_id=None, event_type="source_error",
                    message=f"Источник {source} недоступен по запросу «{query}»: {exc}", level="warn",
                )
                step_index += 1
                offset = 0
                save_cursor()
                continue
            except Exception as exc:  # noqa: BLE001
                self.db.log(
                    session_id=session_id, lead_id=None, event_type="source_error",
                    message=f"Ошибка источника {source} («{query}»): {type(exc).__name__}", level="warn",
                )
                step_index += 1
                offset = 0
                save_cursor()
                continue

            step_created = 0
            while offset < len(candidates):
                if stop_event is not None and stop_event.is_set():
                    save_cursor()
                    return created_ids, False
                cand = candidates[offset]
                offset += 1
                save_cursor()
                if not cand.tg_username and source in {"tgden", "tgstat", "websearch"}:
                    continue
                profile = None
                if cand.tg_username:
                    ok, profile = self._validate_telegram_candidate(cand)
                    if not ok:
                        validated_skip += 1
                        continue
                    validated_ok += 1
                cand_dict = cand.to_dict()
                cand_dict["niche_label"] = niche["name"]
                if profile is not None:
                    # Keep the raw profile summary in candidate raw for evidence.
                    cand_dict["raw"] = {**cand_dict.get("raw", {}), "tme_validation": {
                        "kind": profile.kind,
                        "subscribers": profile.subscribers,
                        "title": profile.title,
                        "description": profile.description[:300],
                    }}
                lead_id, created = self.db.upsert_candidate(cand_dict, niche_id, session_id)
                if created:
                    created_ids.append(lead_id)
                    step_created += 1
                    self.db.log(
                        session_id=session_id, lead_id=lead_id, event_type="lead_found",
                        message=f"Найден кандидат: {cand.name or cand.tg_username or cand.source_id} "
                                f"({source}, {cand.subscribers or '—'} подписчиков)",
                    )
                    if len(created_ids) >= limit:
                        save_cursor()
                        return created_ids, False
            if step_created or validated_ok or validated_skip:
                self.db.log(
                    session_id=session_id, lead_id=None, event_type="search_step",
                    message=f"Поиск: {source} «{query}» — новых лидов: {step_created}, "
                            f"проверено: {validated_ok}, отклонено: {validated_skip}",
                )
            step_index += 1
            offset = 0
            save_cursor()

        save_cursor()
        return created_ids, True
