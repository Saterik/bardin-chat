"""Business analysis of a lead with strict separation of facts and hypotheses."""

from __future__ import annotations

from typing import Any

from .db import now_iso
from .enrichment import is_non_expert_organization
from .llm import LLMNotConfigured, extract_json

NO_DATA = "данных нет"


class AnalysisError(Exception):
    pass


def _str_list(value: Any, default: str = NO_DATA) -> list[str]:
    if value is None:
        return [default]
    if isinstance(value, str):
        return [value.strip()] if value.strip() else [default]
    if isinstance(value, (list, tuple)):
        out: list[str] = []
        for item in value:
            if isinstance(item, str) and item.strip():
                out.append(item.strip())
            elif isinstance(item, (int, float)):
                out.append(str(item))
            elif isinstance(item, dict):
                text = item.get("text") or item.get("name") or item.get("claim") or ""
                if str(text).strip():
                    out.append(str(text).strip())
        return out or [default]
    return [default]


def _dict_list(value: Any, first_key: str, second_key: str) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return [{"claim": NO_DATA, second_key: "—"}]
    for item in value:
        if isinstance(item, str) and item.strip():
            out.append({"claim": item.strip(), second_key: "не указан"})
        elif isinstance(item, dict):
            claim = str(item.get(first_key) or item.get("claim") or item.get("text") or "").strip()
            extra = str(item.get(second_key) or item.get("source") or item.get("basis") or "").strip()
            if claim:
                out.append({"claim": claim, second_key: extra or "не указан"})
    if not out:
        return [{"claim": NO_DATA, second_key: "—"}]
    # Collapse a lone "данных нет" placeholder.
    if all(x["claim"].lower() == NO_DATA for x in out):
        return [{"claim": NO_DATA, second_key: "—"}]
    return out


def _products(value: Any) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return out
    for item in value:
        if isinstance(item, str) and item.strip():
            out.append({"name": item.strip(), "price": "цена не указана", "evidence": ""})
        elif isinstance(item, dict):
            name = str(item.get("name") or "").strip()
            if not name:
                continue
            price = str(item.get("price") or "цена не указана").strip()
            evidence = str(item.get("evidence") or item.get("source") or "").strip()
            out.append({"name": name, "price": price or "цена не указана", "evidence": evidence})
    return out


def normalize_analysis(data: dict[str, Any]) -> dict[str, Any]:
    return {
        "activity_summary": str(data.get("activity_summary") or NO_DATA).strip() or NO_DATA,
        "monetization": _str_list(data.get("monetization")),
        "products": _products(data.get("products")),
        "marketing_tools": _str_list(data.get("marketing_tools")),
        "growth_points": _str_list(data.get("growth_points")),
        "services_we_offer": _str_list(data.get("services_we_offer")),
        "facts": _dict_list(data.get("facts"), "claim", "source"),
        "hypotheses": _dict_list(data.get("hypotheses"), "claim", "basis"),
        "missing_data": _str_list(data.get("missing_data")),
    }


def build_dossier(lead: dict[str, Any]) -> str:
    """Compact evidence pack for the analyst. Only facts from stored sources."""
    lines: list[str] = ["=== КАРТОЧКА ЭКСПЕРТА ==="]
    lines.append(f"Имя / название: {lead.get('name') or NO_DATA}")
    lines.append(f"Ниша: {lead.get('niche_label') or NO_DATA}")
    lines.append(f"Описание деятельности: {lead.get('activity') or NO_DATA}")
    lines.append(f"Прямой контакт: {lead.get('contact_url') or NO_DATA} ({lead.get('contact_type') or 'none'})")
    lines.append(f"Подписчиков: {lead.get('subscribers') if lead.get('subscribers') is not None else NO_DATA}")
    if lead.get("website"):
        lines.append(f"Сайт: {lead['website']}")
    socials = lead.get("socials") or []
    if socials:
        lines.append("Соцсети и каналы:")
        for s in socials[:12]:
            followers = f" — {s.get('followers')} подписчиков" if s.get("followers") else ""
            lines.append(f"  - {s.get('type')}: {s.get('url')}{followers}")
    products = lead.get("products") or []
    if products:
        lines.append("Ранее найденные продукты:")
        for p in products[:10]:
            lines.append(f"  - {p.get('name')} — {p.get('price')} ({p.get('source') or p.get('evidence') or ''})")
    sources = lead.get("sources") or []
    if sources:
        lines.append("Источники:")
        for s in sources[:12]:
            lines.append(f"  - {s.get('type')}: {s.get('title')} {s.get('url') or ''}".strip())

    raw = lead.get("raw") or {}
    evidence = raw.get("evidence") or {}
    tme = evidence.get("tme") or {}
    if tme:
        lines.append("\n=== TELEGRAM (публичная страница) ===")
        lines.append(f"Тип: {tme.get('kind')}; подписчиков: {tme.get('subscribers') or NO_DATA}")
        if tme.get("title"):
            lines.append(f"Заголовок: {tme['title']}")
        if tme.get("description"):
            lines.append(f"Описание: {tme['description'][:800]}")
        posts = tme.get("posts") or []
        pinned_posts = list(tme.get("pinned_posts") or [])
        if not pinned_posts:
            pinned_posts = [p for p in posts if isinstance(p, dict) and p.get("pinned")]
        pinned_texts = {(p.get("text") or "").strip() for p in pinned_posts if isinstance(p, dict)}
        if pinned_posts:
            lines.append("ЗАКРЕПЛЁННЫЕ ПОСТЫ (главный источник о продуктах и офферах, читай внимательно):")
            for p in pinned_posts[:4]:
                text = (p.get("text") or "").strip()
                if text:
                    lines.append(f"  - {text[:1500]}")
        if posts:
            lines.append("Посты ТГ Канала (читай все, там описание деятельности, продуктов и офферов):")
            shown = 0
            for p in posts:
                text = (p.get("text") or "").strip()
                if not text or text in pinned_texts:
                    continue
                lines.append(f"  - {text[:800]}")
                shown += 1
                if shown >= 20:
                    break

    website = evidence.get("website") or {}
    if website:
        lines.append("\n=== САЙТ / СТРАНИЦА ===")
        lines.append(f"URL: {website.get('url')}")
        if website.get("title"):
            lines.append(f"Заголовок: {website['title']}")
        if website.get("description"):
            lines.append(f"Описание: {website['description'][:500]}")
        if website.get("text"):
            lines.append("Текст (фрагмент): " + (website["text"] or "")[:5000])
        if website.get("prices"):
            lines.append("Найденные цены: " + "; ".join(website["prices"][:12]))

    search_results = evidence.get("search_results") or []
    if search_results:
        lines.append("\n=== РЕЗУЛЬТАТЫ ВЕБ-ПОИСКА ===")
        for r in search_results[:12]:
            lines.append(f"  - {r.get('title', '')[:120]} | {r.get('url', '')} | {(r.get('snippet') or '')[:280]}")

    if not tme and not website and not search_results:
        lines.append("\nДополнительных свидетельств нет — используй только карточку. "
                     "Если данных для вывода нет, пиши «данных нет».")

    dossier = "\n".join(lines)
    return dossier[:24000]


class AnalysisService:
    def __init__(self, db, settings):
        self.db = db
        self.settings = settings

    def fallback_analysis(self, lead_id: int, reason: str = "") -> dict[str, Any]:
        """Deterministic card-only analysis when the LLM is not configured."""
        lead = self.db.get_lead(lead_id)
        if not lead:
            raise AnalysisError(f"Лид #{lead_id} не найден")
        facts: list[dict[str, str]] = []
        if lead.get("name"):
            facts.append({"claim": f"Эксперт/проект: {lead['name']}", "source": "карточка лида"})
        if lead.get("niche_label"):
            facts.append({"claim": f"Ниша: {lead['niche_label']}", "source": "карточка лида"})
        if lead.get("activity") and lead["activity"] != NO_DATA:
            facts.append({"claim": f"Деятельность: {lead['activity'][:300]}", "source": "описание из источника"})
        if lead.get("subscribers") is not None:
            facts.append({"claim": f"Подписчиков: {lead['subscribers']}", "source": "публичные данные Telegram"})
        if lead.get("website"):
            facts.append({"claim": f"Сайт: {lead['website']}", "source": "веб-поиск"})
        for p in (lead.get("products") or [])[:5]:
            facts.append({"claim": f"Продукт: {p.get('name')} — {p.get('price')}", "source": p.get("source") or "источник"})
        if not facts:
            facts = [{"claim": NO_DATA, "source": "—"}]
        analysis = {
            "activity_summary": lead.get("activity") or NO_DATA,
            "monetization": [NO_DATA],
            "products": _products(lead.get("products") or []),
            "marketing_tools": [NO_DATA],
            "growth_points": [NO_DATA],
            "services_we_offer": [NO_DATA],
            "facts": facts,
            "hypotheses": [{"claim": NO_DATA, "basis": "—"}],
            "missing_data": ["Анализ выполнен без LLM — выводы о монетизации и точках роста не сформированы"],
            "meta": {
                "fallback": True,
                "reason": reason or "LLM не настроен",
                "analyzed_at": now_iso(),
                "model": None,
            },
        }
        status = "unusable" if lead.get("contact_type") == "none" else "analyzed"
        updated = self.db.update_lead(lead_id, analysis=analysis, status=status, last_error=None)
        self.db.log(
            session_id=lead.get("session_id"), lead_id=lead_id, event_type="analysis_fallback",
            message=f"Базовый анализ без LLM ({reason or 'LLM не настроен'})", level="warn",
        )
        return updated or lead

    def analyze_lead(self, lead_id: int, ctx) -> dict[str, Any]:
        lead = self.db.get_lead(lead_id)
        if not lead:
            raise AnalysisError(f"Лид #{lead_id} не найден")
        if is_non_expert_organization(lead):
            updated = self.db.update_lead(
                lead_id, status="unusable",
                last_error="Банк/организация, а не персональный эксперт — пропущен",
            )
            self.db.log(
                lead.get("session_id"), lead_id, "non_expert_filtered",
                f"Лид «{lead.get('name') or lead_id}» пропущен: банк/организация, не эксперт",
                level="warn",
            )
            return updated or lead
        dossier = build_dossier(lead)
        task = (
            "Проанализируй бизнес эксперта по данным ниже. Используй только эти данные, "
            "разделяй подтверждённые факты и гипотезы. Верни строго один JSON-объект по схеме из инструкции.\n\n"
            + dossier
        )
        data: dict[str, Any] | None = None
        last_err = ""
        for attempt in range(2):
            prompt = task if attempt == 0 else (
                task + "\n\nВАЖНО: предыдущий ответ не удалось разобрать как JSON. "
                "Верни строго один валидный JSON-объект без markdown и без пояснений."
            )
            try:
                resp = ctx.ask(prompt, json_mode=True, temperature=0.25, max_tokens=3000)
            except LLMNotConfigured:
                return self.fallback_analysis(lead_id, "LLM не настроен")
            try:
                parsed = extract_json(resp.content)
            except ValueError as exc:
                last_err = str(exc)
                continue
            if isinstance(parsed, dict) and any(
                k in parsed for k in ("facts", "hypotheses", "monetization", "activity_summary", "growth_points")
            ):
                data = parsed
                break
            last_err = "ответ не содержит ожидаемых полей анализа"
        if data is None:
            raise AnalysisError(f"LLM не вернул валидный JSON анализа: {last_err}")

        analysis = normalize_analysis(data)
        analysis["meta"] = {
            "fallback": False,
            "analyzed_at": now_iso(),
            "model": getattr(self.settings, "nvidia_model", ""),
        }
        products = [
            {
                "name": p["name"],
                "price": p["price"],
                "source": p.get("evidence") or "анализ",
            }
            for p in analysis["products"]
        ]
        updates: dict[str, Any] = {
            "analysis": analysis,
            "products": products,
            "status": "unusable" if lead.get("contact_type") == "none" else "analyzed",
            "last_error": None,
        }
        summary = analysis.get("activity_summary") or ""
        if summary and summary != NO_DATA:
            updates["activity"] = summary[:600]
        updated = self.db.update_lead(lead_id, **updates)
        self.db.log(
            session_id=lead.get("session_id"), lead_id=lead_id, event_type="analysis_done",
            message=f"Бизнес-анализ проведён: {lead.get('name') or lead_id} "
                    f"(фактов: {len(analysis['facts'])}, гипотез: {len(analysis['hypotheses'])})",
            level="success",
        )
        return updated or lead
