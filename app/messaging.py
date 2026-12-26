"""First-touch and follow-up message generation with anti-hallucination guards."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .db import now_iso
from .enrichment import clean_name, extract_prices, extract_urls, greeting_name
from .llm import LLMNotConfigured, LLMResponse, clean_content, extract_json

MIN_FIRST = 600
MAX_FIRST = 1200
MIN_FOLLOWUP = 180
MAX_FOLLOWUP = 500
NO_DATA = "данных нет"


class MessageGenerationError(Exception):
    pass


def _evidence_corpus(lead: dict[str, Any]) -> str:
    parts: list[str] = [
        str(lead.get("name") or ""),
        str(lead.get("activity") or ""),
        str(lead.get("website") or ""),
        str(lead.get("contact_url") or ""),
        str(lead.get("niche_label") or ""),
    ]
    for s in lead.get("socials") or []:
        parts.append(json.dumps(s, ensure_ascii=False))
    for s in lead.get("sources") or []:
        parts.append(json.dumps(s, ensure_ascii=False))
    for p in lead.get("products") or []:
        parts.append(json.dumps(p, ensure_ascii=False))
    parts.append(json.dumps(lead.get("raw") or {}, ensure_ascii=False))
    parts.append(json.dumps(lead.get("analysis") or {}, ensure_ascii=False))
    return "\n".join(parts)


def _evidence_urls(lead: dict[str, Any]) -> set[str]:
    urls: set[str] = set()
    for url in extract_urls(_evidence_corpus(lead)):
        canon = _canon_url(url)
        if canon:
            urls.add(canon)
    for key in ("website", "contact_url"):
        if lead.get(key):
            c = _canon_url(str(lead[key]))
            if c:
                urls.add(c)
    return urls


def _canon_url(url: str) -> str:
    u = (url or "").strip().lower().rstrip("/")
    for prefix in ("https://", "http://"):
        if u.startswith(prefix):
            u = u[len(prefix):]
    if u.startswith("www."):
        u = u[4:]
    return u


def _url_grounded(url: str, lead: dict[str, Any]) -> bool:
    canon = _canon_url(url)
    if not canon:
        return True
    for ev in _evidence_urls(lead):
        if canon == ev or canon in ev or ev in canon:
            return True
    return False


def _prices_grounded(text: str, lead: dict[str, Any]) -> tuple[bool, str]:
    prices = extract_prices(text)
    if not prices:
        return True, ""
    evidence_digits = re.sub(r"\D", "", _evidence_corpus(lead))
    for p in prices:
        digits = re.sub(r"\D", "", p)
        if len(digits) >= 3 and digits not in evidence_digits:
            return False, f"цена не подтверждена данными: {p}"
    return True, ""


_ALLOWED_LATIN = {
    "telegram", "youtube", "vk", "instagram", "rutube", "tiktok", "max", "smm", "pr", "it",
    "ai", "smart", "ozon", "wildberries", "google", "apple", "android", "ios", "web", "online",
    "studio", "pro", "premium", "club", "chat", "bot", "podcast", "digital", "email", "http",
    "https", "www", "ru", "com", "org", "net", "io", "me", "ok",
}
_TY_RE = re.compile(
    r"(?<![а-яёa-z])(ты|тебя|тебе|тобой|твой|твоя|твоё|твое|твои|твоего|твоей|твоим|твою|твоих|твоими|твоём|твоем)(?![а-яёa-z])",
    re.I,
)
_LATIN_RE = re.compile(r"[A-Za-z]{2,}")
_URL_STRIP_RE = re.compile(r"https?://\S+|www\.\S+|@[A-Za-z0-9_]+|\b[\w\-]+\.(?:ru|com|org|net|io|me|рф|su)\b")


def _allowed_latin(lead: dict[str, Any]) -> set[str]:
    allowed = set(_ALLOWED_LATIN)
    parts = [
        str(lead.get("name") or ""), str(lead.get("activity") or ""), str(lead.get("website") or ""),
    ]
    for s in lead.get("socials") or []:
        parts.append(str(s.get("url") or ""))
        parts.append(str(s.get("title") or ""))
    for p in lead.get("products") or []:
        parts.append(str(p.get("name") or ""))
    for m in _LATIN_RE.findall(" ".join(parts)):
        allowed.add(m.lower())
    return allowed


def _placeholder_problem(text: str) -> str:
    if re.search(r"\[[^\]]{1,40}\]|\{[^}]{1,40}\}", text):
        return "незаполненная заглушка в тексте"
    if NO_DATA in text.lower():
        return "в сообщении упоминается «данных нет»"
    return ""


def _language_problem(text: str, lead: dict[str, Any], *, allow_ty: bool = False) -> str:
    if not allow_ty:
        m = _TY_RE.search(text)
        if m:
            return "обращение на «ты» без примеров стиля — пиши на «вы»"
    cleaned = _URL_STRIP_RE.sub(" ", text)
    allowed = _allowed_latin(lead)
    bad = [w for w in _LATIN_RE.findall(cleaned) if w.lower() not in allowed]
    if bad:
        return "лишние английские слова/латиница: " + ", ".join(sorted(set(bad))[:5])
    return ""


def validate_first_message(text: str, lead: dict[str, Any], *, allow_ty: bool = False) -> tuple[bool, str]:
    text = (text or "").strip()
    if not text:
        return False, "пустое сообщение"
    if len(text) < MIN_FIRST:
        return False, f"слишком короткое: {len(text)} символов (нужно {MIN_FIRST}–{MAX_FIRST})"
    if len(text) > MAX_FIRST:
        return False, f"слишком длинное: {len(text)} символов (нужно {MIN_FIRST}–{MAX_FIRST})"
    problem = _placeholder_problem(text)
    if problem:
        return False, problem
    lang_problem = _language_problem(text, lead, allow_ty=allow_ty)
    if lang_problem:
        return False, lang_problem
    for url in extract_urls(text):
        if not _url_grounded(url, lead):
            return False, f"ссылка не из карточки: {url}"
    ok, reason = _prices_grounded(text, lead)
    if not ok:
        return False, reason
    return True, ""


def validate_followup_message(text: str, lead: dict[str, Any], *, allow_ty: bool = False) -> tuple[bool, str]:
    text = (text or "").strip()
    if not text:
        return False, "пустое сообщение"
    if len(text) < MIN_FOLLOWUP:
        return False, f"слишком короткое: {len(text)} символов (нужно {MIN_FOLLOWUP}–{MAX_FOLLOWUP})"
    if len(text) > MAX_FOLLOWUP:
        return False, f"слишком длинное: {len(text)} символов (нужно {MIN_FOLLOWUP}–{MAX_FOLLOWUP})"
    problem = _placeholder_problem(text)
    if problem:
        return False, problem
    lang_problem = _language_problem(text, lead, allow_ty=allow_ty)
    if lang_problem:
        return False, lang_problem
    for url in extract_urls(text):
        if not _url_grounded(url, lead):
            return False, f"ссылка не из карточки: {url}"
    return True, ""


def _fit_length(text: str, min_len: int, max_len: int, fillers: list[str]) -> str:
    text = re.sub(r"\s+", " ", (text or "").strip())
    if len(text) > max_len:
        sentences = re.split(r"(?<=[.!?])\s+", text)
        acc = ""
        for s in sentences:
            candidate = (acc + " " + s).strip()
            if len(candidate) > max_len:
                break
            acc = candidate
        if len(acc) >= min_len:
            text = acc
        else:
            text = text[:max_len].rsplit(" ", 1)[0].rstrip(" ,;:—-") + "."
    for filler in fillers:
        if len(text) >= min_len:
            break
        if filler not in text:
            candidate = (text + " " + filler).strip()
            if len(candidate) <= max_len:
                text = candidate
    if len(text) > max_len:
        text = text[:max_len].rsplit(" ", 1)[0].rstrip(" ,;:—-") + "."
    return text


def _person_name(lead: dict[str, Any]) -> str:
    name = greeting_name(lead.get("name") or "")
    name = clean_name(name).strip("«»\"'")
    return name or "коллега"


def fallback_first_message(lead: dict[str, Any]) -> str:
    """Deterministic personalized message built only from verified card data."""
    analysis = lead.get("analysis") or {}
    name = _person_name(lead)
    parts: list[str] = [f"Добрый день, {name}!"]
    activity = (lead.get("activity") or "").strip()
    niche = (lead.get("niche_label") or "").strip()
    if activity and activity.lower() != NO_DATA:
        intro = f"Изучил ваш проект: {activity.rstrip('.')}."
    elif niche:
        intro = f"Изучил ваш проект в нише «{niche}»."
    else:
        intro = "Изучил информацию о вашем проекте."
    parts.append(intro)

    facts = [
        f.get("claim", "")
        for f in (analysis.get("facts") or [])
        if isinstance(f, dict) and f.get("claim") and f["claim"].lower() != NO_DATA
    ]
    activity_low = (activity or "").lower()
    cleaned_facts: list[str] = []
    for f in facts:
        low = f.lower()
        if low.startswith(("эксперт/проект", "ниша:")):
            continue
        if lead.get("subscribers") and ("подписчик" in low or "подписчики" in low):
            continue
        if activity_low and activity_low != NO_DATA and (low in activity_low or activity_low in low):
            continue
        cleaned_facts.append(f)
    facts = cleaned_facts[:2]
    if facts:
        parts.append("Что отметил для себя: " + "; ".join(f.rstrip(".") for f in facts) + ".")
    if lead.get("subscribers"):
        parts.append(f"На вашем Telegram-канале около {lead['subscribers']} подписчиков — это заметная аудитория.")

    products = lead.get("products") or []
    product_bits: list[str] = []
    for p in products[:3]:
        pname = str(p.get("name") or "").strip()
        price = str(p.get("price") or "").strip()
        if not pname or pname.lower() == NO_DATA:
            continue
        if price and price.lower() not in {"цена не указана", NO_DATA}:
            product_bits.append(f"{pname} ({price})")
        else:
            product_bits.append(pname)
    if product_bits:
        parts.append("Смотрю, что у вас уже есть: " + "; ".join(product_bits) + ".")
        parts.append("Похоже, у вас уже выстроена понятная линейка продуктов и есть база, с которой можно работать системнее.")
    else:
        parts.append("Похоже, у вас уже есть экспертиза и аудитория, которым можно дать более сильную упаковку и поток клиентов.")

    growth = [
        g for g in (analysis.get("growth_points") or [])
        if isinstance(g, str) and g.strip() and g.strip().lower() != NO_DATA
    ]
    if growth:
        parts.append(f"Предположу, что одной из точек роста может быть следующее: {growth[0].rstrip('.')}.")
    else:
        parts.append("Предположу, что точкой роста может быть более системная упаковка продуктов, воронки и запусков.")

    parts.append(
        "Мы занимаемся продюсированием онлайн-запусков и комплексным маркетингом: помогаем с упаковкой, "
        "воронками, трафиком и запусками так, чтобы продукт продавался предсказуемее."
    )
    parts.append("Подскажите, актуально ли для вас сейчас усиление маркетинга или подготовка ближайшего запуска?")
    fillers = [
        "Если интересно, могу прислать пару конкретных идей по вашему проекту.",
        "Буду признателен за короткий ответ.",
        "Сначала смотрим на продукт и аудиторию, а уже потом предлагаем решения.",
    ]
    text = _fit_length(" ".join(parts), MIN_FIRST, MAX_FIRST, fillers)
    return text


def fallback_followup_message(lead: dict[str, Any]) -> str:
    name = _person_name(lead)
    greeting = f"Добрый день, {name}!" if name and name != "коллега" else "Добрый день!"
    text = (
        f"{greeting} Писал вам пару дней назад. Возможно, не заметили сообщение или пропустили. "
        "Подскажите, актуален ли вам сейчас маркетинг и усиление запусков? "
        "Буду признателен за короткий ответ."
    )
    fillers = ["Если удобнее, могу коротко описать пару идей по вашему проекту.", "Спасибо!"]
    return _fit_length(text, MIN_FOLLOWUP, MAX_FOLLOWUP, fillers)


def build_brief(lead: dict[str, Any]) -> str:
    analysis = lead.get("analysis") or {}
    facts = [
        f for f in (analysis.get("facts") or [])
        if isinstance(f, dict) and str(f.get("claim", "")).lower() != NO_DATA
    ]
    hypotheses = [
        h for h in (analysis.get("hypotheses") or [])
        if isinstance(h, dict) and str(h.get("claim", "")).lower() != NO_DATA
    ]
    brief = {
        "name": lead.get("name") or "",
        "niche": lead.get("niche_label") or "",
        "activity": lead.get("activity") or "",
        "subscribers": lead.get("subscribers"),
        "website": lead.get("website"),
        "socials": [
            {"type": s.get("type"), "url": s.get("url"), "followers": s.get("followers")}
            for s in (lead.get("socials") or [])[:8]
        ],
        "products": [
            {"name": p.get("name"), "price": p.get("price")}
            for p in (lead.get("products") or [])[:6]
        ],
        "confirmed_facts": facts,
        "hypotheses": hypotheses,
        "growth_points": [
            g for g in (analysis.get("growth_points") or [])
            if isinstance(g, str) and g.strip().lower() != NO_DATA
        ],
        "services_we_offer": [
            s for s in (analysis.get("services_we_offer") or [])
            if isinstance(s, str) and s.strip().lower() != NO_DATA
        ],
    }
    return json.dumps(brief, ensure_ascii=False, indent=2)


class MessageService:
    def __init__(self, db, settings):
        self.db = db
        self.settings = settings

    def _style_allows_ty(self) -> bool:
        """Owner examples decide the form of address; default is «вы»."""
        raw = getattr(self.settings, "style_examples_path", None)
        if not raw:
            return False
        path = Path(raw)
        try:
            if path.exists() and path.is_file():
                text = path.read_text(encoding="utf-8")
                return bool(text.strip()) and bool(_TY_RE.search(text))
        except OSError:
            return False
        return False

    @staticmethod
    def _extract_message(resp: LLMResponse) -> str | None:
        try:
            parsed = extract_json(resp.content)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict) and isinstance(parsed.get("message"), str):
            return parsed["message"].strip()
        if isinstance(parsed, str):
            return parsed.strip()
        # Some models answer with plain text despite JSON instructions.
        raw = clean_content(resp.content).strip()
        if raw and not raw.startswith(("{", "[")):
            return raw.strip('"').strip()
        return None

    def generate_first_message(self, lead_id: int, ctx, *, force: bool = False) -> dict[str, Any]:
        lead = self.db.get_lead(lead_id)
        if not lead:
            raise MessageGenerationError(f"Лид #{lead_id} не найден")
        if not lead.get("analysis"):
            raise MessageGenerationError("Сначала нужен бизнес-анализ лида")
        if (
            not force
            and lead.get("message_first")
            and lead.get("status") in {"message_ready", "first_touch", "follow_up", "replied"}
        ):
            return lead

        brief = build_brief(lead)
        allow_ty = self._style_allows_ty()
        base_task = (
            "Напиши первое персонализированное сообщение эксперту в Telegram. "
            "Используй только данные ниже, не придумывай факты. "
            "Длина строго 600–1200 символов. Пиши только на русском языке, без английских слов "
            "и без названий служебных полей. Верни JSON {\"message\": \"...\"}.\n\n"
            "ДАННЫЕ О ЛИДЕ:\n" + brief
        )
        text: str | None = None
        source = "llm"
        feedback = ""
        fallback_reason = ""
        for attempt in range(2):
            task = base_task if not feedback else (
                base_task + "\n\nИСПРАВЬ ПРЕДЫДУЩИЙ ВАРИАНТ: " + feedback
            )
            try:
                resp = ctx.ask(task, json_mode=True, temperature=0.65, max_tokens=2000)
            except LLMNotConfigured:
                text = fallback_first_message(lead)
                source = "fallback"
                break
            except Exception as exc:  # noqa: BLE001
                feedback = ""
                fallback_reason = f"LLM недоступен: {str(exc)[:150]}"
                self.db.log(
                    session_id=lead.get("session_id"), lead_id=lead_id, event_type="llm_error",
                    message=f"LLM недоступен при подготовке сообщения: {str(exc)[:200]}", level="warn",
                )
                text = fallback_first_message(lead)
                source = "fallback"
                break
            candidate = self._extract_message(resp)
            if candidate is None:
                feedback = "верни только JSON {\"message\": \"...\"} с текстом сообщения"
                continue
            ok, reason = validate_first_message(candidate, lead, allow_ty=allow_ty)
            if ok:
                text = candidate.strip()
                source = "llm"
                break
            feedback = reason
        if text is None:
            fallback = fallback_first_message(lead)
            ok, reason = validate_first_message(fallback, lead, allow_ty=True)
            if not ok:
                raise MessageGenerationError(f"Не удалось подготовить сообщение: {reason}")
            text = fallback
            source = "fallback"
            self.db.log(
                session_id=lead.get("session_id"), lead_id=lead_id, event_type="message_fallback",
                message=f"LLM-сообщение не прошло проверку ({feedback or 'нет валидного ответа'}) — "
                        "использован базовый персонализированный текст",
                level="warn",
            )
        ok, reason = validate_first_message(text, lead, allow_ty=True)
        if not ok:
            raise MessageGenerationError(f"Сообщение не прошло проверку: {reason}")
        if source == "fallback" and fallback_reason:
            self.db.log(
                session_id=lead.get("session_id"), lead_id=lead_id, event_type="message_fallback",
                message=f"{fallback_reason} — использован базовый персонализированный текст", level="warn",
            )

        self.db.execute(
            "UPDATE messages SET status = 'superseded' WHERE lead_id = ? AND kind = 'first' AND status = 'draft'",
            (lead_id,),
        )
        self.db.add_message(
            lead_id, "out", "first", text, session_id=lead.get("session_id"), status="draft"
        )
        new_status = "unusable" if lead.get("contact_type") == "none" else "message_ready"
        updated = self.db.update_lead(
            lead_id,
            message_first=text,
            message_status="prepared",
            status=new_status,
            last_error=None,
        )
        self.db.log(
            session_id=lead.get("session_id"), lead_id=lead_id, event_type="message_prepared",
            message=f"Первое сообщение подготовлено ({len(text)} символов, источник: {source})",
            level="success",
            data={"source": source},
        )
        return updated or lead

    def generate_followup_message(self, lead_id: int, ctx, *, force: bool = False) -> str:
        lead = self.db.get_lead(lead_id)
        if not lead:
            raise MessageGenerationError(f"Лид #{lead_id} не найден")
        existing = (lead.get("message_followup") or "").strip()
        allow_ty = self._style_allows_ty()
        if existing and not force:
            ok, _ = validate_followup_message(existing, lead, allow_ty=allow_ty)
            if ok:
                return existing

        brief = build_brief(lead)
        first = lead.get("message_first") or ""
        base_task = (
            "Напиши короткое повторное сообщение эксперту в Telegram (он не ответил на первое). "
            "Длина 180–500 символов, живой тон, без новых фактов, только на русском языке. "
            "Верни JSON {\"message\": \"...\"}.\n\n"
            f"ПЕРВОЕ СООБЩЕНИЕ:\n{first}\n\nДАННЫЕ О ЛИДЕ:\n{brief}"
        )
        text: str | None = None
        feedback = ""
        for attempt in range(2):
            task = base_task if not feedback else base_task + "\n\nИСПРАВЬ: " + feedback
            try:
                resp = ctx.ask(task, json_mode=True, temperature=0.6, max_tokens=900)
            except LLMNotConfigured:
                text = fallback_followup_message(lead)
                break
            except Exception as exc:  # noqa: BLE001
                self.db.log(
                    session_id=lead.get("session_id"), lead_id=lead_id, event_type="llm_error",
                    message=f"LLM недоступен при подготовке follow-up: {str(exc)[:200]}", level="warn",
                )
                text = fallback_followup_message(lead)
                break
            candidate = self._extract_message(resp)
            if candidate is None:
                feedback = "верни только JSON {\"message\": \"...\"} с текстом сообщения"
                continue
            ok, reason = validate_followup_message(candidate, lead, allow_ty=allow_ty)
            if ok:
                text = candidate.strip()
                break
            feedback = reason
        if text is None:
            text = fallback_followup_message(lead)
        ok, reason = validate_followup_message(text, lead, allow_ty=True)
        if not ok:
            raise MessageGenerationError(f"Follow-up не прошёл проверку: {reason}")
        self.db.update_lead(lead_id, message_followup=text)
        self.db.log(
            session_id=lead.get("session_id"), lead_id=lead_id, event_type="followup_prepared",
            message=f"Повторное сообщение подготовлено ({len(text)} символов)",
        )
        return text
