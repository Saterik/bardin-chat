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


# Confirmed owner cases from the style examples (allowed in messages even though
# they are not part of the lead's card evidence).
_OWNER_CONFIRMED_CASE_DIGITS = {"3250000", "2500000"}


def _prices_grounded(text: str, lead: dict[str, Any]) -> tuple[bool, str]:
    prices = extract_prices(text)
    if not prices:
        return True, ""
    evidence_digits = re.sub(r"\D", "", _evidence_corpus(lead))
    for p in prices:
        digits = re.sub(r"\D", "", p)
        if len(digits) >= 3 and digits not in evidence_digits and digits not in _OWNER_CONFIRMED_CASE_DIGITS:
            return False, f"цена не подтверждена данными: {p}"
    return True, ""


_ALLOWED_LATIN = {
    "telegram", "youtube", "vk", "instagram", "rutube", "tiktok", "max", "smm", "pr", "it",
    "ai", "smart", "ozon", "wildberries", "google", "apple", "android", "ios", "web", "online",
    "studio", "pro", "premium", "club", "chat", "bot", "podcast", "digital", "email", "http",
    "https", "www", "ru", "com", "org", "net", "io", "me", "ok", "lab", "seo", "crm", "kpi",
    "roi", "b2b", "b2c", "vip", "finavigator",
}
_ORG_MARKERS = (
    "институт", "университет", "школа", "академия", "центр", "клуб", "студия", "медиа",
    "отдел", "агентство", "компания", "онлайн", "сервис", "лаборатория", "сообщество",
    "канал", "проект", "life practic", "iarpt", "smart", "крылья",
)
_ROLE_WORDS = {
    "психолог", "психотерапевт", "коуч", "трейдер", "эксперт", "астролог", "таролог",
    "нумеролог", "нутрициолог", "фитнес", "тренер", "юрист", "бухгалтер", "маркетолог",
    "продюсер", "врач", "диетолог", "мастер", "цифровой", "практический", "семейный",
    "клинический", "детский", "основатель", "автор", "ведущий", "телеведущий", "преподаватель",
    "взросления",
}
_STOPWORDS = {"в", "на", "для", "про", "как", "и", "с", "по", "из", "от", "до", "о", "об", "при"}


def greeting_first_name(lead: dict[str, Any]) -> str:
    """Best-effort first name for «Имя, добрый день!»; empty for organisations/brands."""
    raw = clean_name(lead.get("name") or "")
    if not raw:
        return ""
    first_part = raw.split("|")[0].strip(" -—–,.")
    low_full = raw.lower()
    if any(marker in low_full for marker in _ORG_MARKERS):
        return ""
    words = re.findall(r"[A-Za-zА-Яа-яЁё][A-Za-zА-Яа-яЁё\-]*", first_part)
    candidates = [w for w in words if w.lower() not in _ROLE_WORDS]
    if not candidates:
        return ""
    first = candidates[0]
    if first.lower() in _STOPWORDS or len(first) < 2:
        return ""
    return first[0].upper() + first[1:]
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


def _paragraphs_problem(text: str) -> str:
    """Telegram messages must be readable: 5–8 short paragraphs separated by blank lines."""
    raw = (text or "").strip()
    paras = [p.strip() for p in re.split(r"\n[ \t]*\n", raw) if p.strip()]
    if len(paras) < 4:
        return ("сообщение слито в один абзац — раздели на 6–7 абзацев пустой строкой (\\n\\n), "
                "как в примерах владельца")
    if len(paras) > 10:
        return "слишком много однострочных абзацев — сгруппируй мысли в 6–7 абзацев по 1–3 предложения"
    if len(paras[0]) > 100:
        return "приветствие должно быть отдельным коротким абзацем (например: «Марк, добрый день!»)"
    if any(len(p) > 560 for p in paras):
        return "слишком длинный абзац — разбей его на более короткие абзацы"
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
    fmt_problem = _paragraphs_problem(text)
    if fmt_problem:
        return False, fmt_problem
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


def _trim_sentence(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", (text or "").strip())
    if len(text) <= limit:
        return text
    cut = text[:limit]
    if "." in cut:
        cut = cut[: cut.rfind(".") + 1]
    else:
        cut = cut.rsplit(" ", 1)[0].rstrip(",;:—-") + "."
    return cut


def fallback_first_message(lead: dict[str, Any]) -> str:
    """Deterministic personalized message in the owner's style, built only from verified data.

    Formatting mirrors the owner's examples: greeting as a separate paragraph, then
    6-7 paragraphs of 1-3 sentences each separated by blank lines. The final
    call-to-action question is always preserved; optional details are dropped first.
    """
    analysis = lead.get("analysis") or {}
    first = greeting_first_name(lead)
    greeting = f"{first}, добрый день!" if first else "Добрый день!"
    activity = (lead.get("activity") or "").strip()
    niche = (lead.get("niche_label") or "").strip()
    # Avoid garbled mixed-script activity strings from source pages.
    if activity and re.search(r"[А-Яа-яЁё][A-Za-z]|[A-Za-z][А-Яа-яЁё]", activity):
        activity = ""
    if activity and activity.lower() != NO_DATA:
        intro = f"Нашел ваш Telegram-канал и изучил, чем вы занимаетесь: {_trim_sentence(activity, 230)}"
        if not intro.endswith("."):
            intro += "."
    elif niche:
        intro = f"Нашел ваш Telegram-канал и изучил ваш проект в нише «{niche}»."
    else:
        intro = "Нашел ваш Telegram-канал и изучил информацию о вашем проекте."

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
    facts_sentence = ""
    if cleaned_facts:
        facts_sentence = _trim_sentence(
            "Обратил внимание: " + "; ".join(
                _trim_sentence(f, 130).rstrip(".") for f in cleaned_facts[:2]
            ) + ".",
            420,
        )

    subs_sentence = ""
    if lead.get("subscribers"):
        subs_sentence = f"На вашем канале около {lead['subscribers']} подписчиков — это заметная аудитория."

    products = lead.get("products") or []
    product_bits: list[str] = []
    for p in products[:3]:
        pname = _trim_sentence(str(p.get("name") or "").strip(), 90)
        price = str(p.get("price") or "").strip()
        if not pname or pname.lower() == NO_DATA:
            continue
        price_low = price.lower()
        if price and price_low != NO_DATA and "цена не указана" not in price_low:
            product_bits.append(f"{pname} ({price})")
        else:
            product_bits.append(pname)
    products_sentence = ""
    if product_bits:
        products_sentence = _trim_sentence("Увидел, что у вас уже есть: " + "; ".join(product_bits) + ".", 430)

    growth = [
        g for g in (analysis.get("growth_points") or [])
        if isinstance(g, str) and g.strip() and g.strip().lower() != NO_DATA
    ]
    if growth:
        growth_sentence = f"Вижу потенциал в том, чтобы усилить это направление: {_trim_sentence(growth[0], 170)}"
        if not growth_sentence.endswith("."):
            growth_sentence += "."
    else:
        growth_sentence = "Вижу потенциал в более системной упаковке продуктов, воронки и запусков."

    understanding_phrase = (
        "Есть понимание, как выстроить системное привлечение аудитории и автоматизированные продажи, "
        "сняв с вас большую часть задач по маркетингу."
    )
    # Owner's confirmed cases from the examples (use only a relevant one, never invent numbers).
    niche_low = f"{niche} {activity}".lower()
    esoteric = any(k in niche_low for k in ("эзотер", "таро", "таролог", "астролог", "нумеролог", "духовн", "медиум", "ведьм"))
    psychology = any(k in niche_low for k in ("психолог", "психотерап", "коуч", "психиатр"))
    if esoteric:
        owner_sentence = (
            "Сам занимаюсь продюсированием и комплексным маркетингом, есть опыт работы именно в нише эзотерики. "
            "В одном из проектов за 5 месяцев с нуля удалось вывести эксперта на 2,5 млн рублей ежемесячной выручки."
        )
    elif psychology:
        owner_sentence = (
            "Сам занимаюсь комплексным маркетингом и продюсированием, есть опыт работы именно в нише психологии "
            "и создания образовательных продуктов. В одном из проектов в этой нише удалось выйти на 3 250 000 рублей выручки."
        )
    else:
        owner_sentence = (
            "Сам занимаюсь комплексным маркетингом и продюсированием, есть собственный опыт создания "
            "и продажи образовательных продуктов."
        )
    offer_sentence = (
        "Хотел бы поделиться своими наработками и показать, какие точки роста вижу конкретно в вашем проекте."
    )
    question = "Скажите, можем обсудить это сейчас тут, в переписке?"

    # Optional blocks are dropped in this order if the message is too long.
    drop_order = ["facts", "products", "subs", "growth"]
    active = {
        "facts": facts_sentence, "products": products_sentence,
        "subs": subs_sentence, "growth": growth_sentence,
    }

    def compose() -> str:
        # Group facts into 2-3 sentences per paragraph like the owner's examples.
        p2 = intro
        if active["facts"]:
            p2 = f"{intro} {active['facts']}"
        if len(p2) > 560 and active["facts"]:
            paragraphs = [greeting, intro, active["facts"]]
        else:
            paragraphs = [greeting, p2]
        p3_parts = []
        if active["products"]:
            p3_parts.append(active["products"])
        if active["subs"]:
            p3_parts.append(active["subs"])
        if active["products"]:
            p3_parts.append(
                "Похоже, у вас выстроена понятная линейка продуктов и есть база, с которой можно работать системнее."
            )
        if p3_parts:
            paragraphs.append(" ".join(p3_parts))
        if active["growth"]:
            paragraphs.append(f"{active['growth']} {understanding_phrase}")
        else:
            paragraphs.append(understanding_phrase)
        paragraphs.append(owner_sentence)
        paragraphs.append(offer_sentence)
        paragraphs.append(question)
        cleaned = [re.sub(r"[ \t]+", " ", p).strip() for p in paragraphs if p and p.strip()]
        return "\n\n".join(cleaned)

    text = compose()
    for key in drop_order:
        if len(text) <= MAX_FIRST:
            break
        active[key] = ""
        text = compose()
    if len(text) > MAX_FIRST:
        # Last resort: shorten the intro, keeping the CTA intact.
        intro = _trim_sentence(intro, 110)
        text = compose()
    # Ensure minimum length by adding a soft filler paragraph BEFORE the final question.
    fillers = [
        "Если интересно, могу коротко прислать пару идей по вашему проекту.",
        "Буду признателен за короткий ответ.",
    ]
    for filler in fillers:
        if len(text) >= MIN_FIRST:
            break
        if filler in text:
            continue
        candidate = text.replace(question, f"{filler}\n\n{question}", 1)
        if len(candidate) <= MAX_FIRST:
            text = candidate
    return text


def fallback_followup_message(lead: dict[str, Any]) -> str:
    first = greeting_first_name(lead)
    greeting = f"{first}, добрый день!" if first else "Добрый день!"
    text = (
        f"{greeting}\n\n"
        "Писал вам пару дней назад. Возможно, не заметили сообщение или пропустили.\n\n"
        "Подскажите, актуален ли вам сейчас маркетинг и усиление запусков? "
        "Буду признателен за короткий ответ."
    )
    if len(text) < MIN_FOLLOWUP:
        text = text.replace(
            "Буду признателен за короткий ответ.",
            "Если удобно, могу коротко описать пару идей по вашему проекту. Буду признателен за короткий ответ.",
            1,
        )
    if len(text) > MAX_FOLLOWUP:
        text = _trim_sentence(text, MAX_FOLLOWUP)
    return text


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
        "greeting_name": greeting_first_name(lead),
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
            "Напиши первое персонализированное сообщение эксперту в Telegram в стиле примеров владельца. "
            "Используй только данные ниже, не придумывай факты. "
            "Приветствие: «Имя, добрый день!», где имя возьми из поля greeting_name (если оно пустое — «Добрый день!»). "
            "Длина 600–1200 символов, целься в 800–1050. Обращение на «вы». "
            "Пиши только на русском языке, без лишних английских слов и без названий служебных полей. "
            "ФОРМАТИРОВАНИЕ ОБЯЗАТЕЛЬНО: 6–7 абзацев по 1–3 предложения, между абзацами пустая строка "
            "(в JSON это \\n\\n). Приветствие — отдельный первый абзац, вопрос — отдельный последний; "
            "не дроби на однострочные абзацы. "
            "В конце — вопрос в духе «Скажите, можем обсудить это сейчас тут, в переписке?». "
            "Верни JSON {\"message\": \"...\"}.\n\n"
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
