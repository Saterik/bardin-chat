"""First-touch and follow-up message generation with anti-hallucination guards."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .db import now_iso
from .enrichment import clean_name, extract_prices, extract_urls, greeting_name
from .llm import LLMNotConfigured, LLMResponse, clean_content, extract_json

MIN_FIRST = 500
MAX_FIRST = 1100
MIN_FOLLOWUP = 180
MAX_FOLLOWUP = 500
NO_DATA = "данных нет"
INFORMAL_NICHES = {
    "обучение заработку", "курсы по заработку в интернете", "обучение монетизации навыков",
    "продюсирование и запуски", "саморазвитие", "личностный рост", "женские сообщества",
    "мужские сообщества", "онлайн-тренировки", "фитнес", "здоровый образ жизни (зож)",
    "правильное питание", "диеты и похудение", "нутрициология", "коучинг",
}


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
# they are not part of the lead's card evidence). Owner cases/forecasts in the
# lead's niche may be plausible figures in the 1-5 mln RUB/month range.
_OWNER_CONFIRMED_CASE_DIGITS = {"3250000", "2500000"}
_OWNER_FORECAST_MIN = 1_000_000
_OWNER_FORECAST_MAX = 5_000_000


def _prices_grounded(text: str, lead: dict[str, Any]) -> tuple[bool, str]:
    prices = extract_prices(text)
    if not prices:
        return True, ""
    evidence_digits = re.sub(r"\D", "", _evidence_corpus(lead))
    for p in prices:
        digits = re.sub(r"\D", "", p)
        if len(digits) >= 3 and digits not in evidence_digits and digits not in _OWNER_CONFIRMED_CASE_DIGITS:
            try:
                value = int(digits)
            except ValueError:
                value = 0
            if not (_OWNER_FORECAST_MIN <= value <= _OWNER_FORECAST_MAX):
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

# Common real first names (lowercase). Greeting by name is used ONLY when the
# Telegram display name/title contains a real human first name; nicknames,
# pseudonyms, brands and organisations get a neutral «Добрый день!».
_REAL_NAMES = {
    # male (ru/cis)
    "александр", "алексей", "анатолий", "андрей", "антон", "аркадий", "арсений", "артем", "артём",
    "артур", "богдан", "борис", "вадим", "валентин", "валерий", "василий", "виктор", "виталий",
    "владимир", "владислав", "вячеслав", "геннадий", "георгий", "герман", "глеб", "григорий",
    "даниил", "данила", "денис", "дмитрий", "евгений", "егор", "иван", "игорь", "илья", "кирилл",
    "константин", "лев", "леонид", "максим", "марк", "матвей", "михаил", "никита", "николай",
    "олег", "павел", "петр", "пётр", "роман", "ростислав", "руслан", "семен", "семён", "сергей",
    "станислав", "степан", "тимофей", "тимур", "федор", "фёдор", "филипп", "эдуард", "юрий",
    "ярослав", "чингиз", "дамир", "рустам", "рамиль", "ильдар", "тагир", "мурат", "теймур",
    "давид", "даниэль", "рафаэль", "савелий", "мирон", "елисей", "всеволод", "святослав",
    # female (ru/cis)
    "александра", "алина", "алиса", "алла", "анастасия", "ангелина", "анна", "антонина", "арина",
    "валентина", "валерия", "варвара", "вера", "вероника", "виктория", "галина", "дарья", "диана",
    "ева", "евгения", "екатерина", "елена", "елизавета", "жанна", "зинаида", "зоя", "инна",
    "ирина", "камила", "карина", "кира", "ксения", "лариса", "лидия", "лилия", "любовь", "людмила",
    "маргарита", "марина", "мария", "милана", "надежда", "наталья", "наталия", "нина", "оксана",
    "олеся", "ольга", "полина", "раиса", "регина", "римма", "роза", "светлана", "снежана",
    "софья", "софия", "таисия", "тамара", "татьяна", "ульяна", "юлия", "яна", "мила", "кама",
    # latin transliterations / international names
    "alexander", "alexey", "alex", "andrew", "anton", "artem", "artur", "boris", "daniel", "denis",
    "dmitry", "egor", "ivan", "igor", "ilya", "kirill", "konstantin", "leonid", "maxim", "mark",
    "michael", "nikita", "nikolay", "oleg", "pavel", "peter", "roman", "ruslan", "sergey",
    "stanislav", "timur", "vladimir", "yuri", "yaroslav", "anna", "alina", "alice", "anastasia",
    "daria", "diana", "elena", "ekaterina", "elizabeth", "eva", "galina", "inna", "irina", "ksenia",
    "kira", "lilia", "marina", "maria", "milana", "natalia", "nataly", "nina", "oksana", "olga",
    "polina", "svetlana", "sofia", "sophia", "tatyana", "tatiana", "ulyana", "yulia", "julia",
    "yana", "arina", "dima", "nurul", "timofey", "fedor", "gleb", "matvey", "vladislav",
}


def greeting_first_name(lead: dict[str, Any]) -> str:
    """First name for «Имя, добрый день!»; empty for nicknames/pseudonyms/brands/orgs."""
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
    if first.lower() not in _REAL_NAMES:
        return ""
    return first[0].upper() + first[1:]


def expected_greeting(lead: dict[str, Any]) -> str:
    first = greeting_first_name(lead)
    return f"{first}, добрый день!" if first else "Добрый день!"


def greeting_with_smile(lead: dict[str, Any]) -> str:
    return expected_greeting(lead) + "🙂"


_EMOJI_COUNT_RE = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF]",
    flags=re.UNICODE,
)


def _emoji_count(text: str) -> int:
    return len(_EMOJI_COUNT_RE.findall(text or ""))


_GREETING_RE = re.compile(
    r"^\s*([^,\n]{1,40}),\s*(добрый день|привет|здравствуйте)\s*([!.])?\s*"
    r"(?:[\U0001F000-\U0001FAFF\U00002600-\U000027BF\uFE0F]\s*)?$",
    re.I,
)
_PLAIN_GREETING_RE = re.compile(
    r"^\s*(добрый день|привет|здравствуйте)[!.]?\s*"
    r"(?:[\U0001F000-\U0001FAFF\U00002600-\U000027BF\uFE0F]\s*)?$",
    re.I,
)
_DASHES_RE = re.compile(r"[—–−‒―]")
_TG_CANAL_RE = re.compile(r"(?i)\b(?:telegram|телеграм|тг)[-\s]?канал(?:а|е|у|ом)?\b")
_TG_RE = re.compile(r"(?i)\b(?:telegram|телеграм)\b")
_INSTA_RE = re.compile(r"(?i)\b(?:instagram|инстаграм)\b")


def _replace_platform_names(text: str) -> str:
    text = _TG_CANAL_RE.sub("ТГ Канал", text)
    text = _TG_RE.sub("ТГ", text)
    text = _INSTA_RE.sub("Инста", text)
    return text


def sanitize_message(text: str, lead: dict[str, Any]) -> str:
    """Apply owner formatting rules: no long dashes, «ТГ Канал», strict greeting."""
    text = (text or "").strip()
    if not text:
        return text
    text = _DASHES_RE.sub("-", text)
    text = _replace_platform_names(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n[ \t]*\n+", "\n\n", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", "\n\n", text)
    paras = [p.strip() for p in re.split(r"\n[ \t]*\n", text) if p.strip()]
    if paras:
        first = paras[0]
        if _GREETING_RE.match(first) or _PLAIN_GREETING_RE.match(first):
            paras[0] = greeting_with_smile(lead)
    text = "\n\n".join(paras)
    text = re.sub(r"[ \t]+", " ", text)
    return text


def _format_problem(text: str) -> str:
    if _DASHES_RE.search(text or ""):
        return "убери длинные тире: используй обычный дефис или запятую"
    stripped = _URL_STRIP_RE.sub(" ", text or "")
    if re.search(r"(?i)\btelegram\b|\bтелеграм\b", stripped):
        return "пиши «ТГ Канал» вместо Telegram/Телеграм"
    if re.search(r"(?<![\w.@])@[A-Za-z][A-Za-z0-9_]{3,31}", text or ""):
        return "не указывай @ники и названия каналов в сообщении (выглядит как спам)"
    if _emoji_count(text) > 2:
        return "не больше 2 эмодзи в сообщении (например 🙂 в приветствии и 🔥 в легенде)"
    return ""


def _greeting_problem(text: str, lead: dict[str, Any]) -> str:
    raw = (text or "").strip()
    paras = [p.strip() for p in re.split(r"\n[ \t]*\n", raw) if p.strip()]
    first_para = paras[0] if paras else ""
    expected = greeting_with_smile(lead)
    if first_para.strip() != expected:
        if expected == "Добрый день!🙂":
            return "приветствие должно быть «Добрый день!🙂»: в нике нет обычного имени, псевдоним не используем"
        return f"приветствие должно быть «{expected}»: имя берём из карточки, псевдоним не используем, уместный смайлик 🙂 обязателен"
    return ""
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
    if re.search(r"(?<!\n)\n(?!\n)", raw):
        return "между абзацами должна быть пустая строка (\\n\\n), не переноси строки внутри абзаца"
    paras = [p.strip() for p in re.split(r"\n[ \t]*\n", raw) if p.strip()]
    if len(paras) < 4:
        return ("сообщение слито в один абзац — раздели на 6–10 абзацев пустой строкой (\\n\\n), "
                "как в примерах владельца")
    if len(paras) > 13:
        return "слишком много абзацев — сгруппируй мысли в 6–11 абзацев по 1–3 предложения"
    if len(paras[0]) > 100:
        return "приветствие должно быть отдельным коротким абзацем (например: «Марк, добрый день!»)"
    if any(len(p) > 560 for p in paras):
        return "слишком длинный абзац — разбей его на более короткие абзацы"
    return ""


_ROBOTIC_PHRASES = (
    "чем вы занимаетесь",
    "обратил внимание:",
    "на вашем канале около",
    "увидел, что у вас уже есть:",
    "(источник",
    "источник: описание",
    "последние посты включали",
    "аудитория ",
    "подписчики:",
    "эксперт ведет",
    "эксперт ведёт",
    "публикует контент в telegram-канале",
    "проведены онлайн-консультации",
    "наличие телефона для записи",
    "сразу видно, что вы говорите с аудиторией на одном языке",
    "говорите с аудиторией на одном языке",
    "и посмотрел публикации — сразу видно",
    "видно, что вы давно и серьезно в своей теме",
    "видно, что вы давно и серьёзно в своей теме",
    "основа моего подхода",
    "вижу потенциал в масштабировании обучения",
    "сразу скажу: я занимаюсь",
    "сразу скажу, я занимаюсь",
    "подписчиков показывают",
)


def _robotic_problem(text: str) -> str:
    """Reject card-dump style ('чем вы занимаетесь: ...', 'Обратил внимание: ...')."""
    low = re.sub(r"\s+", " ", (text or "").lower().replace("ё", "е"))
    for phrase in _ROBOTIC_PHRASES:
        if phrase in low:
            return (
                "сообщение выглядит как пересказ карточки/отчёт («" + phrase.strip(": ") +
                "»). Пиши живо, как в примерах: 1–2 конкретные детали вплети в обычные предложения, "
                "не перечисляй факты и продукты списком"
            )
    if re.search(r"\d[\d\s\u00a0]{0,6}подписчик", low):
        return "не перечисляй количество подписчиков в сообщении (выглядит как спам)"
    return ""


_AI_SLOP_PHRASES = (
    "сильный фундамент", "отличный старт", "правильный шаг", "смотрится очень органично",
    "проверенный кейс", "точки роста", "поэтому сразу скажу", "сразу скажу", "также вижу",
    "не просто ", "не только ", "в современном мире", "ключев",
    "похожих сообщений и спама", "упаковав программы", "запустив автоворонку",
    "и это правильный", "есть мой проверенный", "смотрится органично", "отличный фундамент",
    "показывают, что люди уже", "это хороший старт", "это отличный",
)


def _slop_problem(text: str) -> str:
    """Reject AI-slop/staged template phrases that make the message look generated."""
    low = re.sub(r"\s+", " ", (text or "").lower().replace("ё", "е"))
    for phrase in _AI_SLOP_PHRASES:
        if phrase in low:
            return (
                "звучит как нейрослоп («" + phrase.strip() +
                "»): напиши проще и живее, как живой человек в переписке, без оценок и шаблонных фраз"
            )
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
    format_problem = _format_problem(text)
    if format_problem:
        return False, format_problem
    robotic = _robotic_problem(text)
    if robotic:
        return False, robotic
    slop = _slop_problem(text)
    if slop:
        return False, slop
    fmt_problem = _paragraphs_problem(text)
    if fmt_problem:
        return False, fmt_problem
    greeting_problem = _greeting_problem(text, lead)
    if greeting_problem:
        return False, greeting_problem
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
    format_problem = _format_problem(text)
    if format_problem:
        return False, format_problem
    slop = _slop_problem(text)
    if slop:
        return False, slop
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


def _lower_first(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return ""
    ch = text[0]
    if "А" <= ch <= "Я" or ch == "Ё":
        return ch.lower() + text[1:]
    return text


def _clean_product_name(name: str) -> str:
    text = re.sub(r"\s+", " ", (name or "").strip())
    text = re.sub(r"\s*\((?:цена|стоимость)[^)]*\)", "", text, flags=re.I).strip()
    # Drop trailing parentheticals like "(2 года)" / "(6 видео-уроков)" — they read noisy.
    text = re.sub(r"\s*\([^)]*\)\s*$", "", text).strip()
    if not text or text.lower() == NO_DATA or "цена не указана" in text.lower():
        return ""
    if len(text) > 95:
        cut = text[:95].rsplit(" ", 1)[0].rstrip(" .,;:—-")
        if cut.count("«") > cut.count("»"):
            cut += "»"
        text = cut
    return text.rstrip(" .,;:—-")


def fallback_first_message(lead: dict[str, Any]) -> str:
    """Natural first message in the owner's style (adapted for niche and tone).

    Follows the owner's best examples: short greeting, personal «why I write»
    story, concrete observation from TG/Instagram, measurable owner case in the
    lead's niche, smooth forecast 2-5 mln RUB/month with methods, soft no-sale
    note, offer and question. No water blocks like «Все процессы...».
    """
    first = greeting_first_name(lead)
    niche = (lead.get("niche_label") or "").strip()
    niche_low = f"{niche} {lead.get('activity') or ''}".lower()
    is_org = not first
    informal = (not is_org) and (niche.strip().lower() in INFORMAL_NICHES)
    esoteric = any(k in niche_low for k in ("эзотер", "таро", "таролог", "астролог", "нумеролог", "духовн", "медиум", "ведьм"))
    psychology = any(k in niche_low for k in ("психолог", "психотерап", "коуч", "психиатр"))
    finance = any(k in niche_low for k in ("инвест", "трейд", "финанс", "крипт", "капитал", "продаж", "бизнес", "предприним"))
    infobiz = informal or any(k in niche_low for k in ("заработ", "монетизац", "продюс", "запуск", "блог", "рилс", "инфобиз"))
    has_insta = any(
        str(s.get("type") or "").lower() == "instagram"
        for s in (lead.get("socials") or [])
        if isinstance(s, dict)
    )
    channels = "ТГ Канал и Инсту" if has_insta else "ТГ Канал"

    # 1) Greeting: real name only, pseudonyms/nicknames get «Добрый день!», with 🙂.
    greeting = greeting_with_smile(lead)

    # 2) Personal «why I write» story + concrete observation (no water, no template).
    seed = sum(ord(c) for c in (str(lead.get("name") or "") + str(lead.get("tg_username") or "")))
    if informal:
        hooks = [
            "Помогал в твоей нише развиваться одному эксперту с нуля и делал анализ конкурентов, тогда и нашел тебя. "
            "С тех пор сохранил тебя в заметке и иногда смотрю, что у тебя нового🔥",
            "Давно слежу за тобой, но как за экспертом: сохранил в заметки, когда делал анализ конкурентов. "
            "С тех пор периодически смотрю, что у тебя нового🔥",
            "Давно наблюдаю за твоим проектом: сохранил в заметки, когда изучал конкурентов в твоей нише. "
            "Иногда смотрю, как ты развиваешься🔥",
        ]
    else:
        hooks = [
            "Помогал в вашей нише развиваться одному эксперту с нуля и делал анализ конкурентов, тогда и нашел вас. "
            "С тех пор сохранил вас в заметке и иногда смотрю, что у вас нового🔥",
            "Давно слежу за вами, но как за экспертом: сохранил в заметки, когда делал анализ конкурентов. "
            "С тех пор периодически смотрю, что у вас нового🔥",
            "Давно наблюдаю за вашим проектом: сохранил в заметки, когда изучал конкурентов в вашей нише. "
            "Иногда смотрю, как вы развиваетесь🔥",
        ]
    hook = hooks[seed % len(hooks)]

    names: list[str] = []
    for prod in lead.get("products") or []:
        nm = _clean_product_name(str(prod.get("name") or ""))
        if nm and nm not in names:
            names.append(nm)
        if len(names) >= 2:
            break
    if informal:
        if len(names) >= 2:
            opener = f"А тут посмотрел твой {channels} - вижу, что у тебя уже есть {_lower_first(names[0])} и {_lower_first(names[1])}."
        elif names:
            opener = f"А тут посмотрел твой {channels} - вижу, что у тебя уже есть {_lower_first(names[0])}."
        else:
            opener = f"А тут посмотрел твой {channels} - контент цепляет, читается легко."
    elif is_org:
        if len(names) >= 2:
            opener = f"А тут посмотрел ваш {channels} - вижу, что у вас уже есть {_lower_first(names[0])} и {_lower_first(names[1])}."
        elif names:
            opener = f"А тут посмотрел ваш {channels} - вижу, что у вас уже есть {_lower_first(names[0])}."
        else:
            opener = f"А тут посмотрел ваш {channels} - заметно, что у вас сильная команда и серьёзный подход к обучению."
    else:
        if len(names) >= 2:
            opener = f"А тут посмотрел ваш {channels} - вижу, что у вас уже есть {_lower_first(names[0])} и {_lower_first(names[1])}."
        elif names:
            opener = f"А тут посмотрел ваш {channels} - вижу, что у вас уже есть {_lower_first(names[0])}."
        else:
            opener = f"А тут посмотрел ваш {channels} - понравилось, как вы подаёте материал: спокойно и по делу."

    # 3) Concrete measurable owner case in the lead's niche (soft intro, not salesy).
    if esoteric:
        owner = (
            "А сам я занимаюсь маркетингом и продюсированием, есть опыт в эзотерике. "
            "За 5 месяцев с нуля вывел эксперта на 3 млн рублей в месяц."
        )
    elif psychology:
        owner = (
            "А сам я занимаюсь маркетингом и продюсированием, есть опыт в нише психологии. "
            "В одном из проектов в этой нише удалось выйти на 3 250 000 рублей выручки."
        )
    elif infobiz:
        owner = (
            "А сам я занимаюсь продюсированием и маркетингом. С нуля без аудитории за 5 месяцев "
            "вывел школу на 3 млн рублей в месяц."
        )
    elif finance:
        owner = (
            "А сам я занимаюсь маркетингом и продюсированием, есть опыт в инвестициях и трейдинге: "
            "выводил эксперта на 3 млн рублей в месяц."
        )
    elif niche:
        owner = (
            f"А сам я занимаюсь маркетингом и продюсированием, есть опыт в нише «{niche}»: "
            "выводил эксперта на 3 млн рублей в месяц."
        )
    else:
        owner = (
            "А сам я занимаюсь маркетингом и продюсированием, есть опыт в вашей нише: "
            "выводил эксперта на 3 млн рублей в месяц."
        )

    # 4) Smooth bridge: same potential + methods + forecast 2-5 mln for every niche.
    if informal:
        potential = (
            "Вижу такой же потенциал и у тебя: можно зайти через новые каналы трафика, которые ты сейчас "
            "не используешь, и выйти на 2-5 млн рублей в месяц."
        )
    else:
        potential = (
            "Вижу такой же потенциал и у вас: можно зайти через новые каналы трафика, которые вы сейчас "
            "не используете, и выйти на 2-5 млн рублей в месяц."
        )

    # 5) Soft «no selling intent», offer and question.
    if informal:
        no_sale = "Нет цели тебе что-то продавать или навязывать, уверен, спама тебе и так хватает."
        offer = "Хотел бы просто поделиться идеями и показать, где в твоём проекте можно поднять продажи."
        question = "Можем обсудить здесь?"
    else:
        no_sale = "Нет цели вам что-то продавать или навязывать, уверен, спама вам и так хватает."
        offer = "Хотел бы просто поделиться идеями и показать, где можно усилить ваш проект."
        question = "Скажите, можем обсудить это прямо здесь, в переписке?"

    def compose() -> str:
        paragraphs = [greeting, hook, opener, owner, potential, no_sale, offer, question]
        cleaned = [re.sub(r"[ \t]+", " ", p).strip() for p in paragraphs if p and p.strip()]
        return "\n\n".join(cleaned)

    text = compose()
    if len(text) > MAX_FIRST:
        opener = _trim_sentence(opener, 110)
        text = compose()
    if len(text) > MAX_FIRST:
        hook = _trim_sentence(hook, 80)
        text = compose()
    fillers = (
        ["Если интересно, могу коротко прислать пару идей по твоему проекту.", "Буду признателен за короткий ответ."]
        if informal else
        ["Если интересно, могу коротко прислать пару идей по вашему проекту.", "Буду признателен за короткий ответ."]
    )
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
    greeting = greeting_with_smile(lead)
    text = (
        f"{greeting}\n\n"
        "Писал вам пару дней назад. Возможно, не заметили сообщение или пропустили.\n\n"
        "Подскажите, актуально ли сейчас обсудить идеи по росту вашего проекта? "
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

    def _style_allows_ty(self, lead: dict[str, Any] | None = None) -> bool:
        """Owner examples or informal niche (infobiz/bloggers) decide «ты»; default is «вы»."""
        raw = getattr(self.settings, "style_examples_path", None)
        if raw:
            path = Path(raw)
            try:
                if path.exists() and path.is_file():
                    text = path.read_text(encoding="utf-8")
                    if text.strip() and _TY_RE.search(text):
                        return True
            except OSError:
                pass
        if lead:
            niche = str(lead.get("niche_label") or "").strip().lower()
            if niche in INFORMAL_NICHES:
                return True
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
            "Напиши первое персонализированное сообщение эксперту в ТГ Канал в стиле примеров владельца. "
            "Используй только данные ниже, не придумывай факты о лиде. "
            "Приветствие строго: «Имя, добрый день!🙂» (имя из поля greeting_name), а если поле greeting_name пустое "
            "(псевдоним, ник, бренд, организация) — просто «Добрый день!🙂». Никогда не используй псевдоним как имя. "
            "Смайлики пиши слитно, без пробела перед ними, и только уместные, всего в сообщении не больше 2: 🙂 сразу после "
            "приветствия и один 🔥 в конце легенды без точки перед ним (например «...иногда смотрю, как вы развиваетесь🔥»). "
            "Не рассыпай эмодзи по тексту. "
            "Пиши «ТГ Канал» вместо Telegram/Телеграм, «Инста» вместо Instagram. "
            "Не используй длинные тире (—, –), только обычный дефис или запятую. "
            "Длина 500-1100 символов, целься в 500-750: коротко, живо, без воды. "
            "Обращение: официальное «вы» для финансов, психологии, эзотерики, образования; для инфоблога/блогеров "
            "с рилсами и личных брендов в мягких нишах допустимо «ты» (см. пример 6). "
            "Анализируй и ТГ Канал, и Инсту (если они есть в данных): опирайся на описание канала, посты и закреплённые "
            "посты; вплети 1-2 конкретные живые детали из обеих площадок, не по шаблону, под конкретный проект и его "
            "основной бизнес. Не смешивай посторонние компании и чужие проекты, пиши только про основную деятельность эксперта. "
            "Структура (как в лучших примерах 7-8): приветствие; короткая живая легенда, почему ты вообще пишешь "
            "(«помогал эксперту в вашей нише с нуля, делал анализ конкурентов, тогда и нашел вас. С тех пор сохранил "
            "вас в заметке и периодически наблюдаю за проектом»); плавный переход «А тут решил посмотреть ваш ТГ Канал "
            "и Инсту» и конкретное наблюдение (что именно увидел: продукты, формат обучения, оплата); затем мягко "
            "«А сам я занимаюсь комплексным маркетингом и продюсированием, есть опыт в вашей нише» и конкретный "
            "измеримый кейс владельца именно в этой нише (за 5 месяцев с нуля вывел эксперта на 3 млн рублей в месяц, "
            "можно аккуратно и правдоподобно, без абсурда и гарантий); плавный переход «вижу такой же потенциал и в "
            "вашем проекте», методы (новые каналы трафика, система привлечения учеников/клиентов, упаковка) и прогноз "
            "выхода на 2-5 млн рублей в месяц для ЛЮБОЙ ниши; короткая фраза без продающего контекста («Нет цели вам "
            "что-то продавать или навязывать, уверен, спама вам и так приходит много»); простое предложение поделиться "
            "идеями и вопрос «Скажите, можем обсудить это прямо здесь, в переписке?». "
            "НЕ начинай сообщение с «Сразу скажу: я занимаюсь комплексным маркетингом и продюсированием» — это звучит "
            "как продажа, сначала наблюдение и живая легенда, о себе упомяни позже и мягко. "
            "НЕ указывай @ники, @username и названия чужих каналов, НЕ перечисляй количество подписчиков — это выглядит "
            "как спам. Пиши просто «на вашем ТГ Канале». "
            "НЕ пиши водяные абзацы и шаблонные блоки: «Основа моего подхода — не разовые запуски...», «В вашем случае "
            "вижу потенциал в масштабировании обучения...». Сообщение не должно выглядеть как "
            "рассылка, нейрослоп или продающий скрипт: живой человек пишет по-человечески, с плавным переходом. "
            "ЗАПРЕЩЁННЫЙ НЕЙРОСЛОП: «сильный фундамент», «отличный старт», «правильный шаг», «смотрится очень органично», "
            "«проверенный кейс», «точки роста», «наработки», «продуктовая линейка», «выстраивание», «Также вижу», "
            "«не просто..., а...», «не только..., но и...», тройки однородных перечислений ради красоты, фразы "
            "«это показывает, что люди уже следят», «это правильный шаг», «это отличный старт», канцелярит и "
            "симметричные шаблонные абзацы. Пиши неровно и по-человечески: одна конкретная деталь вместо списка, "
            "короткие живые фразы, можно лёгкую разговорную интонацию."
            "Первая фраза после приветствия — живая личная легенда/наблюдение, НЕ «Нашел ваш ТГ Канал и посмотрел "
            "публикации — сразу видно, что вы говорите с аудиторией на одном языке». "
            "Пиши только на русском языке, без лишних английских слов и без названий служебных полей. "
            "Пиши живо, как в примерах: НЕ пересказывай карточку, НЕ пиши «чем вы занимаетесь: …», "
            "«Обратил внимание: …», «На вашем канале около N подписчиков», «Увидел, что у вас уже есть: …; …», "
            "«Аудитория N подписчиков», не перечисляй факты и продукты списком — вплети 1-2 конкретные детали "
            "в обычные живые предложения. "
            "ФОРМАТИРОВАНИЕ ОБЯЗАТЕЛЬНО: 5-8 абзацев по 1-3 предложения, между абзацами пустая строка "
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
            candidate = sanitize_message(candidate, lead)
            ok, reason = validate_first_message(candidate, lead, allow_ty=allow_ty)
            if ok:
                text = candidate.strip()
                source = "llm"
                break
            feedback = reason
        if text is None:
            fallback = sanitize_message(fallback_first_message(lead), lead)
            ok, reason = validate_first_message(fallback, lead, allow_ty=True)
            if not ok:
                raise MessageGenerationError(f"Не удалось подготовить сообщение: {reason}")
            text = fallback
            source = "fallback"
            self.db.log(
                session_id=lead.get("session_id"), lead_id=lead_id, event_type="message_fallback",
                message=f"LLM-сообщение не прошло проверку ({feedback or 'нет валидного ответа'}) - "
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
            candidate = sanitize_message(candidate, lead)
            ok, reason = validate_followup_message(candidate, lead, allow_ty=allow_ty)
            if ok:
                text = candidate.strip()
                break
            feedback = reason
        if text is None:
            text = sanitize_message(fallback_followup_message(lead), lead)
        ok, reason = validate_followup_message(text, lead, allow_ty=True)
        if not ok:
            raise MessageGenerationError(f"Follow-up не прошёл проверку: {reason}")
        self.db.update_lead(lead_id, message_followup=text)
        self.db.log(
            session_id=lead.get("session_id"), lead_id=lead_id, event_type="followup_prepared",
            message=f"Повторное сообщение подготовлено ({len(text)} символов)",
        )
        return text
