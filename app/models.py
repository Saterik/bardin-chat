"""Shared domain constants: lead statuses, labels, contact types."""

from __future__ import annotations

STATUS_NEW = "new"
STATUS_ANALYZED = "analyzed"
STATUS_MESSAGE_READY = "message_ready"
STATUS_FIRST_TOUCH = "first_touch"
STATUS_FOLLOW_UP = "follow_up"
STATUS_REPLIED = "replied"
STATUS_QUALIFIED = "qualified"
STATUS_CALL_AGREED = "call_agreed"
STATUS_SALES_CALL = "sales_call"
STATUS_CONTRACT = "contract"
STATUS_REJECTED = "rejected"
STATUS_DEAD = "dead"
STATUS_UNUSABLE = "unusable"

STATUS_LABELS: dict[str, str] = {
    STATUS_NEW: "Новый клиент",
    STATUS_ANALYZED: "Анализ проведён",
    STATUS_MESSAGE_READY: "Сообщение подготовлено",
    STATUS_FIRST_TOUCH: "Первое касание",
    STATUS_FOLLOW_UP: "Повторное касание",
    STATUS_REPLIED: "Получен ответ",
    STATUS_QUALIFIED: "Квалификация проведена",
    STATUS_CALL_AGREED: "Согласился на диагностический созвон",
    STATUS_SALES_CALL: "Продающий созвон",
    STATUS_CONTRACT: "Заключение договора",
    STATUS_REJECTED: "Отклонён",
    STATUS_DEAD: "Мёртв (нет ответа после follow-up)",
    STATUS_UNUSABLE: "Непригодный (нет контакта)",
}

# Statuses that stop any further automatic outreach.
TERMINAL_STATUSES = {STATUS_REJECTED, STATUS_DEAD, STATUS_CONTRACT, STATUS_UNUSABLE}

# Statuses from which a follow-up may be scheduled / sent.
AWAITING_REPLY_STATUSES = {STATUS_FIRST_TOUCH, STATUS_FOLLOW_UP}

# Statuses that mean the lead is already engaged in a dialogue (never auto-message).
DIALOGUE_STATUSES = {
    STATUS_REPLIED,
    STATUS_QUALIFIED,
    STATUS_CALL_AGREED,
    STATUS_SALES_CALL,
    STATUS_CONTRACT,
    STATUS_REJECTED,
    STATUS_DEAD,
}

# Statuses in which an incoming message should mark the lead as "replied".
REPLYABLE_STATUSES = {STATUS_FIRST_TOUCH, STATUS_FOLLOW_UP}

STATUS_ORDER = [
    STATUS_NEW,
    STATUS_ANALYZED,
    STATUS_MESSAGE_READY,
    STATUS_FIRST_TOUCH,
    STATUS_FOLLOW_UP,
    STATUS_REPLIED,
    STATUS_QUALIFIED,
    STATUS_CALL_AGREED,
    STATUS_SALES_CALL,
    STATUS_CONTRACT,
    STATUS_REJECTED,
    STATUS_DEAD,
    STATUS_UNUSABLE,
]

# Keywords that signal an explicit refusal in an incoming reply.
REFUSAL_PATTERNS = [
    "не интересно",
    "неинтересно",
    "не актуально",
    "неактуально",
    "не нужно",
    "не надо",
    "отпишитесь",
    "отпишись",
    "отстаньте",
    "не пишите",
    "не беспокойте",
    "уберите меня",
    "спам",
    "заблокирую",
    "жалобу",
]

ROLE_LABELS = {
    "searcher": "Поиск и анализ экспертов",
    "outreach": "Подготовка и отправка сообщений",
    "listener": "Ответы и повторные касания",
}

MODE_LABELS = {
    "full": "Полный цикл",
    "search": "Только поиск",
    "outreach": "Только рассылка",
}


def is_refusal(text: str) -> bool:
    low = (text or "").lower().replace("ё", "е")
    return any(p in low for p in REFUSAL_PATTERNS)
