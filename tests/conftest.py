from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import AccountConfig, Settings  # noqa: E402
from app.context import ContextManager  # noqa: E402
from app.db import Database  # noqa: E402
from app.llm import LLMNotConfigured, LLMResponse  # noqa: E402
from app.ratelimit import SendGate  # noqa: E402


class FakeLLM:
    """Scripted LLM: a list of responses or a callable(messages, kwargs)."""

    def __init__(self, responses: Any = None, *, default_error: Exception | None = None):
        self.responses = list(responses) if isinstance(responses, list) else responses
        self.calls: list[dict[str, Any]] = []
        self.default_error = default_error

    def chat(self, messages, *, temperature=0.3, max_tokens=None, json_mode=False, timeout=None):
        self.calls.append(
            {"messages": messages, "temperature": temperature, "max_tokens": max_tokens, "json_mode": json_mode}
        )
        if callable(self.responses):
            result = self.responses(messages, json_mode=json_mode)
        elif isinstance(self.responses, list):
            if not self.responses:
                raise AssertionError("FakeLLM: no scripted responses left")
            result = self.responses.pop(0)
        else:
            result = self.responses
        if isinstance(result, Exception):
            raise result
        if isinstance(result, LLMResponse):
            return result
        if isinstance(result, dict):
            return LLMResponse(content=json.dumps(result, ensure_ascii=False), total_tokens=100)
        return LLMResponse(content=str(result), total_tokens=100)

    def close(self):
        pass


class FakeTelegramRuntime:
    """In-memory Telegram runtime used by pipeline/worker tests."""

    def __init__(self, connected: list[str] | None = None):
        self._connected = list(connected if connected is not None else ["main"])
        self.sent: list[dict[str, Any]] = []
        self.next_error: Exception | None = None
        self.on_incoming = None
        self._id = 1000
        self._user_ids: dict[str, int] = {}

    def connected_accounts(self) -> list[str]:
        return list(self._connected)

    def send_message(self, account_name: str, username: str, text: str) -> dict[str, Any]:
        if self.next_error is not None:
            err = self.next_error
            self.next_error = None
            raise err
        self._id += 1
        self.sent.append({"account": account_name, "username": username, "text": text, "id": self._id})
        uid = self._user_ids.setdefault(username.lower(), 500000 + len(self._user_ids))
        return {"message_id": self._id, "user_id": uid}

    def start(self):
        pass

    def stop(self):
        pass

    def public_accounts(self):
        return [
            {
                "name": "main", "phone_masked": "***0000", "warmed": False, "daily_limit": 40,
                "status": "active", "connected": True, "has_session": True, "sent_today": 0,
                "sent_hour": 0, "hour_limit": 20, "flood_count_today": 0, "pace_multiplier": 1.0,
                "cooldown_until": None, "next_allowed_at": None, "last_error": None,
                "pending_login": False, "has_proxy": False,
            }
        ]

    def start_login(self, name: str):
        raise RuntimeError("not used in tests")

    def submit_code(self, name: str, code: str):
        raise RuntimeError("not used in tests")

    def submit_password(self, name: str, password: str):
        raise RuntimeError("not used in tests")


@pytest.fixture
def settings(tmp_path) -> Settings:
    s = Settings(
        data_dir=tmp_path / "data",
        prompts_dir=ROOT / "app" / "prompts",
        web_dir=ROOT / "web",
        nvidia_api_key="",
        token_limit=500_000,
        target_leads=10,
        time_limit_minutes=30,
        scheduler_interval=0.5,
        max_concurrent_sessions=3,
        tgden_min_interval=0.0,
        search_max_web_queries_per_lead=1,
    )
    s.ensure_dirs()
    return s


@pytest.fixture
def db(settings) -> Database:
    return Database(settings.db_path)


@pytest.fixture
def niche(db):
    return db.get_niche_by_slug("psychology")


def make_session(db: Database, niche_id: int, **kwargs) -> dict[str, Any]:
    return db.create_session(
        niche_id,
        mode=kwargs.get("mode", "full"),
        target_leads=kwargs.get("target_leads", 10),
        time_limit_minutes=kwargs.get("time_limit_minutes", 60),
        token_limit=kwargs.get("token_limit", 500_000),
    )


def make_ctx(db, settings, session_id: int, role: str = "searcher", llm=None, **kwargs) -> ContextManager:
    return ContextManager(db, settings, session_id, role, llm or FakeLLM([]), **kwargs)


def make_lead(db: Database, niche: dict, **fields) -> dict[str, Any]:
    extra_keys = {
        "message_first", "message_followup", "message_status", "first_touch_at", "followup_due_at",
        "followup_sent_at", "replied_at", "dead_after", "notes", "last_error",
    }
    extras = {k: fields.pop(k) for k in list(fields.keys()) if k in extra_keys}
    data = {
        "niche_id": niche["id"],
        "session_id": fields.pop("session_id", None),
        "name": fields.pop("name", "Марк Бартон"),
        "niche_label": niche["name"],
        "activity": fields.pop("activity", "Психолог, автор канала о психологии"),
        "contact_type": fields.pop("contact_type", "telegram"),
        "contact_url": fields.pop("contact_url", "https://t.me/markbarton_dm"),
        "tg_username": fields.pop("tg_username", "markbarton_mb"),
        "subscribers": fields.pop("subscribers", 86000),
        "website": fields.pop("website", "https://barton.ru"),
        "socials": fields.pop("socials", [{"type": "telegram", "url": "https://t.me/markbarton_mb", "followers": 86000}]),
        "products": fields.pop("products", [{"name": "Клуб", "price": "20 900 ₽ в год", "source": "сайт"}]),
        "sources": fields.pop("sources", [{"type": "tgden", "title": "tgden", "url": "https://t.me/markbarton_mb"}]),
        "status": fields.pop("status", "new"),
        "raw": fields.pop("raw", {"evidence": {"search_results": [], "website": None, "tme": None}}),
    }
    data.update(fields)
    lead_id = db.create_lead(data)
    if extras:
        db.update_lead(lead_id, **extras)
    return db.get_lead(lead_id)


ANALYSIS_JSON = {
    "activity_summary": "Психолог, ведёт канал и продаёт клуб",
    "monetization": ["Продажа годового клуба", "Личные консультации"],
    "products": [{"name": "Клуб «Бартон»", "price": "20 900 ₽ в год", "evidence": "страница сайта barton.ru"}],
    "marketing_tools": ["Telegram-канал", "Бесплатные разборы"],
    "growth_points": ["Запуск группы сопровождения", "Воронка с бесплатным диагностическим уроком"],
    "services_we_offer": ["Продюсирование запуска группы", "Настройка воронки"],
    "facts": [
        {"claim": "Ведёт Telegram-канал на 86 000 подписчиков", "source": "t.me"},
        {"claim": "Продаёт клуб за 20 900 ₽ в год", "source": "сайт barton.ru"},
    ],
    "hypotheses": [{"claim": "Можно запустить групповой формат", "basis": "уже есть аудитория и продукт"}],
    "missing_data": ["нет данных о выручке"],
}


def valid_first_message(lead_name: str = "Марк Бартон") -> str:
    first = lead_name.split()[0] if lead_name else ""
    greeting = f"{first}, добрый день! 🙂" if first else "Добрый день! 🙂"
    text = (
        f"{greeting}\n\n"
        "Помогал в вашей нише развиваться одному эксперту с нуля и делал анализ конкурентов, тогда и нашел вас. "
        "С тех пор сохранил вас в заметке и периодически смотрю, что у вас нового.\n\n"
        "Нашел ваш ТГ Канал, посмотрел публикации и сайт, чтобы понять, как у вас сейчас выстроен маркетинг.\n\n"
        "Увидел, что у вас уже есть клуб «Бартон» за 20 900 ₽ в год.\n\n"
        "Похоже, у вас уже есть понятная линейка продуктов, с которой можно работать дальше.\n\n"
        "Вижу потенциал в запуске группы сопровождения и воронки с бесплатным диагностическим уроком.\n\n"
        "Сам занимаюсь комплексным маркетингом и продюсированием, есть опыт создания и продажи образовательных продуктов.\n\n"
        "Хотел бы поделиться идеями и показать, что можно усилить в вашем проекте.\n\n"
        "Скажите, можем обсудить это сейчас тут, в переписке?"
    )
    assert 500 <= len(text) <= 1100, len(text)
    return text


def wait_until(predicate, timeout: float = 8.0, interval: float = 0.05):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())
