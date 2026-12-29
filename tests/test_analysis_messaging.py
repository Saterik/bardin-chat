from __future__ import annotations

import json

import pytest

from app.analysis import AnalysisError, AnalysisService, build_dossier, normalize_analysis
from app.llm import LLMError, LLMNotConfigured, LLMResponse
from app.messaging import (
    MAX_FIRST,
    MIN_FIRST,
    MessageGenerationError,
    MessageService,
    build_brief,
    fallback_first_message,
    fallback_followup_message,
    validate_first_message,
    validate_followup_message,
)
from tests.conftest import (
    ANALYSIS_JSON,
    FakeLLM,
    make_ctx,
    make_lead,
    make_session,
    valid_first_message,
)

VALID_FOLLOWUP = (
    "Добрый день, Марк! Писал вам пару дней назад по поводу вашего проекта. "
    "Возможно, не заметили сообщение или пропустили. Подскажите, актуален ли вам сейчас "
    "маркетинг и подготовка запуска? Буду признателен за короткий ответ."
)


def lead_with_analysis(db, niche, **overrides):
    data = {
        "analysis": {**ANALYSIS_JSON, "meta": {"fallback": False}},
        "products": [{"name": "Клуб «Бартон»", "price": "20 900 ₽ в год", "source": "сайт"}],
        "status": "analyzed",
    }
    data.update(overrides)
    return make_lead(db, niche, **data)


# ---------------------------------------------------------------------- analysis
def test_analyze_lead_with_llm(db, settings, niche):
    session = make_session(db, niche["id"])
    lead = make_lead(db, niche, session_id=session["id"], status="new")
    llm = FakeLLM([json.dumps(ANALYSIS_JSON, ensure_ascii=False)])
    ctx = make_ctx(db, settings, session["id"], "searcher", llm)
    updated = AnalysisService(db, settings).analyze_lead(lead["id"], ctx)

    assert updated["status"] == "analyzed"
    a = updated["analysis"]
    assert a["activity_summary"] == ANALYSIS_JSON["activity_summary"]
    assert a["facts"][0]["claim"].startswith("Ведёт Telegram-канал")
    assert a["facts"][0]["source"] == "t.me"
    assert a["hypotheses"][0]["basis"] == "уже есть аудитория и продукт"
    assert a["meta"]["fallback"] is False
    # products from analysis are copied into the card
    assert updated["products"] == [{"name": "Клуб «Бартон»", "price": "20 900 ₽ в год", "source": "страница сайта barton.ru"}]
    # LLM got the dossier and JSON mode; system instructions separate facts/hypotheses
    call = llm.calls[0]
    assert call["json_mode"] is True
    assert "Психолог, автор канала о психологии" in call["messages"][-1]["content"]
    assert "Используй только эти данные" in call["messages"][-1]["content"]
    assert "подтверждённые факты отделяй от маркетинговых гипотез" in call["messages"][0]["content"].lower()
    assert any(e["type"] == "analysis_done" for e in db.list_events(lead_id=lead["id"]))


def test_analyze_lead_retries_invalid_json_then_succeeds(db, settings, niche):
    session = make_session(db, niche["id"])
    lead = make_lead(db, niche, session_id=session["id"], status="new")
    llm = FakeLLM(["не json вообще", json.dumps(ANALYSIS_JSON, ensure_ascii=False)])
    ctx = make_ctx(db, settings, session["id"], "searcher", llm)
    updated = AnalysisService(db, settings).analyze_lead(lead["id"], ctx)
    assert updated["status"] == "analyzed"
    assert len(llm.calls) == 2
    assert "предыдущий ответ не удалось разобрать как JSON" in llm.calls[1]["messages"][-1]["content"]


def test_analyze_lead_fails_after_two_invalid_answers(db, settings, niche):
    session = make_session(db, niche["id"])
    lead = make_lead(db, niche, session_id=session["id"], status="new")
    llm = FakeLLM(["мусор", "ещё мусор"])
    ctx = make_ctx(db, settings, session["id"], "searcher", llm)
    with pytest.raises(AnalysisError):
        AnalysisService(db, settings).analyze_lead(lead["id"], ctx)
    assert db.get_lead(lead["id"])["status"] == "new"


def test_analyze_lead_fallback_without_llm(db, settings, niche):
    session = make_session(db, niche["id"])
    lead = make_lead(db, niche, session_id=session["id"], status="new")
    llm = FakeLLM([LLMNotConfigured("нет ключа")])
    ctx = make_ctx(db, settings, session["id"], "searcher", llm)
    updated = AnalysisService(db, settings).analyze_lead(lead["id"], ctx)
    assert updated["status"] == "analyzed"
    a = updated["analysis"]
    assert a["meta"]["fallback"] is True
    assert a["monetization"] == ["данных нет"]
    assert a["growth_points"] == ["данных нет"]
    assert a["facts"] and a["facts"][0]["claim"].startswith("Эксперт/проект")
    assert any(e["type"] == "analysis_fallback" and e["level"] == "warn" for e in db.list_events(lead_id=lead["id"]))


def test_analysis_missing_contact_marks_unusable(db, settings, niche):
    session = make_session(db, niche["id"])
    lead = make_lead(db, niche, session_id=session["id"], status="new", contact_type="none", contact_url=None)
    ctx = make_ctx(db, settings, session["id"], "searcher", FakeLLM([json.dumps(ANALYSIS_JSON)]))
    updated = AnalysisService(db, settings).analyze_lead(lead["id"], ctx)
    assert updated["status"] == "unusable"


def test_normalize_analysis_fills_no_data():
    norm = normalize_analysis({"activity_summary": "", "facts": [], "hypotheses": [], "products": [], "monetization": None})
    assert norm["activity_summary"] == "данных нет"
    assert norm["monetization"] == ["данных нет"]
    assert norm["marketing_tools"] == ["данных нет"]
    assert norm["facts"] == [{"claim": "данных нет", "source": "—"}]
    assert norm["hypotheses"] == [{"claim": "данных нет", "basis": "—"}]
    assert norm["products"] == []

    norm2 = normalize_analysis({
        "monetization": "Продажи курса",
        "products": ["Курс", {"name": "Клуб", "price": "", "evidence": "сайт"}],
        "facts": ["Факт без источника"],
        "hypotheses": [{"claim": "Гипотеза", "basis": "логика"}],
    })
    assert norm2["monetization"] == ["Продажи курса"]
    assert norm2["products"][0] == {"name": "Курс", "price": "цена не указана", "evidence": ""}
    assert norm2["products"][1]["price"] == "цена не указана"
    assert norm2["facts"] == [{"claim": "Факт без источника", "source": "не указан"}]
    assert norm2["hypotheses"] == [{"claim": "Гипотеза", "basis": "логика"}]


def test_build_dossier_includes_evidence_only(db, niche):
    lead = make_lead(db, niche, raw={"evidence": {
        "tme": {"kind": "channel", "subscribers": 86000, "title": "Канал", "description": "Описание канала",
                "posts": [{"text": "Пост про клуб за 20 900 ₽"}]},
        "website": {"url": "https://barton.ru", "title": "Сайт", "description": "Клуб", "text": "Текст сайта", "prices": ["20 900 ₽"]},
        "search_results": [{"title": "VK", "url": "https://vk.com/barton", "snippet": "Сниппет"}],
    }})
    dossier = build_dossier(lead)
    assert "Описание канала" in dossier and "Пост про клуб" in dossier
    assert "Текст сайта" in dossier and "https://vk.com/barton" in dossier
    assert "20 900 ₽" in dossier


# ---------------------------------------------------------------------- message validation
def test_validate_first_message_rules():
    lead = make_lead(db, niche_placeholder := None) if False else None  # noqa: F841
    # Use a plain dict lead for pure validation tests.
    lead = {
        "name": "Марк Бартон", "activity": "Психолог", "subscribers": 86000,
        "products": [{"name": "Клуб", "price": "20 900 ₽ в год", "source": "сайт"}],
        "raw": {"evidence": {"website": {"url": "https://barton.ru", "text": "Клуб 20 900 ₽ в год", "links": ["https://t.me/barton_dm"]}}},
        "socials": [{"type": "telegram", "url": "https://t.me/barton_dm"}],
    }
    ok, reason = validate_first_message(valid_first_message(), lead)
    assert ok, reason
    assert validate_first_message("Коротко", lead)[0] is False
    assert validate_first_message("а" * (MAX_FIRST + 1), lead)[0] is False
    assert "заглушка" in validate_first_message("Добрый день, [Имя]! " + "а" * 700, lead)[1]
    assert "данных нет" in validate_first_message("Добрый день! данных нет " + "а" * 700, lead)[1]
    bad_url = valid_first_message().replace("Хотел бы поделиться", "Сайт https://fake-site.example/ Хотел бы поделиться")
    ok, reason = validate_first_message(bad_url, lead)
    assert not ok and "ссылка не из карточки" in reason
    bad_price = valid_first_message().replace("20 900 ₽", "99 999 ₽")
    ok, reason = validate_first_message(bad_price, lead)
    assert not ok and "цена не подтверждена" in reason
    # A link that exists in the card is allowed.
    good_url = valid_first_message().replace("Хотел бы поделиться", "Подробнее: https://barton.ru Хотел бы поделиться")
    assert validate_first_message(good_url, lead)[0] is True
    # Card-dump / robotic phrases are rejected.
    robotic = valid_first_message().replace(
        "Скажите, можем", "Обратил внимание: у вас есть клуб. Скажите, можем"
    )
    ok, reason = validate_first_message(robotic, lead)
    assert not ok and "карточк" in reason
    robotic2 = valid_first_message().replace(
        "Нашел ваш ТГ Канал", "Нашел ваш ТГ Канал и изучил, чем вы занимаетесь: психолог"
    )
    assert validate_first_message(robotic2, lead)[0] is False
    robotic3 = valid_first_message().replace(
        "Нашел ваш ТГ Канал, посмотрел публикации и сайт, чтобы понять, как у вас сейчас выстроен маркетинг.",
        "Нашел ваш ТГ Канал и посмотрел публикации — сразу видно, что вы говорите с аудиторией на одном языке 🙂",
    )
    ok, reason = validate_first_message(robotic3, lead)
    assert not ok and ("карточк" in reason or "длинные тире" in reason)

    # Owner formatting rules: no long dashes, «ТГ Канал» instead of Telegram.
    dash_text = valid_first_message().replace("Нашел ваш ТГ Канал", "Нашел ваш ТГ Канал — очень крутой")
    ok, reason = validate_first_message(dash_text, lead)
    assert not ok and "длинные тире" in reason
    tg_text = valid_first_message().replace("ТГ Канал", "Telegram-канал", 1)
    ok, reason = validate_first_message(tg_text, lead)
    assert not ok and "ТГ Канал" in reason
    # Spammy @handles and subscriber counts are rejected.
    mention_text = valid_first_message().replace("ТГ Канал", "ТГ Канал @somechannel", 1)
    ok, reason = validate_first_message(mention_text, lead)
    assert not ok and "@ники" in reason
    subs_text = valid_first_message().replace("ТГ Канал", "ТГ Канал на 9220 подписчиков", 1)
    ok, reason = validate_first_message(subs_text, lead)
    assert not ok and "подписчиков" in reason
    # Starting with «Сразу скажу: я занимаюсь...» sounds salesy and is rejected.
    salesy_text = valid_first_message().replace(
        "Нашел ваш ТГ Канал, посмотрел публикации и сайт, чтобы понять, как у вас сейчас выстроен маркетинг.",
        "Сразу скажу: я занимаюсь комплексным маркетингом и продюсированием.",
    )
    ok, reason = validate_first_message(salesy_text, lead)
    assert not ok and "карточк" in reason
    # Too many emojis are rejected; greeting must carry 🙂.
    many_emoji = valid_first_message().replace("у вас уже есть", "у вас уже есть 😄😂🔥")
    ok, reason = validate_first_message(many_emoji, lead)
    assert not ok and "эмодзи" in reason
    no_smile = valid_first_message().replace("🙂", "", 1)
    ok, reason = validate_first_message(no_smile, lead)
    assert not ok and "🙂" in reason

    # Formatting: one merged wall of text must be rejected.
    merged = " ".join(valid_first_message().split("\n"))
    ok, reason = validate_first_message(merged, lead)
    assert not ok and "абзац" in reason
    # A greeting glued to the first paragraph is rejected too.
    glued = valid_first_message().replace("\n\n", " ", 1)
    ok, reason = validate_first_message(glued, lead)
    assert not ok and "приветствие" in reason


def test_validate_rejects_ty_and_foreign_words():
    lead = {
        "name": "Марк Бартон", "activity": "Психолог", "subscribers": 86000,
        "products": [{"name": "Клуб", "price": "20 900 ₽ в год", "source": "сайт"}],
        "raw": {"evidence": {"website": {"url": "https://barton.ru", "text": "Клуб 20 900 ₽ в год"}}},
        "socials": [], "sources": [],
    }
    ty_text = valid_first_message().replace("у вас уже есть", "у тебя уже есть")
    ok, reason = validate_first_message(ty_text, lead)
    assert not ok and "ты" in reason
    assert validate_first_message(ty_text, lead, allow_ty=True)[0] is True

    latin_text = valid_first_message().replace("Скажите, можем", "В hypotheses вижу growth points. Скажите, можем")
    ok, reason = validate_first_message(latin_text, lead)
    assert not ok and "английские" in reason
    # Latin words that are brand names / come from the card are allowed.
    brand_text = valid_first_message().replace("Скажите, можем", "Канал в ТГ Канал и YouTube. Скажите, можем")
    assert validate_first_message(brand_text, lead)[0] is True


def test_validate_followup_message_rules():
    lead = {"raw": {}, "products": [], "socials": [], "sources": []}
    ok, reason = validate_followup_message(VALID_FOLLOWUP, lead)
    assert ok, reason
    assert validate_followup_message("Слишком коротко", lead)[0] is False
    assert validate_followup_message("а" * 501, lead)[0] is False
    assert "заглушка" in validate_followup_message("Добрый день, [Имя]! " + "а" * 200, lead)[1]


def test_fallback_messages_are_valid_and_grounded(db, niche):
    minimal = {
        "name": "", "activity": "данных нет", "niche_label": "Психология", "subscribers": None,
        "products": [], "raw": {}, "socials": [], "sources": [], "analysis": None,
    }
    msg = fallback_first_message(minimal)
    assert MIN_FIRST <= len(msg) <= MAX_FIRST, len(msg)
    ok, reason = validate_first_message(msg, minimal)
    assert ok, reason
    assert "данных нет" not in msg

    lead = lead_with_analysis(db, niche)
    msg2 = fallback_first_message(lead)
    assert MIN_FIRST <= len(msg2) <= MAX_FIRST
    assert msg2.startswith("Марк, добрый день!")
    assert "клуб «Бартон»" in msg2  # one natural product detail, not a data dump
    assert "Скажите, можем обсудить это прямо здесь, в переписке?" in msg2
    assert "ТГ Канал" in msg2 and "Telegram" not in msg2 and "Телеграм" not in msg2
    assert "—" not in msg2 and "–" not in msg2
    assert "2-5 млн рублей" in msg2
    for bad in (
        "чем вы занимаетесь", "Обратил внимание:", "На вашем канале около",
        "Увидел, что у вас уже есть:", "сразу видно, что вы говорите с аудиторией на одном языке",
        "Основа моего подхода", "В вашем случае вижу потенциал",
        "Все процессы по созданию продукта",
    ):
        assert bad not in msg2
    ok, reason = validate_first_message(msg2, lead)
    assert ok, reason
    # The fallback reads like the reference examples: 5-9 paragraphs, not a card dump.
    paragraphs = [p for p in msg2.split("\n\n") if p.strip()]
    assert 5 <= len(paragraphs) <= 9, len(paragraphs)
    assert "В одном из проектов в этой нише удалось выйти на 3 250 000 рублей выручки." in msg2
    assert "Вижу такой же потенциал" in msg2
    assert "с тех пор" in msg2.lower()
    assert "А тут посмотрел" in msg2
    assert msg2.startswith("Марк, добрый день!🙂")
    assert "🔥" in msg2
    assert __import__("app.messaging", fromlist=["_emoji_count"])._emoji_count(msg2) <= 2
    # No-selling-intent paragraph goes after the case and before the final question.
    assert "Нет цели вам что-то продавать или навязывать" in msg2
    assert "спама вам и так хватает" in msg2
    assert msg2.index("3 250 000") < msg2.index("Нет цели вам") < msg2.index("прямо здесь, в переписке")

    # Informal infobiz niche gets the «ты» variant like example 6.
    infobiz_lead = lead_with_analysis(db, niche, niche_label="Продюсирование и запуски", name="Кама")
    infobiz_msg = fallback_first_message(infobiz_lead)
    assert infobiz_msg.startswith("Кама, добрый день!")
    assert "ты" in infobiz_msg.lower() or "тебя" in infobiz_msg.lower()
    assert infobiz_msg.endswith("Можем обсудить здесь?")
    assert MIN_FIRST <= len(infobiz_msg) <= MAX_FIRST
    assert validate_first_message(infobiz_msg, infobiz_lead, allow_ty=True)[0] is True

    # Pseudonyms/nicknames get a neutral greeting, no invented name.
    nick_lead = lead_with_analysis(db, niche, name="CIQ")
    nick_msg = fallback_first_message(nick_lead)
    assert nick_msg.startswith("Добрый день!")
    assert "CIQ" not in nick_msg
    assert validate_first_message(nick_msg, nick_lead)[0] is True
    nick_lead2 = lead_with_analysis(db, niche, name="Старый")
    assert fallback_first_message(nick_lead2).startswith("Добрый день!")
    named_lead = lead_with_analysis(db, niche, name="Инна")
    assert fallback_first_message(named_lead).startswith("Инна, добрый день!")

    f = fallback_followup_message(lead)
    assert 180 <= len(f) <= 500
    ok, reason = validate_followup_message(f, lead)
    assert ok, reason


def test_non_expert_organizations_are_filtered(db, settings, niche):
    from app.enrichment import is_non_expert_organization

    assert is_non_expert_organization({"name": "Альфа-Инвестиции"}) is True
    assert is_non_expert_organization({"name": "Сбербанк Инвестиции"}) is True
    assert is_non_expert_organization({"name": "Открытие Брокер"}) is True
    assert is_non_expert_organization({"name": "Кирилл Стулов | Инвестиции в недвижимость"}) is False
    assert is_non_expert_organization({"name": "Психолог Марк Бартон"}) is False
    assert is_non_expert_organization({"name": "Артём Тарасов | Трейдинг Академия"}) is False
    assert is_non_expert_organization({"name": "Университет практической психологии"}) is True

    session = make_session(db, niche["id"])
    bank = make_lead(db, niche, session_id=session["id"], name="Альфа-Инвестиции", status="new")
    llm = FakeLLM([])
    ctx = make_ctx(db, settings, session["id"], "searcher", llm)
    updated = AnalysisService(db, settings).analyze_lead(bank["id"], ctx)
    assert updated["status"] == "unusable"
    assert "банк" in (updated.get("last_error") or "").lower()
    assert llm.calls == []
    assert any(e["type"] == "non_expert_filtered" for e in db.list_events(lead_id=bank["id"]))


def test_dossier_includes_pinned_posts_and_all_channel_posts(db, niche):
    lead = make_lead(db, niche, raw={"evidence": {
        "tme": {
            "kind": "channel", "subscribers": 1000, "title": "Канал", "description": "Описание",
            "pinned_posts": [{"text": "Закреп: мой флагманский курс по инвестициям"}],
            "posts": [{"text": f"Пост номер {i} про продукт и цены"} for i in range(15)],
        },
    }})
    dossier = build_dossier(lead)
    assert "ЗАКРЕПЛЁННЫЕ ПОСТЫ" in dossier
    assert "Закреп: мой флагманский курс по инвестициям" in dossier
    assert "Пост номер 14" in dossier


def test_sanitize_message_applies_owner_formatting_rules():
    from app.messaging import sanitize_message

    lead = {
        "name": "CIQ",
        "products": [{"name": "Клуб", "price": "20 900 ₽ в год"}],
        "raw": {"evidence": {"website": {"text": "Клуб 20 900 ₽ в год"}}},
        "socials": [],
        "sources": [],
    }
    raw = valid_first_message("CIQ").replace("ТГ Канал", "Telegram-канал").replace(
        "Нашел ваш", "Нашел ваш —"
    )
    cleaned = sanitize_message(raw, lead)
    assert cleaned.startswith("Добрый день!")
    assert "ТГ Канал" in cleaned and "Telegram" not in cleaned
    assert "—" not in cleaned and "–" not in cleaned
    ok, reason = validate_first_message(cleaned, lead)
    assert ok, reason

    named = sanitize_message("Старый, добрый день!\n\nТекст", {"name": "Инна"})
    assert named.startswith("Инна, добрый день!🙂")

    # Single line breaks between paragraphs are normalized to blank-line paragraphs.
    single_nl = valid_first_message("CIQ").replace("\n\n", "\n")
    fixed = sanitize_message(single_nl, lead)
    assert "\n\n" in fixed
    ok, reason = validate_first_message(fixed, lead)
    assert ok, reason


# ---------------------------------------------------------------------- first message generation
def test_generate_first_message_success(db, settings, niche):
    session = make_session(db, niche["id"])
    lead = lead_with_analysis(db, niche, session_id=session["id"])
    llm = FakeLLM([json.dumps({"message": valid_first_message()}, ensure_ascii=False)])
    ctx = make_ctx(db, settings, session["id"], "outreach", llm)
    updated = MessageService(db, settings).generate_first_message(lead["id"], ctx)

    assert updated["status"] == "message_ready"
    assert updated["message_status"] == "prepared"
    assert updated["message_first"] == valid_first_message()
    msgs = db.list_messages(lead["id"])
    assert len(msgs) == 1 and msgs[0]["kind"] == "first" and msgs[0]["status"] == "draft"
    call = llm.calls[0]
    assert call["json_mode"] is True
    assert "первое личное сообщение" in call["messages"][0]["content"]
    assert "500-1100" in call["messages"][-1]["content"]
    assert "Ведёт Telegram-канал" in call["messages"][-1]["content"]  # confirmed facts in brief
    events = db.list_events(lead_id=lead["id"])
    assert any(e["type"] == "message_prepared" for e in events)


def test_generate_first_message_retries_after_validation_failure(db, settings, niche):
    session = make_session(db, niche["id"])
    lead = lead_with_analysis(db, niche, session_id=session["id"])
    llm = FakeLLM([
        json.dumps({"message": "Слишком короткое сообщение"}, ensure_ascii=False),
        json.dumps({"message": valid_first_message()}, ensure_ascii=False),
    ])
    ctx = make_ctx(db, settings, session["id"], "outreach", llm)
    updated = MessageService(db, settings).generate_first_message(lead["id"], ctx)
    assert updated["status"] == "message_ready"
    assert updated["message_first"] == valid_first_message()
    assert len(llm.calls) == 2
    assert "ИСПРАВЬ ПРЕДЫДУЩИЙ ВАРИАНТ" in llm.calls[1]["messages"][-1]["content"]
    assert "слишком короткое" in llm.calls[1]["messages"][-1]["content"]


def test_generate_first_message_uses_fallback_when_llm_not_configured(db, settings, niche):
    session = make_session(db, niche["id"])
    lead = lead_with_analysis(db, niche, session_id=session["id"])
    llm = FakeLLM([LLMNotConfigured("LLM API key не настроен")])
    ctx = make_ctx(db, settings, session["id"], "outreach", llm)
    updated = MessageService(db, settings).generate_first_message(lead["id"], ctx)
    assert updated["status"] == "message_ready"
    assert MIN_FIRST <= len(updated["message_first"]) <= MAX_FIRST
    assert updated["message_first"] == fallback_first_message(db.get_lead(lead["id"]))
    ok, reason = validate_first_message(updated["message_first"], updated)
    assert ok, reason
    events = db.list_events(lead_id=lead["id"])
    prepared = [e for e in events if e["type"] == "message_prepared"][0]
    assert prepared["data"]["source"] == "fallback"


def test_generate_first_message_falls_back_after_llm_errors_and_invalid_output(db, settings, niche):
    session = make_session(db, niche["id"])
    lead = lead_with_analysis(db, niche, session_id=session["id"])
    llm = FakeLLM([LLMError("timeout"), LLMError("timeout")])
    ctx = make_ctx(db, settings, session["id"], "outreach", llm)
    updated = MessageService(db, settings).generate_first_message(lead["id"], ctx)
    assert updated["status"] == "message_ready"
    ok, _ = validate_first_message(updated["message_first"], updated)
    assert ok
    assert any(e["type"] == "message_fallback" for e in db.list_events(lead_id=lead["id"]))

    # Both LLM answers are invalid (too long) -> deterministic fallback, still valid.
    lead2 = lead_with_analysis(db, niche, session_id=session["id"])
    llm2 = FakeLLM([json.dumps({"message": "а" * 1500}), json.dumps({"message": "коротко"})])
    ctx2 = make_ctx(db, settings, session["id"], "outreach", llm2)
    updated2 = MessageService(db, settings).generate_first_message(lead2["id"], ctx2)
    assert updated2["status"] == "message_ready"
    assert validate_first_message(updated2["message_first"], updated2)[0]
    assert len(llm2.calls) == 2


def test_generate_first_message_requires_analysis_and_handles_force(db, settings, niche):
    session = make_session(db, niche["id"])
    lead = make_lead(db, niche, session_id=session["id"], status="new")
    ctx = make_ctx(db, settings, session["id"], "outreach", FakeLLM([]))
    with pytest.raises(MessageGenerationError):
        MessageService(db, settings).generate_first_message(lead["id"], ctx)

    lead2 = lead_with_analysis(db, niche, session_id=session["id"], status="message_ready",
                               message_first=valid_first_message(), message_status="prepared")
    ctx2 = make_ctx(db, settings, session["id"], "outreach", FakeLLM([]))
    same = MessageService(db, settings).generate_first_message(lead2["id"], ctx2)
    assert same["message_first"] == valid_first_message()
    assert ctx2.history == []  # no LLM call when already prepared

    # force=True regenerates even if message exists
    db.add_message(lead2["id"], "out", "first", valid_first_message(), status="draft")
    llm = FakeLLM([json.dumps({"message": valid_first_message("Марк")})])
    ctx3 = make_ctx(db, settings, session["id"], "outreach", llm)
    MessageService(db, settings).generate_first_message(lead2["id"], ctx3, force=True)
    assert len(llm.calls) == 1
    # old drafts are superseded, a new draft row is created
    statuses = [m["status"] for m in db.list_messages(lead2["id"])]
    assert "superseded" in statuses and "draft" in statuses


def test_generate_followup_message(db, settings, niche):
    session = make_session(db, niche["id"])
    lead = lead_with_analysis(db, niche, session_id=session["id"], message_first=valid_first_message())
    llm = FakeLLM([json.dumps({"message": VALID_FOLLOWUP}, ensure_ascii=False)])
    ctx = make_ctx(db, settings, session["id"], "listener", llm)
    svc = MessageService(db, settings)
    text = svc.generate_followup_message(lead["id"], ctx)
    assert text == VALID_FOLLOWUP
    assert db.get_lead(lead["id"])["message_followup"] == VALID_FOLLOWUP
    assert "повторное сообщение" in llm.calls[0]["messages"][-1]["content"].lower()
    assert "повторное сообщение" in llm.calls[0]["messages"][0]["content"].lower()
    # Existing valid follow-up is reused without another LLM call.
    ctx2 = make_ctx(db, settings, session["id"], "listener", FakeLLM([]))
    assert svc.generate_followup_message(lead["id"], ctx2) == VALID_FOLLOWUP

    # Invalid follow-up -> retry -> fallback when still invalid.
    lead2 = lead_with_analysis(db, niche, session_id=session["id"], message_first=valid_first_message())
    llm_bad = FakeLLM([json.dumps({"message": "коротко"}), json.dumps({"message": "а" * 600})])
    ctx_bad = make_ctx(db, settings, session["id"], "listener", llm_bad)
    text_bad = svc.generate_followup_message(lead2["id"], ctx_bad)
    assert 180 <= len(text_bad) <= 500
    ok, reason = validate_followup_message(text_bad, db.get_lead(lead2["id"]))
    assert ok, reason
    assert len(llm_bad.calls) == 2


def test_fallback_keeps_cta_and_fits_limit_even_with_many_facts(db, niche):
    heavy = lead_with_analysis(db, niche)
    heavy["products"] = [
        {"name": "Очень длинное название продукта номер один с подробностями", "price": "20 900 ₽ в год"},
        {"name": "Очень длинное название продукта номер два с подробностями", "price": "150 000 ₽"},
        {"name": "Очень длинное название продукта номер три с подробностями", "price": "90 000 ₽"},
    ]
    heavy["analysis"] = {
        **ANALYSIS_JSON,
        "facts": [
            {"claim": "Очень длинный подтверждённый факт номер один про канал и аудиторию " * 2, "source": "t.me"},
            {"claim": "Очень длинный подтверждённый факт номер два про продукты и продажи " * 2, "source": "сайт"},
        ],
        "growth_points": ["Очень длинная гипотеза о точке роста, которую можно развивать и масштабировать " * 2],
    }
    msg = fallback_first_message(heavy)
    assert MIN_FIRST <= len(msg) <= MAX_FIRST, len(msg)
    assert msg.endswith("Скажите, можем обсудить это прямо здесь, в переписке?")
    assert msg.startswith("Марк, добрый день!")
    assert len([p for p in msg.split("\n\n") if p.strip()]) >= 4
    ok, reason = validate_first_message(msg, heavy)
    assert ok, reason
    # Organisation gets a neutral greeting.
    org = {**heavy, "name": "Институт психологии Life Practic"}
    org_msg = fallback_first_message(org)
    assert org_msg.startswith("Добрый день!")
    assert org_msg.endswith("Скажите, можем обсудить это прямо здесь, в переписке?")
    assert MIN_FIRST <= len(org_msg) <= MAX_FIRST


def test_greeting_first_name_handles_people_and_organisations():
    from app.messaging import greeting_first_name

    assert greeting_first_name({"name": "Психолог Марк Бартон"}) == "Марк"
    assert greeting_first_name({"name": "Оксана Королева"}) == "Оксана"
    assert greeting_first_name({"name": "Инна"}) == "Инна"
    assert greeting_first_name({"name": "Кирилл Стулов | Недвижимость"}) == "Кирилл"
    assert greeting_first_name({"name": "Nurul Armalyna"}) == "Nurul"
    assert greeting_first_name({"name": "arina insight"}) == "Arina"
    # Pseudonyms/nicknames are not real names -> neutral greeting.
    assert greeting_first_name({"name": "Цифровой Психолог Изида"}) == ""
    assert greeting_first_name({"name": "CIQ"}) == ""
    assert greeting_first_name({"name": "Старый"}) == ""
    assert greeting_first_name({"name": "Психология Pro"}) == ""
    assert greeting_first_name({"name": "Институт психологии Life Practic"}) == ""
    assert greeting_first_name({"name": "Smart | Медиа про психологию"}) == ""
    assert greeting_first_name({"name": "Клуб психологии, Оксаны Васильевой"}) == ""
    assert greeting_first_name({"name": "Психолог в законе"}) == ""
    assert greeting_first_name({"name": ""}) == ""


def test_style_examples_are_loaded_for_copywriter(settings, db, niche, tmp_path):
    import shutil

    from app.context import ContextManager
    from tests.conftest import ROOT

    prompts = tmp_path / "prompts_style"
    shutil.copytree(ROOT / "app" / "prompts", prompts)
    session = make_session(db, niche["id"])
    ctx = ContextManager(db, settings, session["id"], "outreach", FakeLLM([]), prompts_dir=prompts)
    instructions = ctx.load_instructions()
    assert "Примеры реальных первых сообщений владельца" in instructions
    assert "Скажите, можем обсудить это сейчас тут, в переписке?" in instructions
    assert "Имя, добрый день!" in instructions
    assert "НЕ копируй дословно" in instructions
    brief = json.loads(build_brief(lead_with_analysis(db, niche)))
    assert brief["greeting_name"] == "Марк"


def test_build_brief_separates_facts_and_hypotheses(db, niche):
    lead = lead_with_analysis(db, niche)
    brief = json.loads(build_brief(lead))
    assert brief["confirmed_facts"][0]["claim"].startswith("Ведёт Telegram-канал")
    assert brief["hypotheses"][0]["claim"] == "Можно запустить групповой формат"
    assert brief["products"][0]["name"] == "Клуб «Бартон»"
