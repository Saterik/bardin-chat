from __future__ import annotations

import random
from datetime import datetime, timezone

from app.db import from_iso, to_iso
from app.models import (
    STATUS_DEAD,
    STATUS_FIRST_TOUCH,
    STATUS_FOLLOW_UP,
    STATUS_MESSAGE_READY,
    STATUS_REJECTED,
    STATUS_REPLIED,
    STATUS_UNUSABLE,
)
from app.pipeline import OutreachService
from app.ratelimit import SendGate
from app.telegram_runtime import (
    TelegramAccountError,
    TelegramFloodWait,
    TelegramRecipientError,
)
from tests.conftest import (
    FakeLLM,
    FakeTelegramRuntime,
    make_ctx,
    make_lead,
    make_session,
    valid_first_message,
)

BASE = 1_800_000_000.0
VALID_FOLLOWUP = (
    "Добрый день, Марк! Писал вам пару дней назад по поводу вашего проекта. "
    "Возможно, не заметили сообщение или пропустили. Подскажите, актуален ли вам сейчас "
    "маркетинг и подготовка запуска? Буду признателен за короткий ответ."
)


def setup_env(db, settings, niche, connected=None, seed=1):
    db.ensure_account("main", warmed=True, daily_limit=100)
    clock = {"now": BASE}
    runtime = FakeTelegramRuntime(["main"] if connected is None else connected)
    gate = SendGate(db, settings, rng=random.Random(seed), clock=lambda: clock["now"])
    outreach = OutreachService(
        db, settings, runtime, gate, rng=random.Random(seed + 1), clock=lambda: clock["now"]
    )
    return outreach, runtime, gate, clock


def ready_lead(db, niche, **overrides):
    data = {
        "status": STATUS_MESSAGE_READY,
        "contact_type": "telegram",
        "contact_url": "https://t.me/markbarton_dm",
        "message_first": valid_first_message(),
        "message_status": "prepared",
    }
    data.update(overrides)
    lead = make_lead(db, niche, **data)
    db.add_message(lead["id"], "out", "first", lead["message_first"], status="draft")
    return lead


def test_send_first_touch_success(db, settings, niche):
    outreach, runtime, gate, clock = setup_env(db, settings, niche)
    lead = ready_lead(db, niche)
    res = outreach.send_first_touch(lead["id"])
    assert res == {"status": "sent", "account": "main"}
    assert len(runtime.sent) == 1
    assert runtime.sent[0]["username"] == "markbarton_dm"
    assert runtime.sent[0]["text"] == valid_first_message()

    updated = db.get_lead(lead["id"])
    assert updated["status"] == STATUS_FIRST_TOUCH
    assert updated["first_touch_at"] == to_iso(datetime.fromtimestamp(BASE, tz=timezone.utc))
    due = from_iso(updated["followup_due_at"]).timestamp()
    assert BASE + 24 * 3600 <= due <= BASE + 48 * 3600  # follow-up in 24–48h
    assert updated["tg_user_id"] is not None
    assert updated["message_status"] == "sent"
    msgs = db.list_messages(lead["id"])
    assert len(msgs) == 1 and msgs[0]["status"] == "sent" and msgs[0]["account"] == "main"
    assert msgs[0]["tg_message_id"] == runtime.sent[0]["id"]
    acc = db.get_account("main")
    delay = from_iso(acc["next_allowed_at"]).timestamp() - BASE
    assert 45 <= delay <= 120
    assert acc["sent_today"] == 1
    assert any(e["type"] == "first_touch_sent" and e["level"] == "success" for e in db.list_events(lead_id=lead["id"]))


def test_send_first_touch_requires_ready_status_and_telegram_contact(db, settings, niche):
    outreach, runtime, gate, clock = setup_env(db, settings, niche)
    lead = ready_lead(db, niche, contact_type="vk", contact_url="https://vk.com/barton")
    assert outreach.send_first_touch(lead["id"])["status"] == "skipped"
    lead2 = ready_lead(db, niche, status="analyzed")
    assert outreach.send_first_touch(lead2["id"])["status"] == "skipped"
    assert runtime.sent == []


def test_send_first_touch_without_connected_account_waits(db, settings, niche):
    outreach, runtime, gate, clock = setup_env(db, settings, niche, connected=[])
    lead = ready_lead(db, niche)
    res = outreach.send_first_touch(lead["id"])
    assert res["status"] == "wait" and "не подключён" in res["reason"]
    assert db.get_lead(lead["id"])["status"] == STATUS_MESSAGE_READY
    assert runtime.sent == []


def test_send_first_touch_respects_daily_limit(db, settings, niche):
    outreach, runtime, gate, clock = setup_env(db, settings, niche)
    today = datetime.fromtimestamp(BASE, tz=timezone.utc).date().isoformat()
    db.update_account("main", sent_today=100, sent_date=today, hour_window_start=None, next_allowed_at=None)
    lead = ready_lead(db, niche)
    res = outreach.send_first_touch(lead["id"])
    assert res["status"] == "wait" and "дневной лимит" in res["reason"]
    assert res["wait_seconds"] > 0
    assert runtime.sent == []
    clock["now"] = BASE + 86400
    res2 = outreach.send_first_touch(lead["id"])
    assert res2["status"] == "sent"


def test_floodwait_is_applied_and_lead_stays_ready(db, settings, niche):
    outreach, runtime, gate, clock = setup_env(db, settings, niche)
    lead = ready_lead(db, niche)
    runtime.next_error = TelegramFloodWait(100)
    res = outreach.send_first_touch(lead["id"])
    assert res["status"] == "floodwait"
    assert res["wait_seconds"] == 130.0 and res["action"] == "wait"
    assert db.get_lead(lead["id"])["status"] == STATUS_MESSAGE_READY
    acc = db.get_account("main")
    assert acc["status"] == "cooldown" and acc["flood_count_today"] == 1
    events = [e for e in db.list_events(lead_id=lead["id"]) if e["type"] == "floodwait"]
    assert events and events[0]["level"] == "warn" and "130" in events[0]["message"]
    # Before cooldown expires, sending waits; after it expires, the same lead is sent.
    clock["now"] = BASE + 100
    assert outreach.send_first_touch(lead["id"])["status"] == "wait"
    clock["now"] = BASE + 131
    assert outreach.send_first_touch(lead["id"])["status"] == "sent"
    assert db.get_lead(lead["id"])["status"] == STATUS_FIRST_TOUCH


def test_account_error_stops_account_and_blocks_further_sends(db, settings, niche):
    outreach, runtime, gate, clock = setup_env(db, settings, niche)
    lead = ready_lead(db, niche)
    runtime.next_error = TelegramAccountError("PeerFloodError: account limited")
    res = outreach.send_first_touch(lead["id"])
    assert res["status"] == "account_error"
    acc = db.get_account("main")
    assert acc["status"] == "stopped" and "PeerFloodError" in acc["last_error"]
    assert any(e["type"] == "account_stopped" and e["level"] == "error" for e in db.list_events(lead_id=lead["id"]))
    assert db.get_lead(lead["id"])["status"] == STATUS_MESSAGE_READY
    res2 = outreach.send_first_touch(lead["id"])
    assert res2["status"] == "wait" and "остановлен" in res2["reason"]
    assert runtime.sent == []


def test_recipient_error_marks_lead_unusable(db, settings, niche):
    outreach, runtime, gate, clock = setup_env(db, settings, niche)
    lead = ready_lead(db, niche)
    runtime.next_error = TelegramRecipientError("Получатель не найден")
    res = outreach.send_first_touch(lead["id"])
    assert res["status"] == "recipient_error"
    updated = db.get_lead(lead["id"])
    assert updated["status"] == STATUS_UNUSABLE and "не найден" in updated["last_error"]
    assert any(e["type"] == "recipient_error" for e in db.list_events(lead_id=lead["id"]))


def test_choose_account_prefers_least_loaded(db, settings, niche):
    db.ensure_account("main", warmed=True, daily_limit=100)
    db.ensure_account("second", warmed=True, daily_limit=100)
    db.update_account("main", sent_today=5, sent_date=datetime.fromtimestamp(BASE, tz=timezone.utc).date().isoformat())
    db.update_account("second", sent_today=1, sent_date=datetime.fromtimestamp(BASE, tz=timezone.utc).date().isoformat())
    clock = {"now": BASE}
    runtime = FakeTelegramRuntime(["main", "second"])
    gate = SendGate(db, settings, rng=random.Random(1), clock=lambda: clock["now"])
    outreach = OutreachService(db, settings, runtime, gate, rng=random.Random(2), clock=lambda: clock["now"])
    account, wait, reason = outreach.choose_account("cold")
    assert account["name"] == "second" and wait == 0 and reason == "ok"
    lead = ready_lead(db, niche)
    assert outreach.send_first_touch(lead["id"])["account"] == "second"


# ---------------------------------------------------------------------- replies
def touch_lead(db, niche, **overrides):
    data = {
        "status": STATUS_FIRST_TOUCH,
        "contact_type": "telegram",
        "contact_url": "https://t.me/markbarton_dm",
        "message_first": valid_first_message(),
        "message_status": "sent",
        "first_touch_at": to_iso(datetime.fromtimestamp(BASE, tz=timezone.utc)),
        "followup_due_at": to_iso(datetime.fromtimestamp(BASE + 36 * 3600, tz=timezone.utc)),
    }
    data.update(overrides)
    lead = make_lead(db, niche, **data)
    db.add_lead_keys(lead["id"], ["tg:markbarton_dm"])
    return lead


def test_incoming_reply_marks_replied_and_cancels_followup(db, settings, niche):
    outreach, runtime, gate, clock = setup_env(db, settings, niche)
    lead = touch_lead(db, niche)
    result = outreach.process_incoming("main", "markbarton_dm", 777001, "Здравствуйте! Да, актуально, давайте обсудим", 55)
    assert result["id"] == lead["id"]
    updated = db.get_lead(lead["id"])
    assert updated["status"] == STATUS_REPLIED
    assert updated["followup_due_at"] is None
    assert updated["replied_at"] is not None
    assert updated["tg_user_id"] == 777001
    msgs = db.list_messages(lead["id"])
    assert msgs[-1]["direction"] == "in" and msgs[-1]["kind"] == "reply" and msgs[-1]["status"] == "received"
    assert any(e["type"] == "reply_received" and e["level"] == "success" for e in db.list_events(lead_id=lead["id"]))
    assert db.global_counters()["replies"] == 1
    # Follow-up is not sent even after the due time passes.
    clock["now"] = BASE + 40 * 3600
    res = outreach.process_due_followups(now=clock["now"])
    assert res["followups_sent"] == 0
    assert runtime.sent == []
    # A second incoming message keeps the status and is logged.
    again = outreach.process_incoming("main", None, 777001, "Когда удобно созвониться?", 56)
    assert again["status"] == STATUS_REPLIED
    assert len(db.list_messages(lead["id"])) == 2


def test_incoming_refusal_marks_rejected(db, settings, niche):
    outreach, runtime, gate, clock = setup_env(db, settings, niche)
    lead = touch_lead(db, niche)
    result = outreach.process_incoming("main", "markbarton_dm", 777001, "Спасибо, не интересно. Больше не пишите.", 56)
    assert result["status"] == STATUS_REJECTED
    assert db.get_lead(lead["id"])["followup_due_at"] is None
    assert any(e["type"] == "reply_refusal" and e["level"] == "warn" for e in db.list_events(lead_id=lead["id"]))
    clock["now"] = BASE + 40 * 3600
    assert outreach.process_due_followups(now=clock["now"])["followups_sent"] == 0


def test_incoming_from_unknown_contact_is_logged(db, settings, niche):
    outreach, runtime, gate, clock = setup_env(db, settings, niche)
    assert outreach.process_incoming("main", "stranger", 123, "Привет") is None
    assert any(e["type"] == "incoming_unknown" for e in db.list_events())


def test_incoming_matches_by_contact_username_key(db, settings, niche):
    outreach, runtime, gate, clock = setup_env(db, settings, niche)
    lead = touch_lead(db, niche, contact_url="https://t.me/markbarton_dm", tg_username="markbarton_mb")
    # Incoming username is the direct-contact user, not the channel username.
    res = outreach.process_incoming("main", "MarkBarton_DM", None, "Да, интересно")
    assert res and res["id"] == lead["id"] and res["status"] == STATUS_REPLIED


# ---------------------------------------------------------------------- follow-ups
def test_followup_not_sent_before_due_and_sent_after(db, settings, niche):
    outreach, runtime, gate, clock = setup_env(db, settings, niche)
    due = BASE + 30 * 3600
    lead = touch_lead(db, niche, followup_due_at=to_iso(datetime.fromtimestamp(due, tz=timezone.utc)),
                      message_followup=VALID_FOLLOWUP)
    clock["now"] = due - 60
    res = outreach.process_due_followups(now=clock["now"])
    assert res["followups_sent"] == 0 and runtime.sent == []
    clock["now"] = due
    res = outreach.process_due_followups(now=clock["now"])
    assert res["followups_sent"] == 1
    assert runtime.sent[0]["text"] == VALID_FOLLOWUP and runtime.sent[0]["username"] == "markbarton_dm"
    updated = db.get_lead(lead["id"])
    assert updated["status"] == STATUS_FOLLOW_UP
    assert updated["followup_sent_at"] == to_iso(datetime.fromtimestamp(due, tz=timezone.utc))
    dead = from_iso(updated["dead_after"]).timestamp()
    assert dead == due + settings.dead_after_days * 86400
    assert db.list_messages(lead["id"])[-1]["kind"] == "follow_up"
    assert any(e["type"] == "followup_sent" and e["level"] == "success" for e in db.list_events(lead_id=lead["id"]))
    # The warm delay is 2–4 minutes (15–30/hour) rather than the 45–120s cold delay.
    acc = db.get_account("main")
    warm_delay = from_iso(acc["next_allowed_at"]).timestamp() - due
    assert 120 <= warm_delay <= 240
    assert acc["sent_hour"] == 1


def test_due_followups_are_ordered_oldest_first(db, settings, niche):
    outreach, runtime, gate, clock = setup_env(db, settings, niche)
    due_old = BASE + 24 * 3600
    due_new = BASE + 40 * 3600
    first = touch_lead(
        db, niche, contact_url="https://t.me/old_lead",
        followup_due_at=to_iso(datetime.fromtimestamp(due_new, tz=timezone.utc)),
        message_followup=VALID_FOLLOWUP,
    )
    second = touch_lead(
        db, niche, contact_url="https://t.me/older_lead",
        followup_due_at=to_iso(datetime.fromtimestamp(due_old, tz=timezone.utc)),
        message_followup=VALID_FOLLOWUP,
    )
    clock["now"] = due_new
    due = db.leads_due_followup(datetime.fromtimestamp(due_new, tz=timezone.utc), limit=10)
    assert [lead["id"] for lead in due][:2] == [second["id"], first["id"]]
    # Only the first (oldest) due lead is sent when limit=1.
    res = outreach.process_due_followups(now=clock["now"], limit=1)
    assert res["followups_sent"] == 1
    assert runtime.sent[0]["username"] == "older_lead"
    assert db.get_lead(second["id"])["status"] == STATUS_FOLLOW_UP
    assert db.get_lead(first["id"])["status"] == STATUS_FIRST_TOUCH


def test_followup_uses_fallback_text_and_generates_via_llm(db, settings, niche):
    from app.messaging import MessageService

    outreach, runtime, gate, clock = setup_env(db, settings, niche)
    due = BASE + 30 * 3600
    lead = touch_lead(db, niche, followup_due_at=to_iso(datetime.fromtimestamp(due, tz=timezone.utc)))
    clock["now"] = due
    # Without message service: deterministic fallback is generated, saved and sent.
    res = outreach.process_due_followups(now=clock["now"])
    assert res["followups_sent"] == 1
    sent_text = db.get_lead(lead["id"])["message_followup"]
    assert 180 <= len(sent_text) <= 500
    assert runtime.sent[-1]["text"] == sent_text

    # With an LLM context the follow-up text comes from the model.
    session = make_session(db, niche["id"])
    lead2 = touch_lead(db, niche, session_id=session["id"],
                       followup_due_at=to_iso(datetime.fromtimestamp(due, tz=timezone.utc)))
    llm = FakeLLM(['{"message": "' + VALID_FOLLOWUP + '"}'])
    ctx = make_ctx(db, settings, session["id"], "listener", llm)
    clock["now"] = due + 300  # respect the warm inter-message pause after the first follow-up
    res2 = outreach.process_due_followups(MessageService(db, settings), ctx=ctx, now=clock["now"])
    assert res2["followups_sent"] == 1
    assert db.get_lead(lead2["id"])["message_followup"] == VALID_FOLLOWUP
    assert len(llm.calls) == 1


def test_dead_marked_after_silence_window(db, settings, niche):
    outreach, runtime, gate, clock = setup_env(db, settings, niche)
    lead = touch_lead(db, niche, status=STATUS_FOLLOW_UP,
                      followup_sent_at=to_iso(datetime.fromtimestamp(BASE, tz=timezone.utc)),
                      dead_after=to_iso(datetime.fromtimestamp(BASE + 5 * 86400, tz=timezone.utc)),
                      message_followup=VALID_FOLLOWUP)
    clock["now"] = BASE + 5 * 86400 - 1
    assert outreach.process_due_followups(now=clock["now"])["dead_marked"] == 0
    clock["now"] = BASE + 5 * 86400
    res = outreach.process_due_followups(now=clock["now"])
    assert res["dead_marked"] == 1
    assert db.get_lead(lead["id"])["status"] == STATUS_DEAD
    assert any(e["type"] == "lead_dead" and e["level"] == "warn" for e in db.list_events(lead_id=lead["id"]))


def test_warm_hourly_limit_blocks_followups(db, settings, niche):
    outreach, runtime, gate, clock = setup_env(db, settings, niche)
    due = BASE + 30 * 3600
    hour_start = due - (due % 3600)
    db.update_account("main", hour_window_start=datetime.fromtimestamp(hour_start, tz=timezone.utc).isoformat(),
                      sent_hour=15, hour_limit=15)
    lead = touch_lead(db, niche, followup_due_at=to_iso(datetime.fromtimestamp(due, tz=timezone.utc)),
                      message_followup=VALID_FOLLOWUP)
    clock["now"] = due
    res = outreach.process_due_followups(now=clock["now"])
    assert res["followups_sent"] == 0 and res["wait_seconds"] > 0
    assert db.get_lead(lead["id"])["status"] == STATUS_FIRST_TOUCH
    assert runtime.sent == []
    # Next hour window resets the counter -> follow-up is sent.
    clock["now"] = hour_start + 3600 + 1
    res2 = outreach.process_due_followups(now=clock["now"])
    assert res2["followups_sent"] == 1
    assert db.get_lead(lead["id"])["status"] == STATUS_FOLLOW_UP


def test_followup_recipient_error_marks_dead(db, settings, niche):
    outreach, runtime, gate, clock = setup_env(db, settings, niche)
    due = BASE + 30 * 3600
    lead = touch_lead(db, niche, followup_due_at=to_iso(datetime.fromtimestamp(due, tz=timezone.utc)),
                      message_followup=VALID_FOLLOWUP)
    runtime.next_error = TelegramRecipientError("пользователь заблокировал")
    clock["now"] = due
    res = outreach.process_due_followups(now=clock["now"])
    assert res["followups_sent"] == 0
    assert db.get_lead(lead["id"])["status"] == STATUS_DEAD
