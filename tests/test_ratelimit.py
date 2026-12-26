from __future__ import annotations

import random
from datetime import datetime, timezone

import pytest

from app.db import from_iso
from app.ratelimit import SendGate

BASE = 1_800_000_000.0  # fixed UTC timestamp
HOUR_START = BASE - (BASE % 3600)


def make_gate(db, settings, seed=7):
    return SendGate(db, settings, rng=random.Random(seed), clock=lambda: BASE)


def test_delays_are_random_and_within_spec_ranges(db, settings):
    db.ensure_account("main", daily_limit=40)
    gate = make_gate(db, settings)
    cold = [gate.delay_for("cold") for _ in range(30)]
    warm = [gate.delay_for("warm") for _ in range(30)]
    assert all(45 <= d <= 120 for d in cold), cold
    assert all(120 <= d <= 240 for d in warm), warm
    assert len(set(round(d, 4) for d in cold)) > 20  # random, not fixed
    assert len(set(round(d, 4) for d in warm)) > 20
    assert gate.settings.cold_delay_min == 45 and gate.settings.cold_delay_max == 120
    assert gate.settings.batch_pause_min == 120 and gate.settings.batch_pause_max == 300


def test_new_account_daily_limit_40(db, settings):
    db.ensure_account("main", warmed=False, daily_limit=settings.new_account_daily_limit)
    gate = make_gate(db, settings)
    now = BASE
    for i in range(40):
        decision = gate.evaluate("main", "cold", now)
        assert decision.allowed, (i, decision)
        gate.on_sent("main", "cold", now)
        now += 400  # beyond any inter-message/batch pause, still same day
    denied = gate.evaluate("main", "cold", now)
    assert not denied.allowed and "дневной лимит 40" in denied.reason
    assert denied.wait_seconds > 0
    # Next day the counter resets.
    tomorrow = now + 86400
    assert gate.evaluate("main", "cold", tomorrow).allowed


def test_warmed_account_daily_limit_100(db, settings):
    db.ensure_account("warm", warmed=True, daily_limit=settings.warmed_account_daily_limit)
    assert db.get_account("warm")["daily_limit"] == 100
    gate = make_gate(db, settings)
    now = BASE
    for _ in range(100):
        assert gate.evaluate("warm", "cold", now).allowed
        gate.on_sent("warm", "cold", now)
        now += 400  # beyond any batch pause (max 300s)
    denied = gate.evaluate("warm", "cold", now)
    assert not denied.allowed and "дневной лимит 100" in denied.reason


def test_custom_warmed_limit_in_80_150_range(db, settings):
    db.ensure_account("warm", warmed=True, daily_limit=130)
    gate = make_gate(db, settings)
    now = BASE
    for _ in range(130):
        assert gate.evaluate("warm", "cold", now).allowed
        gate.on_sent("warm", "cold", now)
        now += 400
    assert not gate.evaluate("warm", "cold", now).allowed


def test_inter_message_delay_and_batch_pause(db, settings):
    db.ensure_account("main", daily_limit=100)
    gate = make_gate(db, settings)
    now = BASE
    for i in range(1, 10):
        gate.on_sent("main", "cold", now)
        acc = db.get_account("main")
        delay = from_iso(acc["next_allowed_at"]).timestamp() - now
        assert 45 <= delay <= 120, (i, delay)
        assert acc["batch_count"] == i
        assert not gate.evaluate("main", "cold", now + 1).allowed  # pause respected
        now += delay + 1
    # 10th cold message triggers a 2–5 minute batch pause instead of the normal delay.
    gate.on_sent("main", "cold", now)
    acc = db.get_account("main")
    pause = from_iso(acc["next_allowed_at"]).timestamp() - now
    assert 120 <= pause <= 300, pause
    assert acc["batch_count"] == 0
    denied = gate.evaluate("main", "cold", now + 10)
    assert not denied.allowed and denied.reason == "пауза между сообщениями"
    assert gate.evaluate("main", "cold", now + pause + 1).allowed


def test_warm_hourly_limit_15_to_30_and_no_daily_limit(db, settings):
    db.ensure_account("warm", warmed=True, daily_limit=40)
    gate = make_gate(db, settings)
    acc = db.get_account("warm")
    # 999 messages "today" must not block warm DMs; only the hourly window matters.
    db.update_account("warm", sent_today=999, sent_date=datetime.fromtimestamp(HOUR_START, tz=timezone.utc).date().isoformat())
    assert gate.evaluate("warm", "warm", HOUR_START + 5).allowed
    acc = db.get_account("warm")
    assert 15 <= acc["hour_limit"] <= 30, acc["hour_limit"]
    db.update_account("warm", sent_hour=acc["hour_limit"])
    denied = gate.evaluate("warm", "warm", HOUR_START + 60)
    assert not denied.allowed and "часовой лимит" in denied.reason
    assert 1 <= denied.wait_seconds <= 3600
    # New hour window resets the counter and picks a new random 15–30 limit.
    assert gate.evaluate("warm", "warm", HOUR_START + 3601).allowed
    assert 15 <= db.get_account("warm")["hour_limit"] <= 30


def test_floodwait_sequence_wait_slowdown_pause_24h(db, settings):
    db.ensure_account("main", daily_limit=40)
    gate = make_gate(db, settings)
    now = BASE

    r1 = gate.on_floodwait("main", 100, now)
    assert r1["count"] == 1 and r1["action"] == "wait"
    assert r1["wait_seconds"] == pytest.approx(130.0)  # +30% buffer
    acc = db.get_account("main")
    assert acc["status"] == "cooldown"
    assert from_iso(acc["cooldown_until"]).timestamp() == pytest.approx(now + 130)
    d = gate.evaluate("main", "cold", now + 10)
    assert not d.allowed and d.wait_seconds == pytest.approx(120)

    # cooldown expires automatically
    now = now + 131
    assert gate.evaluate("main", "cold", now).allowed

    r2 = gate.on_floodwait("main", 200, now)
    assert r2["count"] == 2 and r2["action"] == "slow_down"
    assert r2["wait_seconds"] == pytest.approx(260.0)
    acc = db.get_account("main")
    assert acc["pace_multiplier"] == pytest.approx(0.8)
    # pace reduced by 20% → delays are 25% longer, effective daily limit is 32
    for _ in range(100):
        d = gate.delay_for("cold", acc["pace_multiplier"])
        assert 45 / 0.8 - 0.01 <= d <= 120 / 0.8 + 0.01

    now = now + 261
    r3 = gate.on_floodwait("main", 30, now)
    assert r3["count"] == 3 and r3["action"] == "pause_24h"
    assert r3["wait_seconds"] == 86400
    acc = db.get_account("main")
    assert acc["status"] == "paused_24h"
    assert from_iso(acc["cooldown_until"]).timestamp() == pytest.approx(now + 86400)
    d = gate.evaluate("main", "cold", now + 3600)
    assert not d.allowed and "24" in d.reason
    # Still paused 23h later; active again after 24h.
    assert not gate.evaluate("main", "cold", now + 86399).allowed
    assert gate.evaluate("main", "cold", now + 86401).allowed


def test_floodwait_counter_resets_next_day(db, settings):
    db.ensure_account("main", daily_limit=40)
    gate = make_gate(db, settings)
    r1 = gate.on_floodwait("main", 60, BASE)
    assert r1["count"] == 1
    # Skip to next day: the counter resets, so this is "first" again, not "second".
    r2 = gate.on_floodwait("main", 60, BASE + 86400 + 3600)
    assert r2["count"] == 1 and r2["action"] == "wait"
    assert db.get_account("main")["pace_multiplier"] == pytest.approx(1.0)


def test_account_error_stops_until_manual_resume(db, settings):
    db.ensure_account("main", daily_limit=40)
    gate = make_gate(db, settings)
    gate.on_account_error("main", "PeerFloodError: слишком много запросов")
    acc = db.get_account("main")
    assert acc["status"] == "stopped" and "PeerFloodError" in acc["last_error"]
    d = gate.evaluate("main", "cold", BASE + 100000)
    assert not d.allowed and "остановлен" in d.reason
    resumed = gate.resume("main")
    assert resumed["status"] == "active" and resumed["last_error"] is None
    assert gate.evaluate("main", "cold", BASE + 100000).allowed


def test_batch_size_and_spec_defaults(settings):
    assert settings.batch_size == 10
    assert settings.new_account_daily_limit == 40
    assert 80 <= settings.warmed_account_daily_limit <= 150
    assert settings.warm_hourly_min == 15 and settings.warm_hourly_max == 30
    assert settings.floodwait_buffer == 1.3
    assert settings.followup_min_hours == 24 and settings.followup_max_hours == 48
