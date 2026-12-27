from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.config import AccountConfig
from app.models import STATUS_ANALYZED, STATUS_FIRST_TOUCH, STATUS_MESSAGE_READY, STATUS_REPLIED
from app.runtime import AppRuntime
from app.workers import SessionConflictError
from tests.conftest import (
    ANALYSIS_JSON,
    FakeLLM,
    FakeTelegramRuntime,
    make_lead,
    make_session,
    valid_first_message,
    wait_until,
)

VALID_FOLLOWUP = (
    "Добрый день, Марк! Писал вам пару дней назад по поводу вашего проекта. "
    "Возможно, не заметили сообщение или пропустили. Подскажите, актуален ли вам сейчас "
    "маркетинг и подготовка запуска? Буду признателен за короткий ответ."
)


def build_runtime(settings, connected=None, llm=None):
    rt = AppRuntime(settings)
    fake = FakeTelegramRuntime(connected if connected is not None else [])
    rt.runtime = fake
    rt.outreach.runtime = fake
    rt.workers.runtime = fake
    if llm is not None:
        rt.llm = llm
    return rt, fake


def test_start_session_spawns_three_workers_and_completes(settings, db, niche):
    rt, fake = build_runtime(settings)
    rt.search_service.discover_batch = lambda **kwargs: ([], True)
    rt.workers.start()
    try:
        session = rt.workers.start_session(niche["id"], mode="full")
        assert session["status"] == "running"
        roles = sorted(w["role"] for w in session["workers"])
        assert roles == ["listener", "outreach", "searcher"]
        assert wait_until(lambda: rt.db.get_session(session["id"])["status"] == "completed", timeout=8)
        workers = rt.db.list_workers(session["id"])
        assert all(w["status"] == "stopped" for w in workers)
        assert all(w["heartbeat_at"] for w in workers)
        events = rt.db.list_events(session_id=session["id"])
        types = [e["type"] for e in events]
        for expected in ("session_started", "worker_started", "searcher_done", "outreach_done", "listener_done", "session_finished"):
            assert expected in types, types
    finally:
        rt.shutdown()


def test_search_only_mode_spawns_one_worker(settings, db, niche):
    rt, fake = build_runtime(settings)
    rt.search_service.discover_batch = lambda **kwargs: ([], True)
    rt.workers.start()
    try:
        session = rt.workers.start_session(niche["id"], mode="search")
        assert [w["role"] for w in session["workers"]] == ["searcher"]
        assert wait_until(lambda: rt.db.get_session(session["id"])["status"] == "completed", timeout=8)
    finally:
        rt.shutdown()


def test_multiple_sessions_concurrently_and_limits(settings, db):
    import threading

    settings.max_concurrent_sessions = 3
    rt, fake = build_runtime(settings)
    gate = threading.Event()

    def slow_discover(**kwargs):
        gate.wait(timeout=5)
        return [], True

    rt.search_service.discover_batch = slow_discover
    rt.workers.start()
    try:
        niches = [n for n in rt.db.list_niches() if n["kind"] == "soft"][:4]
        s1 = rt.workers.start_session(niches[0]["id"], mode="search")
        s2 = rt.workers.start_session(niches[1]["id"], mode="search")
        s3 = rt.workers.start_session(niches[2]["id"], mode="search")
        assert len({s1["id"], s2["id"], s3["id"]}) == 3
        with pytest.raises(SessionConflictError) as exc:
            rt.workers.start_session(niches[0]["id"], mode="search")
        assert "уже работает" in str(exc.value)
        with pytest.raises(SessionConflictError) as exc:
            rt.workers.start_session(niches[3]["id"], mode="search")
        assert "лимит" in str(exc.value).lower()
        gate.set()
        assert wait_until(
            lambda: all(rt.db.get_session(s["id"])["status"] == "completed" for s in (s1, s2, s3)), timeout=10
        )
        # After completion a new session in the same niche can start.
        rt.db.update_niche(niches[3]["id"], {"enabled": False})
        with pytest.raises(SessionConflictError) as exc:
            rt.workers.start_session(niches[3]["id"], mode="search")
        assert "отключена" in str(exc.value)
        s4 = rt.workers.start_session(niches[0]["id"], mode="search")
        assert s4["id"] != s1["id"]
        assert wait_until(lambda: rt.db.get_session(s4["id"])["status"] == "completed", timeout=8)
    finally:
        gate.set()
        rt.shutdown()


def test_stop_session_marks_stopped(settings, db, niche):
    rt, fake = build_runtime(settings)
    gate = {"go": False}

    def blocking_discover(**kwargs):
        stop_event = kwargs.get("stop_event")
        while not gate["go"] and stop_event is not None and not stop_event.is_set():
            time.sleep(0.05)
        return [], True

    rt.search_service.discover_batch = blocking_discover
    rt.workers.start()
    try:
        session = rt.workers.start_session(niche["id"], mode="search")
        assert rt.db.get_session(session["id"])["status"] == "running"
        rt.workers.stop_session(session["id"])
        assert wait_until(lambda: rt.db.get_session(session["id"])["status"] == "stopped", timeout=8)
        events = [e["type"] for e in rt.db.list_events(session_id=session["id"])]
        assert "session_stopping" in events and "session_finished" in events
    finally:
        gate["go"] = True
        rt.shutdown()


def test_live_session_stays_visible_and_stoppable_if_db_marked_stopped(settings, db, niche):
    rt, fake = build_runtime(settings)
    gate = {"go": False}

    def blocking_discover(**kwargs):
        stop_event = kwargs.get("stop_event")
        while not gate["go"] and stop_event is not None and not stop_event.is_set():
            time.sleep(0.05)
        return [], True

    rt.search_service.discover_batch = blocking_discover
    rt.workers.start()
    try:
        session = rt.workers.start_session(niche["id"], mode="search")
        sid = session["id"]
        assert wait_until(lambda: rt.db.list_workers(sid)[0]["status"] == "running", timeout=5)
        # Simulate an external instance wrongly marking the session as stopped.
        rt.db.update_session(sid, status="stopped", ended_at="2026-01-01T00:00:00+00:00", error="Прервано перезапуском приложения")
        active = rt.workers.active_sessions()
        assert any(s["id"] == sid for s in active), active
        shown = next(s for s in active if s["id"] == sid)
        assert shown["status"] == "running" and shown["workers"][0]["role"] == "searcher"
        # The DB row is restored, so the UI shows the running agent and a stop button.
        assert rt.db.get_session(sid)["status"] == "running"
        # Stopping through the worker manager must stop the live thread.
        rt.workers.stop_session(sid)
        assert rt.db.get_session(sid)["status"] == "stopping"
        assert wait_until(lambda: rt.db.get_session(sid)["status"] == "stopped", timeout=8)
        assert rt.workers.active_sessions() == []
        assert rt.db.list_workers(sid)[0]["status"] == "stopped"
    finally:
        gate["go"] = True
        rt.shutdown()


def test_recover_stale_only_touches_sessions_with_stale_heartbeat(settings, db, niche):
    from datetime import timedelta

    from app.db import now_iso, to_iso, utcnow

    rt, fake = build_runtime(settings)
    niches = rt.db.list_niches()
    fresh = rt.db.create_session(niches[0]["id"], mode="search")
    w_fresh = rt.db.create_worker(fresh["id"], "searcher")
    rt.db.update_worker(w_fresh["id"], status="running", heartbeat_at=now_iso())
    stale = rt.db.create_session(niches[1]["id"], mode="search")
    w_stale = rt.db.create_worker(stale["id"], "searcher")
    rt.db.update_worker(
        w_stale["id"], status="running",
        heartbeat_at=to_iso(utcnow() - timedelta(seconds=120)),
    )
    rt.workers.recover_stale()
    # Fresh session (possibly another live app instance) is untouched.
    assert rt.db.get_session(fresh["id"])["status"] == "running"
    assert rt.db.get_worker(w_fresh["id"])["status"] == "running"
    # Stale session is marked interrupted.
    s_stale = rt.db.get_session(stale["id"])
    assert s_stale["status"] == "stopped" and "Прервано" in s_stale["error"]
    assert rt.db.get_worker(w_stale["id"])["status"] == "error"
    # A DB-only running session can be stopped manually.
    rt.workers.stop_session(fresh["id"])
    assert rt.db.get_session(fresh["id"])["status"] == "stopped"
    assert rt.db.get_worker(w_fresh["id"])["status"] == "stopped"


def test_manual_reset_without_active_sessions_logs_skipped(settings, db, niche):
    rt, fake = build_runtime(settings)
    res = rt.workers.reset_context()
    assert res["reset"] == 0
    assert any(e["type"] == "context_reset_skipped" for e in rt.db.list_events())


def test_manual_reset_during_active_session(settings, db, niche):
    rt, fake = build_runtime(settings)
    gate = {"go": False}

    def blocking_discover(**kwargs):
        stop_event = kwargs.get("stop_event")
        while not gate["go"] and stop_event is not None and not stop_event.is_set():
            time.sleep(0.05)
        return [], True

    rt.search_service.discover_batch = blocking_discover
    rt.workers.start()
    try:
        session = rt.workers.start_session(niche["id"], mode="search")
        assert wait_until(lambda: rt.db.get_worker(rt.db.list_workers(session["id"])[0]["id"])["status"] == "running", timeout=5)
        res = rt.workers.reset_context(session_id=session["id"])
        assert res["reset"] == 1 and res["targets"][0]["role"] == "searcher"
        checkpoints = rt.db.list_context_checkpoints(session["id"])
        assert checkpoints and checkpoints[0]["reason"] == "manual"
        events = rt.db.list_events(session_id=session["id"])
        assert any(e["type"] == "context_reset" for e in events)
        gate["go"] = True
        assert wait_until(lambda: rt.db.get_session(session["id"])["status"] == "completed", timeout=8)
    finally:
        gate["go"] = True
        rt.shutdown()


def test_full_worker_pipeline_integration(settings, db, niche):
    def fake_llm(messages, json_mode=False):
        content = messages[-1]["content"]
        if "Проанализируй бизнес эксперта" in content:
            return json.dumps(ANALYSIS_JSON, ensure_ascii=False)
        if "первое персонализированное сообщение" in content:
            return json.dumps({"message": valid_first_message()}, ensure_ascii=False)
        if "повторное сообщение" in content:
            return json.dumps({"message": VALID_FOLLOWUP}, ensure_ascii=False)
        raise AssertionError(f"unexpected prompt: {content[:120]}")

    rt, fake = build_runtime(settings, connected=["main"], llm=FakeLLM(fake_llm))
    rt.db.ensure_account("main", warmed=True, daily_limit=100)
    state = {"calls": 0}

    def discover_batch(**kwargs):
        state["calls"] += 1
        if state["calls"] == 1:
            candidate = {
                "source": "tgden", "source_id": "cand-1", "name": "Психолог Марк Бартон",
                "description": "Канал психолога", "tg_username": "markbarton_mb", "subscribers": 86000,
                "url": "https://t.me/markbarton_mb",
            }
            lead_id, created = rt.db.upsert_candidate(candidate, kwargs["niche_id"], kwargs["session_id"])
            assert created
            rt.db.log(kwargs["session_id"], lead_id, "lead_found", "Найден кандидат: Психолог Марк Бартон (тест)")
            return [lead_id], False
        return [], True

    def fake_enrich(lead_id):
        lead = rt.db.get_lead(lead_id)
        rt.db.add_lead_keys(lead_id, ["tg:markbarton_dm"])
        return rt.db.update_lead(
            lead_id, contact_type="telegram", contact_url="https://t.me/markbarton_dm",
            name="Психолог Марк Бартон", activity="Психолог, автор канала о психологии",
            subscribers=86000, status="new",
            raw={**(lead.get("raw") or {}), "evidence": {"search_results": [], "tme": None, "website": None}},
        )

    rt.search_service.discover_batch = discover_batch
    rt.enricher.enrich = fake_enrich
    rt.workers.start()
    try:
        session = rt.workers.start_session(niche["id"], mode="full", target_leads=1)
        assert wait_until(lambda: rt.db.get_session(session["id"])["status"] == "completed", timeout=15)
        leads, total = rt.db.list_leads(niche_id=niche["id"])
        assert total == 1
        lead = leads[0]
        assert lead["status"] == STATUS_FIRST_TOUCH, (lead["status"], lead["last_error"], rt.db.list_events(limit=20))
        assert lead["analysis"]["facts"]
        assert lead["message_first"] == valid_first_message()
        assert lead["followup_due_at"] is not None
        assert len(fake.sent) == 1 and fake.sent[0]["username"] == "markbarton_dm"
        assert len(fake.sent[0]["text"]) >= 600
        msgs = rt.db.list_messages(lead["id"])
        assert msgs[-1]["kind"] == "first" and msgs[-1]["status"] == "sent"
        assert rt.db.get_session(session["id"])["resets_count"] >= 1
        events = rt.db.list_events(session_id=session["id"])
        types = [e["type"] for e in events]
        for expected in ("lead_found", "analysis_done", "message_prepared", "first_touch_sent", "context_reset"):
            assert expected in types, types

        # Incoming reply updates status and cancels the follow-up.
        replied = rt.outreach.process_incoming("main", "markbarton_dm", 900001, "Здравствуйте! Да, актуально", 1)
        assert replied["status"] == STATUS_REPLIED and replied["followup_due_at"] is None
    finally:
        rt.shutdown()


# ---------------------------------------------------------------------- API tests
@pytest.fixture
def api_env(tmp_path):
    from pathlib import Path

    from tests.conftest import ROOT

    s = settings = __import__("app.config", fromlist=["Settings"]).Settings(
        data_dir=tmp_path / "api_data",
        prompts_dir=ROOT / "app" / "prompts",
        web_dir=ROOT / "web",
        nvidia_api_key="nvapi-super-secret-key-123",
        nvidia_model="test/model",
        scheduler_interval=3600,
        accounts=[AccountConfig(name="main", api_id=111, api_hash="tg-secret-hash-999", phone="+79991234567", warmed=False)],
    )
    s.ensure_dirs()
    rt = AppRuntime(s)
    app = create_app(settings=s, runtime=rt)
    return app, rt, s


def test_api_basic_and_no_secret_leaks(api_env):
    app, rt, s = api_env
    with TestClient(app) as client:
        assert client.get("/api/health").json()["ok"] is True
        html = client.get("/").text
        assert "Bardin Chat" in html and "Запустить агента" in html
        js = client.get("/static/app.js")
        assert js.status_code == 200
        assert int(js.headers["content-length"]) == len(js.content)
        assert client.get("/static/styles.css").status_code == 200
        assert client.get("/static/favicon.svg").status_code == 200
        # 204 must never carry a body (otherwise uvicorn raises Content-Length mismatch).
        favicon = client.get("/favicon.ico")
        assert favicon.status_code == 204 and favicon.content == b""

        state = client.get("/api/state")
        assert state.status_code == 200
        raw = state.text
        assert "nvapi-super-secret-key-123" not in raw
        assert "tg-secret-hash-999" not in raw
        assert "+79991234567" not in raw
        data = state.json()
        assert len(data["niches"]) == 42
        assert data["llm"]["configured"] is True and data["llm"]["model"] == "test/model"
        assert data["telegram"]["accounts"][0]["phone_masked"].endswith("4567")
        assert data["telegram"]["accounts"][0]["name"] == "main"
        assert data["limits"]["token_limit"] == 500_000
        assert any(x["value"] == "first_touch" for x in data["statuses"])
        assert data["counters"]["leads"] == 0

        accs = client.get("/api/telegram/accounts").json()
        assert accs["accounts"][0]["connected"] is False
        assert "tg-secret-hash-999" not in json.dumps(accs)
        for acc in accs["accounts"]:
            assert "api_hash" not in acc and "api_id" not in acc and "phone" not in acc


def test_api_niches_crud_and_sessions_validation(api_env):
    app, rt, s = api_env
    with TestClient(app) as client:
        created = client.post("/api/niches", json={"name": "Тестовая ниша", "kind": "hard", "keywords": "тест, запрос"})
        assert created.status_code == 201
        niche = created.json()
        assert niche["slug"] == "testovaya-nisha" and niche["keywords"] == ["тест", "запрос"]
        patched = client.patch(f"/api/niches/{niche['id']}", json={"enabled": False})
        assert patched.status_code == 200 and patched.json()["enabled"] is False
        # Disabled niche cannot start an agent.
        resp = client.post("/api/sessions", json={"niche_id": niche["id"], "mode": "full"})
        assert resp.status_code == 409 and "отключена" in resp.json()["detail"]
        client.patch(f"/api/niches/{niche['id']}", json={"enabled": True})
        # Bad mode / unknown niche.
        assert client.post("/api/sessions", json={"niche_id": niche["id"], "mode": "nope"}).status_code == 400
        assert client.post("/api/sessions", json={"niche_id": 999999, "mode": "full"}).status_code == 409
        # Delete empty niche.
        assert client.delete(f"/api/niches/{niche['id']}").status_code == 200
        # A niche with leads cannot be deleted.
        psych = rt.db.get_niche_by_slug("psychology")
        lead = make_lead(rt.db, psych)
        assert client.delete(f"/api/niches/{psych['id']}").status_code == 409
        # Session start (patched search to avoid network), then stop.
        rt.search_service.discover_batch = lambda **kwargs: ([], True)
        started = client.post("/api/sessions", json={"niche_id": psych["id"], "mode": "search"})
        assert started.status_code == 201
        sid = started.json()["id"]
        assert [w["role"] for w in started.json()["workers"]] == ["searcher"]
        assert wait_until(lambda: rt.db.get_session(sid)["status"] == "completed", timeout=8)
        detail = client.get(f"/api/sessions/{sid}").json()
        assert detail["status"] == "completed" and detail["workers"][0]["status"] == "stopped"
        assert client.get("/api/sessions/999999").status_code == 404
        assert client.post("/api/sessions/999999/stop").status_code == 404


def test_api_leads_detail_patch_and_manual_actions(api_env):
    app, rt, s = api_env
    with TestClient(app) as client:
        psych = rt.db.get_niche_by_slug("psychology")
        session = make_session(rt.db, psych["id"])
        lead = make_lead(rt.db, psych, session_id=session["id"], status="analyzed",
                         analysis={**ANALYSIS_JSON, "meta": {"fallback": False}},
                         message_first=valid_first_message(), message_status="prepared")
        rt.db.add_message(lead["id"], "out", "first", "черновик", status="draft")

        listing = client.get(f"/api/leads?niche_id={psych['id']}").json()
        assert listing["total"] == 1
        item = listing["items"][0]
        assert item["name"] == "Марк Бартон" and item["status_label"] == "Анализ проведён"
        assert "raw" not in item and item["has_message"] is True
        assert client.get("/api/leads?q=неттакого").json()["total"] == 0

        detail = client.get(f"/api/leads/{lead['id']}").json()
        assert "raw" not in detail
        assert detail["messages"] and detail["statuses"] and detail["niche"]["name"] == "Психология"
        assert detail["evidence_summary"]["search_results"] == 0
        assert client.get("/api/leads/999999").status_code == 404

        # Manual status change + notes.
        patched = client.patch(f"/api/leads/{lead['id']}", json={"status": "replied", "notes": "созвонились"}).json()
        assert patched["status"] == "replied" and patched["replied_at"] is not None and patched["notes"] == "созвонились"
        assert client.patch(f"/api/leads/{lead['id']}", json={"status": "bogus"}).status_code == 400
        # Changing to rejected cancels follow-up.
        rt.db.update_lead(lead["id"], status="first_touch", followup_due_at="2030-01-01T00:00:00+00:00")
        patched = client.patch(f"/api/leads/{lead['id']}", json={"status": "rejected"}).json()
        assert patched["followup_due_at"] is None

        # Manual re-analysis via API uses rt.llm.
        rt.db.update_lead(lead["id"], status="analyzed")
        rt.llm = FakeLLM([json.dumps(ANALYSIS_JSON, ensure_ascii=False)])
        analyzed = client.post(f"/api/leads/{lead['id']}/analyze")
        assert analyzed.status_code == 200 and analyzed.json()["status"] == "analyzed"
        # Manual message generation.
        rt.llm = FakeLLM([json.dumps({"message": valid_first_message()}, ensure_ascii=False)])
        generated = client.post(f"/api/leads/{lead['id']}/generate-message", json={"force": True})
        assert generated.status_code == 200
        gen = generated.json()
        assert gen["status"] == "message_ready" and gen["message_first"] == valid_first_message()
        # Manual send without a connected Telegram account returns a clear error.
        sent = client.post(f"/api/leads/{lead['id']}/send")
        assert sent.status_code == 409 and "не подключён" in sent.json()["detail"]

        events = client.get(f"/api/events?limit=50").json()["items"]
        assert any(e["type"] == "status_changed" for e in events)
        times = [e["created_at"] for e in events]
        assert times == sorted(times)  # chronological


def test_api_model_selection_dropdown(api_env):
    app, rt, s = api_env
    with TestClient(app) as client:
        state = client.get("/api/state").json()
        llm = state["llm"]
        assert llm["selected_model"] == "test/model"
        ids = [m["id"] for m in llm["available_models"]]
        assert ids == ["test/model", "moonshotai/kimi-k3.1-pro", "nvidia/nemotron-3.5-lightning-30b-a3b"]
        labels = {m["id"]: m["label"] for m in llm["available_models"]}
        assert labels["moonshotai/kimi-k3.1-pro"] == "Kimi K3.1 Pro"
        assert labels["nvidia/nemotron-3.5-lightning-30b-a3b"] == "Nemotron Lightning 30B"

        r = client.post("/api/settings/model", json={"model": "moonshotai/kimi-k3.1-pro"})
        assert r.status_code == 200
        data = r.json()
        assert data["selected_model"] == "moonshotai/kimi-k3.1-pro"
        assert data["model"] == "moonshotai/kimi-k3.1-pro"
        assert data["label"] == "Kimi K3.1 Pro"
        assert rt.llm.model == "moonshotai/kimi-k3.1-pro"
        assert rt.llm._model_chain == ["moonshotai/kimi-k3.1-pro", "test/model", "nvidia/nemotron-3.5-lightning-30b-a3b"]
        assert rt.db.get_setting("llm_model") == "moonshotai/kimi-k3.1-pro"
        state2 = client.get("/api/state").json()
        assert state2["llm"]["selected_model"] == "moonshotai/kimi-k3.1-pro"
        assert any(e["type"] == "model_selected" for e in client.get("/api/events").json()["items"])
        assert client.post("/api/settings/model", json={"model": "unknown/model"}).status_code == 400
        assert rt.llm.selected_model == "moonshotai/kimi-k3.1-pro"

        # Selection persists across app restarts (saved in local DB settings).
        rt2 = AppRuntime(s)
        try:
            assert rt2.llm.selected_model == "moonshotai/kimi-k3.1-pro"
            assert rt2.llm.model == "moonshotai/kimi-k3.1-pro"
        finally:
            rt2.http.close()
            rt2.llm.close()


def test_api_add_telegram_account_locally_and_simplified_login(api_env):
    app, rt, s = api_env
    with TestClient(app) as client:
        # Empty name -> default name for an additional account.
        r = client.post("/api/telegram/accounts", json={
            "name": "", "phone": "+79991112233", "api_id": 123456, "api_hash": "secret-hash-xyz",
        })
        assert r.status_code == 201, r.text
        data = r.json()
        assert data["name"] == "account"
        assert "secret-hash-xyz" not in r.text
        assert data["account"]["phone_masked"].endswith("2233")
        assert "api_hash" not in data["account"] and "api_id" not in data["account"]
        # Saved to the local (gitignored) accounts.json; the existing main account is kept.
        assert s.accounts_path.exists()
        raw = json.loads(s.accounts_path.read_text(encoding="utf-8"))
        names = [a["name"] for a in raw["accounts"]]
        assert "account" in names and "main" in names
        stored = next(a for a in raw["accounts"] if a["name"] == "account")
        assert stored["api_hash"] == "secret-hash-xyz" and stored["proxy"] is None
        # Settings in memory are updated -> runtime can immediately log in.
        cfg = rt.runtime.account_config("account")
        assert cfg is not None and cfg.api_id == 123456 and cfg.phone == "+79991112233"
        assert cfg.proxy is None  # direct PC connection / Windows VPN, no proxy

        state = client.get("/api/state").json()
        accounts = {a["name"]: a for a in state["telegram"]["accounts"]}
        assert "account" in accounts and "main" in accounts
        assert accounts["account"]["phone_masked"].endswith("2233")
        assert "secret-hash-xyz" not in json.dumps(state)
        assert state["telegram"]["instructions"].count("Прокси не нужен") == 1

        # Updating an existing account (same name) overwrites credentials, not duplicates.
        r2 = client.post("/api/telegram/accounts", json={
            "name": "main", "phone": "+79990001122", "api_id": 222, "api_hash": "new-hash-main",
        })
        assert r2.status_code == 201 and r2.json()["name"] == "main"
        raw2 = json.loads(s.accounts_path.read_text(encoding="utf-8"))
        assert len(raw2["accounts"]) == 2
        main_cfg = rt.runtime.account_config("main")
        assert main_cfg.api_id == 222 and main_cfg.phone == "+79990001122" and main_cfg.api_hash == "new-hash-main"

        # Public Telegram Desktop keys are used by default when api_id/api_hash are omitted.
        r_def = client.post("/api/telegram/accounts", json={"name": "defaults", "phone": "+79995556677"})
        assert r_def.status_code == 201, r_def.text
        cfg_def = rt.runtime.account_config("defaults")
        assert cfg_def.api_id == 2040 and cfg_def.api_hash == "b18441a1ff607e10a989891a5462e627"
        assert cfg_def.proxy is None

        # Validation errors.
        assert client.post("/api/telegram/accounts", json={"phone": "123", "api_id": 1, "api_hash": "h"}).status_code == 400
        assert client.post("/api/telegram/accounts", json={"phone": "+79990000000", "api_id": -5, "api_hash": "h"}).status_code == 400
        assert client.post("/api/telegram/accounts", json={"phone": "", "api_id": 1, "api_hash": "h"}).status_code == 400


def test_api_telegram_endpoints(api_env):
    app, rt, s = api_env
    with TestClient(app) as client:
        assert client.post("/api/telegram/login/start", json={"name": "unknown"}).status_code == 400
        assert client.post("/api/telegram/login/code", json={"name": "main", "code": "12345"}).status_code == 400
        assert client.post("/api/telegram/accounts/unknown/resume").status_code == 404
        resumed = client.post("/api/telegram/accounts/main/resume")
        assert resumed.status_code == 200 and resumed.json()["account"]["status"] == "active"
        # Context reset without active sessions is a harmless no-op.
        res = client.post("/api/context/reset", json={})
        assert res.status_code == 200 and res.json()["reset"] == 0
        # API exposes only public account info.
        accounts = client.get("/api/telegram/accounts").json()
        assert accounts["accounts"][0]["phone_masked"].endswith("4567")
        assert accounts["listener_active"] is False
