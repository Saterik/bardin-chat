from __future__ import annotations

import json
import shutil

import httpx
import pytest

from app.context import ContextCheckpointError, ContextManager
from app.llm import (
    LLMClient,
    LLMError,
    LLMNotConfigured,
    LLMResponse,
    estimate_tokens,
    extract_json,
)
from tests.conftest import ROOT, FakeLLM, make_session


@pytest.fixture
def prompts_copy(tmp_path):
    dest = tmp_path / "prompts"
    shutil.copytree(ROOT / "app" / "prompts", dest)
    return dest


def make_ctx(db, settings, session_id, prompts_copy, llm, role="searcher", **kw):
    return ContextManager(
        db, settings, session_id, role, llm,
        prompts_dir=prompts_copy, sessions_dir=settings.sessions_dir, **kw,
    )


def test_default_token_limit_is_500k(settings):
    assert settings.token_limit == 500_000
    session = make_session(db=None, niche_id=1) if False else None  # noqa: F841
    s = settings.public_dict()["limits"]
    assert s["token_limit"] == 500_000


def test_initial_context_parts(db, settings, niche, prompts_copy):
    session = make_session(db, niche["id"])
    llm = FakeLLM([LLMResponse(content="ok", total_tokens=120)])
    ctx = make_ctx(db, settings, session["id"], prompts_copy, llm)
    resp = ctx.ask("Проанализируй лида #1")
    assert resp.content == "ok"
    messages = llm.calls[0]["messages"]
    assert messages[0]["role"] == "system"
    assert "AI-агент Bardin Chat" in messages[0]["content"]
    assert "аналитик бизнеса" in messages[0]["content"]  # analyst.md re-read for searcher role
    assert messages[1]["role"] == "system" and "Краткая сводка прогресса" in messages[1]["content"]
    assert "Психология" in messages[1]["content"]  # niche name from DB summary
    assert messages[2]["role"] == "user" and "Проанализируй лида #1" in messages[2]["content"]
    assert messages[-1] == {"role": "user", "content": "Проанализируй лида #1"}
    assert ctx.tokens_used == 120 and ctx.total_tokens == 120
    assert db.get_session(session["id"])["tokens_used"] == 120


def test_reset_checkpoints_before_clearing_and_rereads_instructions(db, settings, niche, prompts_copy):
    session = make_session(db, niche["id"])
    llm = FakeLLM([LLMResponse(content="first", total_tokens=250), LLMResponse(content="second", total_tokens=50)])
    ctx = make_ctx(db, settings, session["id"], prompts_copy, llm)
    ctx.update_state(last_action="обработан лид #1", cursor={"step": 3, "offset": 2})
    ctx.ask("Задача A")

    # Instructions change on disk — a reset must re-read them.
    system_file = prompts_copy / "system.md"
    system_file.write_text(system_file.read_text(encoding="utf-8") + "\n\nНОВАЯ ИНСТРУКЦИЯ 42", encoding="utf-8")

    data = ctx.reset("manual", "Задача B")
    assert data["reason"] == "manual" and data["tokens_used"] == 250
    assert data["state"]["last_action"] == "обработан лид #1"
    assert data["state"]["cursor"] == {"step": 3, "offset": 2}
    ckpt_file = settings.sessions_dir / f"session_{session['id']}" / "context_searcher.json"
    assert ckpt_file.exists()
    saved = json.loads(ckpt_file.read_text(encoding="utf-8"))
    assert saved["reason"] == "manual" and saved["summary"]
    assert "обработан лид #1" in saved["summary"]

    # history cleared and rebuilt from instructions + summary + task
    assert len(ctx.history) == 3
    assert "НОВАЯ ИНСТРУКЦИЯ 42" in ctx.history[0]["content"]
    assert "Краткая сводка прогресса" in ctx.history[1]["content"]
    assert "Задача B" in ctx.history[2]["content"]
    assert ctx.tokens_used == 0 and ctx.total_tokens == 250 and ctx.resets == 1
    assert db.get_session(session["id"])["resets_count"] == 1

    checkpoints = db.list_context_checkpoints(session["id"])
    assert checkpoints[0]["reason"] == "manual" and checkpoints[0]["role"] == "searcher"
    events = db.list_events(session_id=session["id"])
    assert any(e["type"] == "context_reset" for e in events)

    # The next LLM call receives the re-read instruction, not the old one.
    ctx.ask("Задача B")
    sent = llm.calls[1]["messages"]
    assert "НОВАЯ ИНСТРУКЦИЯ 42" in sent[0]["content"]
    assert "обработан лид #1" in sent[1]["content"]


def test_reset_aborts_if_checkpoint_fails(db, settings, niche, prompts_copy, monkeypatch):
    session = make_session(db, niche["id"])
    ctx = make_ctx(db, settings, session["id"], prompts_copy, FakeLLM([LLMResponse(content="x", total_tokens=10)]))
    ctx.ask("Задача")
    history_before = list(ctx.history)

    def boom(reason):
        raise ContextCheckpointError("диск недоступен")

    monkeypatch.setattr(ctx, "checkpoint", boom)
    with pytest.raises(ContextCheckpointError):
        ctx.reset("manual", "Задача 2")
    # Reset without a checkpoint is forbidden: context must remain intact.
    assert ctx.history == history_before
    assert ctx.tokens_used == 10
    assert ctx.resets == 0


def test_token_threshold_500k_triggers_checkpoint_and_reset(db, settings, niche, prompts_copy):
    assert settings.token_limit == 500_000
    session = make_session(db, niche["id"], token_limit=500_000)
    llm = FakeLLM([
        LLMResponse(content="a", total_tokens=500_000),  # reaches the 500k threshold in one call
        LLMResponse(content="b", total_tokens=10),
    ])
    ctx = make_ctx(db, settings, session["id"], prompts_copy, llm)
    ctx.ask("Задача 1")
    # Threshold reached -> checkpoint saved BEFORE clearing, context cleared & rebuilt.
    assert ctx.resets == 1
    assert ctx.tokens_used == 0
    assert ctx.total_tokens == 500_000
    ckpt = json.loads((settings.sessions_dir / f"session_{session['id']}" / "context_searcher.json").read_text(encoding="utf-8"))
    assert ckpt["reason"] == "token_limit" and ckpt["tokens_used"] == 500_000
    events = [e for e in db.list_events(session_id=session["id"]) if e["type"] == "context_reset"]
    assert events and events[0]["data"]["reason"] == "token_limit"
    # Context was rebuilt from instructions + summary + current task.
    assert len(ctx.history) == 3
    assert ctx.history[0]["role"] == "system" and ctx.history[2]["role"] == "user"
    ctx.ask("Задача 2")
    assert llm.calls[-1]["messages"][0]["role"] == "system"
    assert "Задача 2" in llm.calls[-1]["messages"][-1]["content"]
    assert ctx.tokens_used == 10 and ctx.resets == 1


def test_pre_call_threshold_check_resets_before_exceeding(db, settings, niche, prompts_copy):
    settings.token_limit = 1_000
    session = make_session(db, niche["id"], token_limit=1_000)
    llm = FakeLLM([LLMResponse(content="a", total_tokens=900), LLMResponse(content="b", total_tokens=10)])
    ctx = make_ctx(db, settings, session["id"], prompts_copy, llm, token_limit=1_000)
    ctx.ask("Задача 1")
    assert ctx.tokens_used == 900 and ctx.resets == 0
    # Prompt estimate for the next call pushes the context over the threshold -> reset first.
    ctx.ask("Очень длинная задача " + "x" * 4000)
    assert ctx.resets >= 1
    events = [e for e in db.list_events(session_id=session["id"]) if e["type"] == "context_reset"]
    assert events and events[0]["data"]["reason"] == "token_limit"


def test_subtask_reset_and_manual_reset(db, settings, niche, prompts_copy):
    session = make_session(db, niche["id"])
    llm = FakeLLM([LLMResponse(content="a", total_tokens=10), LLMResponse(content="b", total_tokens=10)])
    ctx = make_ctx(db, settings, session["id"], prompts_copy, llm)
    ctx.ask("Шаг 1")
    ctx.complete_subtask("Шаг 2")
    assert ctx.resets == 1
    ck = db.list_context_checkpoints(session["id"])[0]
    assert ck["reason"] == "subtask_complete"
    assert "Шаг 2" in ctx.history[2]["content"]
    ctx.reset_manual()
    assert ctx.resets == 2
    assert db.list_context_checkpoints(session["id"])[0]["reason"] == "manual"
    # prompts for the role include style examples file if it exists
    settings.style_examples_path.write_text("Пример: «Привет! Видел ваш запуск…»", encoding="utf-8")
    ctx2 = make_ctx(db, settings, session["id"], prompts_copy, FakeLLM([]), role="outreach")
    instructions = ctx2.load_instructions()
    assert "Пример: «Привет! Видел ваш запуск…»" in instructions
    assert "первое личное сообщение" in instructions
    assert "Как писать в переписке" in instructions


def test_loop_detection_resets_and_retries(db, settings, niche, prompts_copy):
    session = make_session(db, niche["id"])
    llm = FakeLLM([
        LLMError("err1"), LLMError("err2"), LLMError("err3"),
        LLMResponse(content="recovered", total_tokens=30),
    ])
    ctx = make_ctx(db, settings, session["id"], prompts_copy, llm)
    with pytest.raises(LLMError):
        ctx.ask("Задача")  # 1st consecutive error
    with pytest.raises(LLMError):
        ctx.ask("Задача")  # 2nd consecutive error
    assert ctx.resets == 0
    resp = ctx.ask("Задача")  # 3rd error triggers checkpoint + reset + retry
    assert resp.content == "recovered"
    assert len(llm.calls) == 4
    assert ctx.resets == 1
    ck = db.list_context_checkpoints(session["id"])[0]
    assert ck["reason"] == "loop_detected"
    assert any(e["type"] == "context_reset" for e in db.list_events(session_id=session["id"]))


def test_loop_detection_raises_if_retry_fails(db, settings, niche, prompts_copy):
    session = make_session(db, niche["id"])
    llm = FakeLLM([LLMError("e1"), LLMError("e2"), LLMError("e3"), LLMError("e4")])
    ctx = make_ctx(db, settings, session["id"], prompts_copy, llm)
    with pytest.raises(LLMError):
        ctx.ask("Задача")
    with pytest.raises(LLMError):
        ctx.ask("Задача")
    with pytest.raises(LLMError):
        ctx.ask("Задача")
    assert ctx.resets == 1
    assert len(llm.calls) == 4
    ck = db.list_context_checkpoints(session["id"])[0]
    assert ck["reason"] == "loop_detected"


def test_summary_contains_db_progress(db, settings, niche, prompts_copy):
    session = make_session(db, niche["id"], target_leads=5)
    db.create_lead({"niche_id": niche["id"], "session_id": session["id"], "name": "A", "status": "analyzed"})
    db.create_lead({"niche_id": niche["id"], "session_id": session["id"], "name": "B", "status": "analyzed"})
    db.create_lead({"niche_id": niche["id"], "session_id": session["id"], "name": "C", "status": "first_touch"})
    ctx = make_ctx(db, settings, session["id"], prompts_copy, FakeLLM([]))
    summary = ctx.progress_summary()
    assert "Психология" in summary
    assert "Лидов в сессии: 3 из цели 5" in summary
    assert "Анализ проведён: 2" in summary
    assert "Первое касание: 1" in summary
    assert "не создавай дублей" in summary.lower()


# ---------------------------------------------------------------------- LLM client
def test_extract_json_variants():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('Вот ответ:\n```json\n{"message": "привет"}\n```\nГотово') == {"message": "привет"}
    assert extract_json('<think>сначала подумаю {"x": 0}</think>{"ok": true}') == {"ok": True}
    assert extract_json('преамбула {"facts": [{"claim": "a"}]} хвост') == {"facts": [{"claim": "a"}]}
    assert extract_json('[1, 2, 3]') == [1, 2, 3]
    with pytest.raises(ValueError):
        extract_json("нет json")


def test_llm_client_requires_key():
    client = LLMClient("")
    with pytest.raises(LLMNotConfigured):
        client.chat([{"role": "user", "content": "hi"}])


def test_llm_client_success_and_usage():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-key"
        body = json.loads(request.content)
        assert body["model"] == "test-model"
        return httpx.Response(200, json={
            "model": "test-model",
            "choices": [{"message": {"content": "Ответ", "reasoning_content": "думал"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        })

    client = LLMClient("test-key", "https://api.example/v1", "test-model",
                       transport=httpx.MockTransport(handler), sleep=lambda s: None)
    resp = client.chat([{"role": "user", "content": "hi"}])
    assert resp.content == "Ответ" and resp.total_tokens == 15 and resp.model == "test-model"


def test_llm_client_json_mode_fallback_on_400():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        if "response_format" in body:
            return httpx.Response(400, json={"error": "response_format not supported"})
        return httpx.Response(200, json={
            "choices": [{"message": {"content": '{"ok": true}'}}],
            "usage": {"total_tokens": 7},
        })

    client = LLMClient("test-key", "https://api.example/v1", "test-model",
                       transport=httpx.MockTransport(handler), sleep=lambda s: None)
    resp = client.chat([{"role": "user", "content": "hi"}], json_mode=True)
    assert extract_json(resp.content) == {"ok": True}
    assert "response_format" in seen[0] and "response_format" not in seen[1]


def test_llm_client_disables_thinking_and_falls_back_on_400():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        if "chat_template_kwargs" in body:
            return httpx.Response(400, json={"error": "unknown field chat_template_kwargs"})
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"total_tokens": 5},
        })

    client = LLMClient("k", "https://api.example/v1", "m", disable_thinking=True,
                       transport=httpx.MockTransport(handler), sleep=lambda s: None)
    resp = client.chat([{"role": "user", "content": "hi"}])
    assert resp.content == "ok"
    assert seen[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "chat_template_kwargs" not in seen[1]


def test_llm_client_switches_to_fallback_model_when_not_found_for_account():
    seen: list[str] = []
    switches: list[tuple[str, str]] = []
    primary = "nvidia/nemotron-3-ultra-550b-a55b"
    fallback = "nvidia/nemotron-3.5-lightning-30b-a3b"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body["model"])
        if body["model"] == primary:
            return httpx.Response(404, json={
                "status": 404, "title": "Not Found",
                "detail": "Function 'abc': Not found for account 'xyz'",
            })
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"total_tokens": 5},
        })

    client = LLMClient(
        "k", "https://api.example/v1", primary,
        fallback_model=fallback,
        on_model_fallback=lambda old, new: switches.append((old, new)),
        transport=httpx.MockTransport(handler), sleep=lambda s: None,
    )
    resp = client.chat([{"role": "user", "content": "hi"}], json_mode=True)
    assert resp.content == "ok"
    assert seen == [primary, fallback]
    assert client.model == fallback and client.model_switched is True
    assert switches == [(primary, fallback)]


def test_default_llm_model_is_nemotron_550b():
    from app.config import Settings

    s = Settings()
    assert s.nvidia_model == "nvidia/nemotron-3-ultra-550b-a55b"
    assert s.nvidia_fallback_model == "nvidia/nemotron-3.5-lightning-30b-a3b"


def test_llm_client_retries_empty_reasoning_with_bigger_budget():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        if len(calls) == 1:
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "", "reasoning_content": "long thoughts"}}],
                "usage": {"total_tokens": 100},
            })
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "готово"}}],
            "usage": {"total_tokens": 50},
        })

    client = LLMClient("test-key", "https://api.example/v1", "m", max_tokens=100, max_retries=2,
                       transport=httpx.MockTransport(handler), sleep=lambda s: None)
    resp = client.chat([{"role": "user", "content": "hi"}])
    assert resp.content == "готово"
    assert calls[0]["max_tokens"] == 100 and calls[1]["max_tokens"] == 200


def test_llm_client_auth_error_does_not_leak_key():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "bad key"})

    client = LLMClient("super-secret-api-key", "https://api.example/v1", "m",
                       transport=httpx.MockTransport(handler), sleep=lambda s: None)
    with pytest.raises(LLMError) as exc:
        client.chat([{"role": "user", "content": "hi"}])
    assert "super-secret-api-key" not in str(exc.value)


def test_estimate_tokens():
    assert estimate_tokens("") == 0
    assert estimate_tokens("Привет, мир!") > 0
    assert estimate_tokens("a" * 250) >= 100
