"""FastAPI backend + static UI for the Bardin Chat desktop app."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import Settings, load_settings, save_local_account
from .context import ContextManager
from .db import now_iso
from .models import (
    MODE_LABELS,
    ROLE_LABELS,
    STATUS_LABELS,
    STATUS_ORDER,
    STATUS_REJECTED,
    STATUS_REPLIED,
    STATUS_UNUSABLE,
)
from .runtime import AppRuntime
from .sources.tme import tme_username_from_url
from .telegram_runtime import TelegramError, TelegramFloodWait
from .workers import SessionConflictError


# ---------------------------------------------------------------------- request models
class NicheCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    kind: str = "soft"
    keywords: list[str] | str | None = None


class NicheUpdate(BaseModel):
    name: str | None = None
    kind: str | None = None
    keywords: list[str] | str | None = None
    enabled: bool | None = None


class SessionCreate(BaseModel):
    niche_id: int
    mode: str = "full"
    target_leads: int | None = Field(default=None, ge=1, le=200)
    time_limit_minutes: int | None = Field(default=None, ge=1, le=24 * 60)


class LeadUpdate(BaseModel):
    status: str | None = None
    notes: str | None = None


class ResetContextRequest(BaseModel):
    session_id: int | None = None
    role: str | None = None


MODEL_LABELS = {
    "nvidia/nemotron-3-ultra-550b-a55b": "Nemotron 550B",
    "moonshotai/kimi-k3.1-pro": "Kimi K3.1 Pro",
    "nvidia/nemotron-3.5-lightning-30b-a3b": "Nemotron Lightning 30B",
}


class ModelSelectRequest(BaseModel):
    model: str


class TelegramAccountCreate(BaseModel):
    name: str | None = None
    phone: str
    api_id: int | None = None
    api_hash: str | None = None


class LoginStartRequest(BaseModel):
    name: str


class LoginCodeRequest(BaseModel):
    name: str
    code: str


class LoginPasswordRequest(BaseModel):
    name: str
    password: str


class GenerateMessageRequest(BaseModel):
    force: bool = True


# ---------------------------------------------------------------------- serializers
LEAD_SUMMARY_FIELDS = (
    "id", "niche_id", "session_id", "name", "niche_label", "activity", "contact_type",
    "contact_url", "tg_username", "subscribers", "website", "status", "message_status",
    "first_touch_at", "followup_due_at", "followup_sent_at", "replied_at", "updated_at",
    "created_at", "last_error",
)


def _lead_summary(lead: dict[str, Any]) -> dict[str, Any]:
    out = {k: lead.get(k) for k in LEAD_SUMMARY_FIELDS}
    out["status_label"] = STATUS_LABELS.get(lead.get("status", ""), lead.get("status"))
    out["contact_username"] = tme_username_from_url(lead.get("contact_url")) or lead.get("tg_username")
    out["has_message"] = bool(lead.get("message_first"))
    out["has_followup"] = bool(lead.get("message_followup"))
    out["socials_count"] = len(lead.get("socials") or [])
    out["products_count"] = len(lead.get("products") or [])
    return out


def _public_event(ev: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": ev.get("id"),
        "session_id": ev.get("session_id"),
        "lead_id": ev.get("lead_id"),
        "level": ev.get("level"),
        "type": ev.get("type"),
        "message": ev.get("message"),
        "created_at": ev.get("created_at"),
    }


def _telegram_public(rt: AppRuntime) -> dict[str, Any]:
    try:
        accounts = rt.runtime.public_accounts() if hasattr(rt.runtime, "public_accounts") else []
    except Exception:  # noqa: BLE001
        accounts = []
    try:
        connected = list(rt.runtime.connected_accounts())
    except Exception:  # noqa: BLE001
        connected = []
    return {
        "configured": bool(getattr(rt.settings, "accounts", [])),
        "accounts": accounts,
        "connected": connected,
        "listener_active": bool(connected),
        "instructions": "Добавьте аккаунт прямо в приложении: телефон, api_id и api_hash с my.telegram.org. "
                        "Данные сохраняются локально в data/accounts.json и не попадают в Git. "
                        "Прокси не нужен — используется подключение вашего ПК (VPN на уровне Windows тоже работает). "
                        "Сессии хранятся локально в data/telegram_sessions/.",
    }


# ---------------------------------------------------------------------- app factory
def create_app(settings: Settings | None = None, runtime: AppRuntime | None = None) -> FastAPI:
    rt = runtime or AppRuntime(settings or load_settings())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        rt.start()
        try:
            yield
        finally:
            rt.shutdown()

    app = FastAPI(title="Bardin Chat", version="0.1.0", lifespan=lifespan)
    app.state.rt = rt
    web_dir: Path = rt.settings.web_dir

    if (web_dir / "static").exists():
        app.mount("/static", StaticFiles(directory=str(web_dir / "static")), name="static")

    # ------------------------------------------------------------------ pages
    @app.get("/", include_in_schema=False)
    def index():
        file = web_dir / "index.html"
        if not file.exists():
            raise HTTPException(500, "UI не найден")
        return FileResponse(file, headers={"Cache-Control": "no-store"})

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        # 204 must have an empty body: sending a body without Content-Length
        # makes uvicorn/httptools raise "Response content longer than Content-Length".
        return Response(status_code=204)

    @app.get("/api/health")
    def health():
        return {"ok": True, "time": now_iso()}

    # ------------------------------------------------------------------ state
    @app.get("/api/state")
    def state():
        counters = rt.db.global_counters()
        niches = rt.db.list_niches()
        sessions = rt.workers.active_sessions()
        recent = []
        for s in rt.db.list_sessions(limit=6):
            niche = rt.db.get_niche(s["niche_id"]) or {}
            recent.append({
                "id": s["id"], "niche_id": s["niche_id"], "niche_name": niche.get("name", ""),
                "mode": s["mode"], "status": s["status"], "started_at": s["started_at"],
                "ended_at": s["ended_at"], "tokens_used": s["tokens_used"],
                "resets_count": s["resets_count"], "error": s.get("error"),
                "target_leads": s["target_leads"],
            })
        events = [_public_event(e) for e in rt.db.list_events(limit=80)]
        events.reverse()
        llm_public = dict(rt.settings.public_dict()["llm"])
        llm_public["configured_model"] = rt.settings.nvidia_model
        llm_public["model"] = getattr(rt.llm, "model", rt.settings.nvidia_model)
        llm_public["fallback_model"] = rt.settings.nvidia_fallback_model
        llm_public["fallback_model_2"] = rt.settings.nvidia_fallback_model_2
        llm_public["models"] = [
            rt.settings.nvidia_model, rt.settings.nvidia_fallback_model, rt.settings.nvidia_fallback_model_2,
        ]
        llm_public["model_fallback_used"] = bool(getattr(rt.llm, "model_switched", False))
        configured_models = list(getattr(rt.llm, "configured_models", None) or [
            rt.settings.nvidia_model, rt.settings.nvidia_fallback_model, rt.settings.nvidia_fallback_model_2,
        ])
        configured_models = [m for m in configured_models if m]
        llm_public["selected_model"] = getattr(rt.llm, "selected_model", rt.settings.nvidia_model)
        llm_public["available_models"] = [
            {"id": m, "label": MODEL_LABELS.get(m, m)} for m in configured_models
        ]
        active_tokens = sum(int(s.get("tokens_used") or 0) for s in sessions)
        tokens_public = {
            "used": rt.db.total_tokens_used(),
            "active_used": active_tokens,
            "limit": rt.settings.token_limit,
        }
        return {
            "counters": counters,
            "niches": niches,
            "sessions": sessions,
            "recent_sessions": recent,
            "telegram": _telegram_public(rt),
            "events": events,
            "llm": llm_public,
            "tokens": tokens_public,
            "sources": rt.settings.public_dict()["sources"],
            "limits": rt.settings.public_dict()["limits"],
            "statuses": [{"value": s, "label": STATUS_LABELS[s]} for s in STATUS_ORDER],
            "modes": [{"value": k, "label": v} for k, v in MODE_LABELS.items()],
            "roles": ROLE_LABELS,
            "server_time": now_iso(),
        }

    # ------------------------------------------------------------------ niches
    @app.get("/api/niches")
    def list_niches():
        return {"items": rt.db.list_niches()}

    @app.post("/api/niches", status_code=201)
    def add_niche(body: NicheCreate):
        try:
            niche = rt.db.add_niche(body.name, body.kind, body.keywords if isinstance(body.keywords, list) else (
                [k.strip() for k in (body.keywords or "").replace("\n", ",").split(",") if k.strip()] or None
            ))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        rt.db.log(None, None, "niche_added", f"Добавлена ниша «{niche['name']}» ({'твёрдая' if niche['kind'] == 'hard' else 'мягкая'})")
        return niche

    @app.patch("/api/niches/{niche_id}")
    def patch_niche(niche_id: int, body: NicheUpdate):
        niche = rt.db.get_niche(niche_id)
        if not niche:
            raise HTTPException(404, "Ниша не найдена")
        fields = body.model_dump(exclude_unset=True)
        updated = rt.db.update_niche(niche_id, fields)
        if "enabled" in fields:
            rt.db.log(None, None, "niche_toggled", f"Ниша «{updated['name']}» {'включена' if updated['enabled'] else 'отключена'}")
        return updated

    @app.delete("/api/niches/{niche_id}")
    def delete_niche(niche_id: int):
        niche = rt.db.get_niche(niche_id)
        if not niche:
            raise HTTPException(404, "Ниша не найдена")
        if rt.db.active_session_for_niche(niche_id):
            raise HTTPException(409, "По нише работает агент — сначала остановите сессию")
        ok, message = rt.db.delete_niche(niche_id)
        if not ok:
            raise HTTPException(409, message)
        rt.db.log(None, None, "niche_deleted", f"Ниша «{niche['name']}» удалена")
        return {"ok": True}

    # ------------------------------------------------------------------ sessions
    @app.get("/api/sessions")
    def list_sessions():
        out = []
        for s in rt.db.list_sessions(limit=30):
            detail = rt.workers.get_session_detail(s["id"]) or s
            niche = rt.db.get_niche(s["niche_id"]) or {}
            detail["niche_name"] = niche.get("name", "")
            out.append(detail)
        return {"items": out}

    @app.post("/api/sessions", status_code=201)
    def create_session(body: SessionCreate):
        try:
            session = rt.workers.start_session(
                body.niche_id, mode=body.mode, target_leads=body.target_leads,
                time_limit_minutes=body.time_limit_minutes,
            )
        except SessionConflictError as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return session

    @app.get("/api/sessions/{session_id}")
    def get_session(session_id: int):
        detail = rt.workers.get_session_detail(session_id)
        if not detail:
            raise HTTPException(404, "Сессия не найдена")
        niche = rt.db.get_niche(detail["niche_id"]) or {}
        detail["niche_name"] = niche.get("name", "")
        return detail

    @app.post("/api/sessions/{session_id}/stop")
    def stop_session(session_id: int):
        session = rt.workers.stop_session(session_id)
        if not session:
            raise HTTPException(404, "Сессия не найдена")
        return session

    @app.post("/api/sessions/{session_id}/reset-context")
    def reset_session_context(session_id: int, body: ResetContextRequest | None = None):
        if not rt.db.get_session(session_id):
            raise HTTPException(404, "Сессия не найдена")
        role = body.role if body else None
        return rt.workers.reset_context(session_id=session_id, role=role)

    @app.post("/api/context/reset")
    def reset_context(body: ResetContextRequest | None = None):
        session_id = body.session_id if body else None
        role = body.role if body else None
        return rt.workers.reset_context(session_id=session_id, role=role)

    # ------------------------------------------------------------------ leads
    @app.get("/api/leads")
    def list_leads(
        niche_id: int | None = None,
        status: str | None = None,
        q: str | None = None,
        session_id: int | None = None,
        limit: int = Query(100, ge=1, le=500),
        offset: int = Query(0, ge=0),
    ):
        leads, total = rt.db.list_leads(
            niche_id=niche_id, status=status, q=q, session_id=session_id, limit=limit, offset=offset
        )
        counts = rt.db.count_leads_by_status(niche_id=niche_id)
        return {
            "items": [_lead_summary(lead) for lead in leads],
            "total": total,
            "status_counts": counts,
            "offset": offset,
            "limit": limit,
        }

    @app.get("/api/leads/{lead_id}")
    def get_lead(lead_id: int):
        lead = rt.db.get_lead(lead_id)
        if not lead:
            raise HTTPException(404, "Лид не найден")
        detail = {k: v for k, v in lead.items() if k != "raw"}
        detail["status_label"] = STATUS_LABELS.get(lead.get("status", ""), lead.get("status"))
        detail["messages"] = rt.db.list_messages(lead_id)
        detail["events"] = [_public_event(e) for e in reversed(rt.db.list_events(lead_id=lead_id, limit=80))]
        detail["niche"] = rt.db.get_niche(lead["niche_id"])
        detail["statuses"] = [{"value": s, "label": STATUS_LABELS[s]} for s in STATUS_ORDER]
        evidence = (lead.get("raw") or {}).get("evidence") or {}
        detail["evidence_summary"] = {
            "tme_kind": (evidence.get("tme") or {}).get("kind"),
            "tme_posts": len((evidence.get("tme") or {}).get("posts") or []),
            "search_results": len(evidence.get("search_results") or []),
            "website_pages": len(((evidence.get("website") or {}).get("pages")) or []),
            "prices": ((evidence.get("website") or {}).get("prices")) or [],
            "contact_candidates": evidence.get("contact_candidates") or [],
        }
        return detail

    @app.patch("/api/leads/{lead_id}")
    def patch_lead(lead_id: int, body: LeadUpdate):
        lead = rt.db.get_lead(lead_id)
        if not lead:
            raise HTTPException(404, "Лид не найден")
        updates: dict[str, Any] = {}
        fields = body.model_dump(exclude_unset=True)
        if "status" in fields and fields["status"] is not None:
            status = fields["status"]
            if status not in STATUS_LABELS:
                raise HTTPException(400, f"Неизвестный статус: {status}")
            updates["status"] = status
            if status in {STATUS_REJECTED, "dead"}:
                updates["followup_due_at"] = None
            if status == STATUS_REPLIED and not lead.get("replied_at"):
                updates["replied_at"] = now_iso()
        if "notes" in fields and fields["notes"] is not None:
            updates["notes"] = str(fields["notes"])[:4000]
        if not updates:
            return get_lead(lead_id)
        rt.db.update_lead(lead_id, **updates)
        if "status" in updates and updates["status"] != lead.get("status"):
            rt.db.log(
                lead.get("session_id"), lead_id, "status_changed",
                f"Статус лида «{lead.get('name') or lead_id}» изменён вручную: "
                f"{STATUS_LABELS.get(lead.get('status'), lead.get('status'))} → {STATUS_LABELS.get(updates['status'], updates['status'])}",
            )
        return get_lead(lead_id)

    def _manual_ctx(lead: dict[str, Any], role: str) -> ContextManager:
        if not lead.get("session_id") or not rt.db.get_session(lead["session_id"]):
            raise HTTPException(409, "У лида нет сессии — ручной запуск недоступен")
        return ContextManager(rt.db, rt.settings, lead["session_id"], role, rt.llm)

    @app.post("/api/leads/{lead_id}/analyze")
    def analyze_lead(lead_id: int):
        lead = rt.db.get_lead(lead_id)
        if not lead:
            raise HTTPException(404, "Лид не найден")
        ctx = _manual_ctx(lead, "searcher")
        try:
            updated = rt.analysis_service.analyze_lead(lead_id, ctx)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(502, f"Анализ не выполнен: {str(exc)[:300]}") from exc
        return get_lead(lead_id)

    @app.post("/api/leads/{lead_id}/generate-message")
    def generate_message(lead_id: int, body: GenerateMessageRequest | None = None):
        lead = rt.db.get_lead(lead_id)
        if not lead:
            raise HTTPException(404, "Лид не найден")
        if not lead.get("analysis"):
            raise HTTPException(409, "Сначала проведите анализ бизнеса")
        ctx = _manual_ctx(lead, "outreach")
        try:
            rt.message_service.generate_first_message(lead_id, ctx, force=True if body is None else body.force)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(502, f"Сообщение не подготовлено: {str(exc)[:300]}") from exc
        return get_lead(lead_id)

    @app.post("/api/leads/{lead_id}/send")
    def send_lead(lead_id: int):
        lead = rt.db.get_lead(lead_id)
        if not lead:
            raise HTTPException(404, "Лид не найден")
        if lead.get("status") != "message_ready":
            raise HTTPException(409, "Лид не в статусе «Сообщение подготовлено»")
        result = rt.outreach.send_first_touch(lead_id)
        if result.get("status") != "sent":
            detail = result.get("reason") or result.get("error") or result.get("status")
            raise HTTPException(409, f"Отправка не выполнена: {detail}")
        return {"ok": True, "result": result, "lead": get_lead(lead_id)}

    @app.post("/api/settings/model")
    def select_model(body: ModelSelectRequest):
        configured = list(getattr(rt.llm, "configured_models", None) or [
            rt.settings.nvidia_model, rt.settings.nvidia_fallback_model, rt.settings.nvidia_fallback_model_2,
        ])
        if body.model not in configured or not hasattr(rt.llm, "set_model"):
            raise HTTPException(400, "Неизвестная модель")
        rt.llm.set_model(body.model)
        rt.db.set_setting("llm_model", body.model)
        rt.db.log(None, None, "model_selected", f"Выбрана модель LLM: {MODEL_LABELS.get(body.model, body.model)}")
        return {
            "ok": True,
            "selected_model": rt.llm.selected_model,
            "model": rt.llm.model,
            "label": MODEL_LABELS.get(body.model, body.model),
        }

    # ------------------------------------------------------------------ telegram
    @app.get("/api/telegram/accounts")
    def telegram_accounts():
        return _telegram_public(rt)

    @app.post("/api/telegram/accounts", status_code=201)
    def add_telegram_account(body: TelegramAccountCreate):
        try:
            cfg = save_local_account(
                rt.settings, name=body.name, api_id=body.api_id, api_hash=body.api_hash, phone=body.phone
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except OSError as exc:
            raise HTTPException(500, "Не удалось сохранить локальный конфиг аккаунта") from exc
        try:
            if hasattr(rt.runtime, "sync_accounts_to_db"):
                rt.runtime.sync_accounts_to_db()
        except Exception:  # noqa: BLE001
            pass
        rt.db.log(
            None, None, "telegram_account_saved",
            f"Telegram-аккаунт «{cfg.name}» сохранён локально (данные не покидают ПК и не попадают в Git)",
        )
        public = _telegram_public(rt)
        account = next((a for a in public["accounts"] if a["name"] == cfg.name), None)
        return {"ok": True, "name": cfg.name, "account": account}

    @app.post("/api/telegram/login/start")
    def telegram_login_start(body: LoginStartRequest):
        try:
            return rt.runtime.start_login(body.name)
        except TelegramFloodWait as exc:
            raise HTTPException(429, str(exc)) from exc
        except TelegramError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/telegram/login/code")
    def telegram_login_code(body: LoginCodeRequest):
        try:
            return rt.runtime.submit_code(body.name, body.code)
        except TelegramFloodWait as exc:
            raise HTTPException(429, str(exc)) from exc
        except TelegramError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/telegram/login/password")
    def telegram_login_password(body: LoginPasswordRequest):
        try:
            return rt.runtime.submit_password(body.name, body.password)
        except TelegramError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/telegram/accounts/{name}/resume")
    def telegram_resume(name: str):
        acc = rt.db.get_account(name)
        if not acc:
            raise HTTPException(404, "Аккаунт не найден")
        updated = rt.gate.resume(name)
        try:
            if hasattr(rt.runtime, "reconnect"):
                rt.runtime.reconnect()
        except Exception as exc:  # noqa: BLE001
            rt.db.log(None, None, "telegram_runtime", f"Не удалось переподключить аккаунт «{name}»: {str(exc)[:160]}", level="warn")
        rt.db.log(None, None, "account_resumed", f"Аккаунт «{name}» возобновлён вручную")
        return {"ok": True, "account": updated}

    @app.get("/api/events")
    def list_events(limit: int = Query(80, ge=1, le=500), session_id: int | None = None):
        events = [_public_event(e) for e in rt.db.list_events(limit=limit, session_id=session_id)]
        events.reverse()
        return {"items": events}

    return app


app = create_app()
