"""Multi-agent worker orchestration.

Each started session spawns 2–3 workers:
  • searcher — discovers, validates, enriches and analyzes leads;
  • outreach — prepares personalized messages and sends them within limits;
  • listener — handles due follow-ups / dead marking (replies are pushed in by
    the Telegram runtime as soon as they arrive).
Multiple sessions (niches) can run concurrently, each in isolated threads with
its own context managers and stop event.
"""

from __future__ import annotations

import threading
import time
import traceback
from typing import Any

from .context import ContextManager
from .db import now_iso, to_iso, utcnow
from .models import MODE_LABELS, ROLE_LABELS

MODE_ROLES: dict[str, list[str]] = {
    "full": ["searcher", "outreach", "listener"],
    "search": ["searcher"],
    "outreach": ["outreach", "listener"],
}


class SessionConflictError(Exception):
    pass


class WorkerHeartbeat:
    def __init__(self, db, worker_id: int, stop_event: threading.Event, stats: dict[str, Any]):
        self.db = db
        self.worker_id = worker_id
        self.stop_event = stop_event
        self.stats = stats
        self._last_beat = 0.0

    def beat(self, force: bool = False) -> None:
        now = time.time()
        if force or now - self._last_beat >= 1.0:
            self.db.update_worker(
                self.worker_id, heartbeat_at=now_iso(), stats=self.stats, status="running"
            )
            self._last_beat = now

    def sleep(self, seconds: float) -> bool:
        """Interruptible sleep that keeps heartbeats alive. Returns True if stopped."""
        end = time.time() + max(0.0, seconds)
        while time.time() < end:
            if self.stop_event.is_set():
                return True
            self.beat()
            self.stop_event.wait(min(0.4, max(0.0, end - time.time())))
        return self.stop_event.is_set()

    @property
    def stopped(self) -> bool:
        return self.stop_event.is_set()


class WorkerManager:
    def __init__(self, services):
        self.services = services
        self.db = services.db
        self.settings = services.settings
        self.runtime = services.runtime
        self._lock = threading.RLock()
        self._sessions: dict[int, dict[str, Any]] = {}
        self._followup_lock = threading.Lock()
        self._scheduler_stop = threading.Event()
        self._scheduler_thread: threading.Thread | None = None

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        self.recover_stale()
        if self._scheduler_thread is None or not self._scheduler_thread.is_alive():
            self._scheduler_stop.clear()
            self._scheduler_thread = threading.Thread(
                target=self._scheduler_loop, name="followup-scheduler", daemon=True
            )
            self._scheduler_thread.start()

    def shutdown(self) -> None:
        self._scheduler_stop.set()
        with self._lock:
            session_ids = list(self._sessions.keys())
        for sid in session_ids:
            self.stop_session(sid)
        deadline = time.time() + 8
        for sid in session_ids:
            with self._lock:
                state = self._sessions.get(sid)
            if state:
                for t in state.get("threads", []):
                    t.join(timeout=max(0.1, deadline - time.time()))
        if self._scheduler_thread is not None:
            self._scheduler_thread.join(timeout=3)

    def recover_stale(self) -> None:
        """Mark only genuinely stale sessions/workers from a dead process as interrupted.

        A session whose worker heartbeat is fresh may belong to another live app
        instance sharing the same data dir — clobbering it would hide a working
        agent from the UI and make it impossible to stop. Fresh sessions are left
        untouched; stale ones (no heartbeat for >25s) are marked interrupted.
        """
        from .db import from_iso

        now = now_iso()
        stale_after = 25.0
        now_ts = time.time()
        try:
            active_workers = self.db.query(
                "SELECT id, session_id, heartbeat_at, started_at FROM workers "
                "WHERE status IN ('starting', 'running', 'idle')"
            )
            fresh_sessions: set[int] = set()
            for w in active_workers:
                hb = from_iso(w.get("heartbeat_at")) or from_iso(w.get("started_at"))
                if hb is not None and (now_ts - hb.timestamp()) < stale_after:
                    fresh_sessions.add(int(w["session_id"]))
            for w in active_workers:
                if int(w["session_id"]) in fresh_sessions:
                    continue
                self.db.update_worker(
                    w["id"], status="error", last_error="Прервано перезапуском приложения", stopped_at=now
                )
            for s in self.db.query("SELECT id FROM sessions WHERE status IN ('running', 'stopping')"):
                if int(s["id"]) in fresh_sessions:
                    continue
                self.db.update_session(
                    s["id"], status="stopped", ended_at=now, error="Прервано перезапуском приложения"
                )
                for w in self.db.query(
                    "SELECT id FROM workers WHERE session_id = ? AND status IN ('starting', 'running', 'idle')",
                    (s["id"],),
                ):
                    self.db.update_worker(
                        w["id"], status="error", last_error="Прервано перезапуском приложения", stopped_at=now
                    )
        except Exception:  # noqa: BLE001
            pass

    def _scheduler_loop(self) -> None:
        interval = max(2.0, float(getattr(self.settings, "scheduler_interval", 5.0)))
        while not self._scheduler_stop.is_set():
            # Run an immediate pass on startup (important after restart/48h overdue),
            # then wait between passes. Due follow-ups are processed oldest-first.
            try:
                with self._followup_lock:
                    self.services.outreach.process_due_followups(now=time.time(), limit=20)
            except Exception as exc:  # noqa: BLE001
                self.db.log(None, None, "scheduler_error", f"Ошибка планировщика follow-up: {str(exc)[:200]}", level="warn")
            if self._scheduler_stop.wait(interval):
                break

    # ------------------------------------------------------------------ start/stop
    def start_session(
        self,
        niche_id: int,
        mode: str = "full",
        target_leads: int | None = None,
        time_limit_minutes: int | None = None,
    ) -> dict[str, Any]:
        if mode not in MODE_ROLES:
            raise ValueError(f"Неизвестный режим: {mode}")
        niche = self.db.get_niche(niche_id)
        if not niche:
            raise SessionConflictError(f"Ниша #{niche_id} не найдена")
        if not niche.get("enabled"):
            raise SessionConflictError("Ниша отключена — включите её перед запуском")
        with self._lock:
            existing = self.db.active_session_for_niche(niche_id)
            if existing:
                raise SessionConflictError(f"В этой нише уже работает агент (сессия #{existing['id']})")
            if self.db.count_active_sessions() >= int(self.settings.max_concurrent_sessions):
                raise SessionConflictError(
                    f"Достигнут лимит одновременно работающих агентов ({self.settings.max_concurrent_sessions}). "
                    "Остановите одну из сессий."
                )
            target = int(target_leads or self.settings.target_leads)
            limit = int(time_limit_minutes or self.settings.time_limit_minutes)
            session = self.db.create_session(
                niche_id, mode=mode, target_leads=target, time_limit_minutes=limit,
                token_limit=self.settings.token_limit,
            )
            sid = session["id"]
            stop_event = threading.Event()
            roles = MODE_ROLES[mode]
            state: dict[str, Any] = {
                "stop": stop_event,
                "threads": [],
                "worker_ids": [],
                "contexts": {},
                "coordinator": None,
            }
            self._sessions[sid] = state
            for role in roles:
                worker = self.db.create_worker(sid, role)
                ctx = ContextManager(self.db, self.settings, sid, role, self.services.llm)
                state["contexts"][role] = ctx
                t = threading.Thread(
                    target=self._worker_thread,
                    args=(sid, worker["id"], role, stop_event, ctx),
                    name=f"worker-{sid}-{role}",
                    daemon=True,
                )
                state["threads"].append(t)
                state["worker_ids"].append(worker["id"])
            coord = threading.Thread(
                target=self._coordinator, args=(sid, state), name=f"coordinator-{sid}", daemon=True
            )
            state["coordinator"] = coord
            self.db.log(
                sid, None, "session_started",
                f"Сессия #{sid} запущена: ниша «{niche['name']}», режим «{MODE_LABELS.get(mode, mode)}», "
                f"воркеры: {', '.join(ROLE_LABELS.get(r, r) for r in roles)}. Цель: {target} лидов.",
                level="success",
            )
            for t in state["threads"]:
                t.start()
            coord.start()
            return self.get_session_detail(sid)

    def stop_session(self, session_id: int) -> dict[str, Any] | None:
        session = self.db.get_session(session_id)
        if not session:
            return None
        with self._lock:
            state = self._sessions.get(session_id)
        self.db.update_session(session_id, stop_requested=1)
        if state:
            # Always signal live threads, even if the DB row was altered externally.
            self.db.update_session(session_id, status="stopping", ended_at=None, error=None)
            state["stop"].set()
            self.db.log(session_id, None, "session_stopping", f"Запрошена остановка сессии #{session_id}")
        elif session.get("status") in {"running", "stopping"}:
            # DB-only session (no live threads in this process): mark stopped and close workers.
            self.db.update_session(session_id, status="stopped", ended_at=now_iso())
            for w in self.db.list_workers(session_id):
                if w.get("status") in {"starting", "running", "idle"}:
                    self.db.update_worker(w["id"], status="stopped", stopped_at=now_iso(), last_error="Остановлено вручную")
            self.db.log(session_id, None, "session_stopping", f"Сессия #{session_id} остановлена вручную")
        else:
            self.db.log(session_id, None, "session_stopping", f"Запрошена остановка сессии #{session_id} (уже не активна)")
        return self.db.get_session(session_id)

    def _coordinator(self, session_id: int, state: dict[str, Any]) -> None:
        for t in state["threads"]:
            t.join()
        session = self.db.get_session(session_id) or {}
        stop_requested = bool(session.get("stop_requested")) or state["stop"].is_set()
        workers = self.db.list_workers(session_id)
        statuses = [w.get("status") for w in workers]
        if stop_requested:
            status = "stopped"
        elif statuses and all(s == "error" for s in statuses):
            status = "error"
        else:
            status = "completed"
        self.db.log(
            session_id, None, "session_finished",
            f"Сессия #{session_id} завершена со статусом «{status}»",
            level="success" if status == "completed" else ("warn" if status == "stopped" else "error"),
        )
        # Remove from the live registry BEFORE writing the final DB status, so the
        # UI can never observe "in-memory live + DB stopped" and resurrect the session.
        with self._lock:
            self._sessions.pop(session_id, None)
        self.db.update_session(session_id, status=status, ended_at=now_iso())

    # ------------------------------------------------------------------ manual context reset
    def reset_context(self, session_id: int | None = None, role: str | None = None) -> dict[str, Any]:
        targets: list[tuple[int, str, ContextManager]] = []
        with self._lock:
            for sid, state in self._sessions.items():
                if session_id is not None and sid != session_id:
                    continue
                for r, ctx in state["contexts"].items():
                    if role and r != role:
                        continue
                    targets.append((sid, r, ctx))
        reset_count = 0
        for sid, r, ctx in targets:
            try:
                ctx.reset_manual("Продолжи работу с текущего места после ручного сброса контекста, без дублей.")
                reset_count += 1
            except Exception as exc:  # noqa: BLE001
                self.db.log(sid, None, "context_reset_error", f"Не удалось сбросить контекст ({r}): {str(exc)[:200]}", level="error")
        if reset_count == 0:
            self.db.log(
                session_id, None, "context_reset_skipped",
                "Ручной сброс контекста: активных контекстов нет (агент не запущен)",
            )
        return {"reset": reset_count, "targets": [{"session_id": s, "role": r} for s, r, _ in targets]}

    # ------------------------------------------------------------------ workers
    def _worker_thread(
        self, session_id: int, worker_id: int, role: str, stop_event: threading.Event, ctx: ContextManager
    ) -> None:
        stats: dict[str, Any] = {"actions": 0, "errors": 0}
        hb = WorkerHeartbeat(self.db, worker_id, stop_event, stats)
        self.db.update_worker(worker_id, status="running", heartbeat_at=now_iso())
        self.db.log(
            session_id, None, "worker_started",
            f"Воркер «{ROLE_LABELS.get(role, role)}» запущен (сессия #{session_id})",
        )
        try:
            if role == "searcher":
                self._run_searcher(session_id, ctx, hb)
            elif role == "outreach":
                self._run_outreach(session_id, ctx, hb)
            elif role == "listener":
                self._run_listener(session_id, ctx, hb)
            else:
                raise ValueError(f"Неизвестная роль воркера: {role}")
            self.db.update_worker(worker_id, status="stopped", stopped_at=now_iso(), stats=stats)
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"
            self.db.update_worker(worker_id, status="error", last_error=err[:400], stopped_at=now_iso(), stats=stats)
            self.db.log(
                session_id, None, "worker_error",
                f"Воркер «{ROLE_LABELS.get(role, role)}» завершился с ошибкой: {err[:300]}",
                level="error", data={"trace": traceback.format_exc()[-1200:]},
            )
        finally:
            self.db.log(
                session_id, None, "worker_stopped",
                f"Воркер «{ROLE_LABELS.get(role, role)}» остановлен (действий: {stats.get('actions', 0)}, "
                f"ошибок: {stats.get('errors', 0)})",
            )

    def _deadline(self, session: dict[str, Any]) -> float:
        started = session.get("started_at")
        from .db import from_iso

        dt = from_iso(started) or utcnow()
        return dt.timestamp() + float(session.get("time_limit_minutes") or 180) * 60

    def _searcher_running(self, session_id: int) -> bool:
        row = self.db.query_one(
            "SELECT COUNT(*) AS c FROM workers WHERE session_id = ? AND role = 'searcher' "
            "AND status IN ('starting', 'running', 'idle')",
            (session_id,),
        )
        return bool(row and row["c"] > 0)

    def _other_workers_running(self, session_id: int, exclude_role: str) -> bool:
        row = self.db.query_one(
            "SELECT COUNT(*) AS c FROM workers WHERE session_id = ? AND role != ? "
            "AND status IN ('starting', 'running', 'idle')",
            (session_id, exclude_role),
        )
        return bool(row and row["c"] > 0)

    # ------------------------------------------------------------------ searcher
    def _run_searcher(self, session_id: int, ctx: ContextManager, hb: WorkerHeartbeat) -> None:
        svc = self.services
        session = self.db.get_session(session_id) or {}
        niche = self.db.get_niche(session["niche_id"]) or {}
        deadline = self._deadline(session)
        target = int(session.get("target_leads") or self.settings.target_leads)
        cursor = dict(ctx.state.get("cursor") or {})
        attempted: set[int] = set()
        ctx.set_task(
            f"Найди и обработай экспертов в нише «{niche.get('name', '')}». "
            "Для каждого кандидата: валидация → обогащение → бизнес-анализ."
        )

        def processed_found() -> int:
            # Leads that have been validated + enriched + analyzed (not raw candidates).
            counts = self.db.count_leads_by_status(session_id=session_id)
            return sum(v for k, v in counts.items() if k not in {"new", "unusable"})

        while not hb.stopped and time.time() < deadline:
            # 1) Process one unprocessed lead from this session.
            new_rows = self.db.query(
                "SELECT id FROM leads WHERE session_id = ? AND status = 'new' ORDER BY id ASC",
                (session_id,),
            )
            next_id = next((r["id"] for r in new_rows if r["id"] not in attempted), None)
            if next_id is not None:
                attempted.add(next_id)
                ctx.set_task(
                    f"Обработай лида #{next_id}: обогати карточку из публичных источников и проведи бизнес-анализ. "
                    "Не выдумывай факты, отделяй гипотезы."
                )
                ctx.update_state(last_action=f"Обогащение и анализ лида #{next_id}")
                hb.beat(force=True)
                try:
                    updated = svc.pipeline.process_new_lead(next_id, ctx)
                    hb.stats["actions"] = hb.stats.get("actions", 0) + 1
                    if updated and updated.get("status") == "analyzed":
                        hb.stats["analyzed"] = hb.stats.get("analyzed", 0) + 1
                    hb.beat(force=True)
                except Exception as exc:  # noqa: BLE001
                    hb.stats["errors"] = hb.stats.get("errors", 0) + 1
                    self.db.update_lead(next_id, last_error=f"Обработка не удалась: {str(exc)[:250]}")
                    self.db.log(
                        session_id, next_id, "lead_processing_error",
                        f"Не удалось обработать лида #{next_id}: {str(exc)[:250]}", level="warn",
                    )
                    hb.beat(force=True)
                # Subtask finished → checkpoint + clean context for the next step.
                try:
                    ctx.complete_subtask("Продолжи с следующего лида или найди новых кандидатов; не создавай дублей.")
                except Exception as exc:  # noqa: BLE001
                    self.db.log(session_id, next_id, "checkpoint_error", f"Ошибка чекпоинта: {str(exc)[:200]}", level="warn")
                continue

            if processed_found() >= target:
                self.db.log(session_id, None, "target_reached", f"Цель по лидам достигнута: {target}")
                break
            if time.time() >= deadline:
                break
            # 2) Discover a new batch of candidates.
            ctx.set_task(
                f"Найди новых экспертов в нише «{niche.get('name', '')}». Используй источники по очереди, "
                "проверяй каналы через публичные HTTP-страницы и не создавай дублей."
            )
            ctx.update_state(last_action="Поиск новых кандидатов", cursor=cursor)
            hb.beat(force=True)
            try:
                created, exhausted = svc.search_service.discover_batch(
                    niche_id=session["niche_id"], session_id=session_id,
                    limit=min(5, max(1, target - processed_found())),
                    cursor=cursor, stop_event=hb.stop_event, ctx=ctx,
                )
            except Exception as exc:  # noqa: BLE001
                hb.stats["errors"] = hb.stats.get("errors", 0) + 1
                self.db.log(session_id, None, "discovery_error", f"Ошибка поиска: {str(exc)[:250]}", level="warn")
                hb.beat(force=True)
                if hb.sleep(3):
                    break
                continue
            hb.stats["found"] = hb.stats.get("found", 0) + len(created)
            hb.stats["actions"] = hb.stats.get("actions", 0) + 1
            ctx.update_state(cursor=cursor, last_action=f"Найдено новых кандидатов: {len(created)}")
            hb.beat(force=True)
            if created:
                try:
                    ctx.complete_subtask("Обработай найденных кандидатов по одному: обогащение → анализ.")
                except Exception as exc:  # noqa: BLE001
                    self.db.log(session_id, None, "checkpoint_error", f"Ошибка чекпоинта: {str(exc)[:200]}", level="warn")
                continue
            if exhausted:
                self.db.log(
                    session_id, None, "sources_exhausted",
                    f"Источники по нише «{niche.get('name', '')}» обработаны. Обработано лидов: {processed_found()}.",
                )
                break
            if hb.sleep(0.5):
                break
        self.db.log(session_id, None, "searcher_done", "Воркер поиска завершил работу")

    # ------------------------------------------------------------------ outreach
    def _run_outreach(self, session_id: int, ctx: ContextManager, hb: WorkerHeartbeat) -> None:
        svc = self.services
        session = self.db.get_session(session_id) or {}
        niche_id = session["niche_id"]
        deadline = self._deadline(session)
        prepared_attempted: set[int] = set()
        no_tg_logged = False
        dry_run_logged = False
        ctx.set_task("Подготовь персонализированные сообщения для проанализированных лидов и отправь готовые в Telegram.")

        while not hb.stopped and time.time() < deadline:
            connected = bool(svc.runtime.connected_accounts())
            # 0) Due follow-ups have priority over new first touches (first in queue).
            try:
                with self._followup_lock:
                    fres = svc.outreach.process_due_followups(now=time.time(), limit=20)
                if fres.get("followups_sent"):
                    hb.stats["followups_sent"] = hb.stats.get("followups_sent", 0) + int(fres["followups_sent"])
                    hb.stats["actions"] = hb.stats.get("actions", 0) + 1
                    hb.beat(force=True)
                    continue
                if float(fres.get("wait_seconds") or 0) > 0:
                    hb.beat(force=True)
                    if hb.sleep(min(max(float(fres["wait_seconds"]), 1.0), 20.0)):
                        break
                    continue
            except Exception as exc:  # noqa: BLE001
                self.db.log(session_id, None, "followup_priority_error", f"Ошибка приоритетной обработки follow-up: {str(exc)[:200]}", level="warn")
            # 1) Prepare first messages for analyzed leads of this niche.
            rows = self.db.query(
                "SELECT id FROM leads WHERE niche_id = ? AND status = 'analyzed' ORDER BY id ASC",
                (niche_id,),
            )
            next_prep = next((r["id"] for r in rows if r["id"] not in prepared_attempted), None)
            if next_prep is not None:
                prepared_attempted.add(next_prep)
                ctx.set_task(
                    f"Подготовь первое персонализированное сообщение для лида #{next_prep} "
                    "(500–1100 символов, только подтверждённые факты, живой тон без нейрослопа)."
                )
                ctx.update_state(last_action=f"Подготовка сообщения для лида #{next_prep}")
                hb.beat(force=True)
                try:
                    svc.message_service.generate_first_message(next_prep, ctx)
                    hb.stats["prepared"] = hb.stats.get("prepared", 0) + 1
                    hb.stats["actions"] = hb.stats.get("actions", 0) + 1
                    hb.beat(force=True)
                except Exception as exc:  # noqa: BLE001
                    hb.stats["errors"] = hb.stats.get("errors", 0) + 1
                    self.db.update_lead(next_prep, last_error=f"Подготовка сообщения: {str(exc)[:250]}")
                    self.db.log(
                        session_id, next_prep, "message_error",
                        f"Не удалось подготовить сообщение для лида #{next_prep}: {str(exc)[:250]}", level="warn",
                    )
                    hb.beat(force=True)
                try:
                    ctx.complete_subtask("Подготовь сообщение для следующего лида и сразу отправь его; не создавай дублей.")
                except Exception as exc:  # noqa: BLE001
                    self.db.log(session_id, None, "checkpoint_error", f"Ошибка чекпоинта: {str(exc)[:200]}", level="warn")

                # Prepare → send immediately: once a message is ready and Telegram is
                # connected, send it right away without waiting for a separate "send" run.
                fresh = self.db.get_lead(next_prep)
                if (
                    connected
                    and fresh is not None
                    and fresh.get("status") == "message_ready"
                    and fresh.get("contact_type") == "telegram"
                ):
                    ctx.update_state(last_action=f"Автоотправка первого касания (лид #{next_prep})")
                    hb.beat(force=True)
                    result = svc.outreach.send_first_touch(next_prep)
                    status = result.get("status")
                    if status == "sent":
                        hb.stats["sent"] = hb.stats.get("sent", 0) + 1
                        hb.stats["actions"] = hb.stats.get("actions", 0) + 1
                        hb.beat(force=True)
                    elif status in {"wait", "floodwait"}:
                        wait_s = float(result.get("wait_seconds") or 2.0)
                        hb.beat(force=True)
                        if hb.sleep(min(max(wait_s, 1.0), 20.0)):
                            break
                    elif status in {"account_error", "error"}:
                        hb.stats["errors"] = hb.stats.get("errors", 0) + 1
                        hb.beat(force=True)
                    elif status == "recipient_error":
                        hb.stats["actions"] = hb.stats.get("actions", 0) + 1
                        hb.beat(force=True)
                    elif status == "dry_run":
                        if not dry_run_logged:
                            self.db.log(
                                session_id, None, "dry_run",
                                "DRY_RUN включён: реальная отправка в Telegram не выполняется.", level="warn",
                            )
                            dry_run_logged = True
                        if hb.sleep(1.0):
                            break
                continue

            # 2) Send ready messages.
            ready = self.db.query_one(
                "SELECT id FROM leads WHERE niche_id = ? AND status = 'message_ready' "
                "AND contact_type = 'telegram' ORDER BY id ASC LIMIT 1",
                (niche_id,),
            )
            if ready is not None:
                if not connected:
                    if not no_tg_logged:
                        self.db.log(
                            session_id, None, "telegram_not_connected",
                            "Telegram-аккаунт не подключён: сообщения подготовлены и ждут отправки. "
                            "Подключите аккаунт во вкладке Telegram и нажмите «Только рассылка».",
                            level="warn",
                        )
                        no_tg_logged = True
                    if self._searcher_running(session_id):
                        if hb.sleep(2.0):
                            break
                        continue
                    break
                no_tg_logged = False
                ctx.update_state(last_action=f"Отправка первого касания (лид #{ready['id']})")
                hb.beat(force=True)
                result = svc.outreach.send_first_touch(ready["id"])
                status = result.get("status")
                if status == "sent":
                    hb.stats["sent"] = hb.stats.get("sent", 0) + 1
                    hb.stats["actions"] = hb.stats.get("actions", 0) + 1
                    hb.beat(force=True)
                    continue
                if status == "dry_run":
                    if not dry_run_logged:
                        self.db.log(
                            session_id, None, "dry_run",
                            "DRY_RUN включён: реальная отправка в Telegram не выполняется.", level="warn",
                        )
                        dry_run_logged = True
                    if self._searcher_running(session_id):
                        if hb.sleep(2.0):
                            break
                        continue
                    break
                if status in {"wait", "floodwait"}:
                    wait_s = float(result.get("wait_seconds") or 2.0)
                    reason = result.get("reason") or result.get("action") or status
                    ctx.update_state(last_action=f"Ожидание отправки: {reason} ({wait_s:.0f}с)")
                    hb.beat(force=True)
                    if hb.sleep(min(max(wait_s, 1.0), 20.0)):
                        break
                    continue
                if status == "account_error":
                    hb.stats["errors"] = hb.stats.get("errors", 0) + 1
                    hb.beat(force=True)
                    if not svc.runtime.connected_accounts():
                        break
                    if hb.sleep(2.0):
                        break
                    continue
                if status == "error":
                    hb.stats["errors"] = hb.stats.get("errors", 0) + 1
                    hb.beat(force=True)
                    if hb.sleep(5.0):
                        break
                    continue
                if status == "recipient_error":
                    hb.stats["actions"] = hb.stats.get("actions", 0) + 1
                    hb.beat(force=True)
                    continue
                # skipped (e.g. non-telegram) — avoid tight loop
                hb.beat()
                if hb.sleep(0.5):
                    break
                continue

            # 3) Nothing to prepare or send right now.
            if self._searcher_running(session_id):
                hb.beat()
                if hb.sleep(2.0):
                    break
                continue
            break
        self.db.log(session_id, None, "outreach_done", "Воркер рассылки завершил работу")

    # ------------------------------------------------------------------ listener
    def _run_listener(self, session_id: int, ctx: ContextManager, hb: WorkerHeartbeat) -> None:
        svc = self.services
        session = self.db.get_session(session_id) or {}
        deadline = self._deadline(session)
        ctx.set_task("Отслеживай ответы и отправляй запланированные повторные касания (24–48ч), соблюдая лимиты.")
        while not hb.stopped and time.time() < deadline:
            try:
                with self._followup_lock:
                    res = svc.outreach.process_due_followups(
                        svc.message_service, ctx=ctx, now=time.time(), stop_event=hb.stop_event, limit=10
                    )
                if res.get("followups_sent"):
                    hb.stats["followups_sent"] = hb.stats.get("followups_sent", 0) + res["followups_sent"]
                    hb.stats["actions"] = hb.stats.get("actions", 0) + 1
                if res.get("dead_marked"):
                    hb.stats["dead_marked"] = hb.stats.get("dead_marked", 0) + res["dead_marked"]
                hb.beat(force=True)
                if res.get("followups_sent") or res.get("dead_marked"):
                    try:
                        ctx.complete_subtask("Продолжай отслеживать ответы и повторные касания.")
                    except Exception as exc:  # noqa: BLE001
                        self.db.log(session_id, None, "checkpoint_error", f"Ошибка чекпоинта: {str(exc)[:200]}", level="warn")
            except Exception as exc:  # noqa: BLE001
                hb.stats["errors"] = hb.stats.get("errors", 0) + 1
                self.db.log(session_id, None, "listener_worker_error", f"Ошибка обработки follow-up: {str(exc)[:200]}", level="warn")
                hb.beat(force=True)
            if not self._other_workers_running(session_id, exclude_role="listener"):
                # One last pass already done above; finish the session.
                break
            wait_s = float(res.get("wait_seconds") or 0) if "res" in locals() else 0.0
            if wait_s > 0:
                if hb.sleep(min(wait_s, 5.0)):
                    break
            elif hb.sleep(min(5.0, max(0.5, float(getattr(self.settings, "scheduler_interval", 5.0)) / 4))):
                break
        self.db.log(session_id, None, "listener_done", "Воркер ответов и повторных касаний завершил работу")

    # ------------------------------------------------------------------ read API
    def get_session_detail(self, session_id: int) -> dict[str, Any] | None:
        session = self.db.get_session(session_id)
        if not session:
            return None
        session["workers"] = self.db.list_workers(session_id)
        session["checkpoints"] = self.db.list_context_checkpoints(session_id, limit=10)
        return session

    def active_sessions(self) -> list[dict[str, Any]]:
        """All sessions that are running right now.

        Source of truth is the in-memory registry of live threads: even if the
        DB row was flipped to stopped/completed by an external instance, a live
        worker must stay visible in the UI and remain stoppable.
        """
        with self._lock:
            live_ids = {
                sid for sid, state in self._sessions.items()
                if any(t.is_alive() for t in state.get("threads", []))
            }
        db_sessions = {s["id"]: s for s in self.db.list_sessions(active_only=True, limit=100)}
        for sid in sorted(live_ids):
            if sid in db_sessions:
                continue
            s = self.db.get_session(sid)
            if not s:
                continue
            if s.get("status") not in {"running", "stopping"}:
                self.db.update_session(sid, status="running", ended_at=None, error=None, stop_requested=0)
                self.db.log(
                    sid, None, "session_recovered",
                    f"Сессия #{sid} снова отображается как активная: её воркеры продолжают работать",
                    level="warn",
                )
                s = self.db.get_session(sid) or s
            db_sessions[sid] = s
        out: list[dict[str, Any]] = []
        for sid in sorted(db_sessions.keys(), reverse=True):
            detail = self.get_session_detail(sid)
            if detail:
                out.append(detail)
        return out
