"""LLM context management with mandatory checkpoints.

The agent's memory is the session checkpoint on disk + SQLite, not the chat
history. Context is rebuilt from three parts on every reset:
  1. system instructions re-read from prompt files;
  2. short progress summary from the session state;
  3. the current task.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

from .db import now_iso, to_iso, utcnow
from .llm import LLMResponse, estimate_messages_tokens, estimate_tokens
from .models import STATUS_LABELS

ROLE_PROMPT_FILES: dict[str, list[str]] = {
    "searcher": ["analyst.md"],
    "outreach": ["copywriter.md", "style.md", "examples.md"],
    "listener": ["followup.md", "style.md"],
    "analyst": ["analyst.md"],
    "copywriter": ["copywriter.md", "style.md", "examples.md"],
}


class ContextCheckpointError(RuntimeError):
    """Raised when a checkpoint cannot be saved — reset must be aborted."""


class ContextManager:
    def __init__(
        self,
        db,
        settings,
        session_id: int,
        role: str,
        llm,
        *,
        prompts_dir: str | Path | None = None,
        sessions_dir: str | Path | None = None,
        token_limit: int | None = None,
    ):
        self.db = db
        self.settings = settings
        self.session_id = session_id
        self.role = role
        self.llm = llm
        self.prompts_dir = Path(prompts_dir or settings.prompts_dir)
        self.sessions_dir = Path(sessions_dir or settings.sessions_dir)
        self.token_limit = int(token_limit or settings.token_limit)
        self.history: list[dict[str, str]] = []
        self.tokens_used = 0  # tokens in the current context since last reset
        self.total_tokens = 0  # cumulative across resets for this context
        self.resets = 0
        self.consecutive_errors = 0
        self.lock = threading.RLock()
        self.state: dict[str, Any] = {
            "current_task": "",
            "cursor": {},
            "last_action": "",
            "errors": [],
        }
        self.last_checkpoint: dict[str, Any] | None = None

    # ------------------------------------------------------------- instructions
    def load_instructions(self) -> str:
        """Read system instructions from disk every time (never cached)."""
        files = ["system.md", *ROLE_PROMPT_FILES.get(self.role, [])]
        parts: list[str] = []
        for name in files:
            path = self.prompts_dir / name
            if not path.exists():
                raise FileNotFoundError(f"Файл инструкций не найден: {path}")
            parts.append(path.read_text(encoding="utf-8").strip())
        if self.role in {"outreach", "listener", "copywriter"}:
            examples_path = Path(getattr(self.settings, "style_examples_path", ""))
            if str(examples_path) and examples_path.exists():
                try:
                    examples = examples_path.read_text(encoding="utf-8").strip()
                except OSError:
                    examples = ""
                if examples:
                    parts.append(
                        "Примеры реальных переписок владельца (используй только как ориентир по тону и манере, "
                        "не копируй дословно и не переноси из них факты):\n" + examples[:8000]
                    )
        return "\n\n---\n\n".join(parts)

    # ------------------------------------------------------------- summary
    def progress_summary(self) -> str:
        """Deterministic short progress summary built from the DB + worker state."""
        session = self.db.get_session(self.session_id) or {}
        niche = self.db.get_niche(session.get("niche_id")) if session.get("niche_id") else None
        counts = self.db.count_leads_by_status(session_id=self.session_id)
        total = sum(counts.values())
        parts = [
            f"Сессия #{self.session_id} | ниша: {niche['name'] if niche else '—'} | режим: {session.get('mode', '—')} | "
            f"статус: {session.get('status', '—')}",
            f"Лидов в сессии: {total} из цели {session.get('target_leads', '—')}. "
            + (
                "По статусам: " + ", ".join(f"{STATUS_LABELS.get(k, k)}: {v}" for k, v in sorted(counts.items()))
                if counts
                else "По статусам: пока нет лидов"
            ),
            f"Токенов в контексте: {self.tokens_used} / {self.token_limit}; всего израсходовано: {self.total_tokens}; "
            f"сбросов контекста: {self.resets}",
        ]
        if self.state.get("last_action"):
            parts.append(f"Последнее действие: {self.state['last_action']}")
        if self.state.get("cursor"):
            parts.append("Курсор источников: " + json.dumps(self.state["cursor"], ensure_ascii=False))
        if self.state.get("current_task"):
            parts.append(f"Текущая задача: {self.state['current_task']}")
        errors = self.state.get("errors") or []
        if errors:
            parts.append(
                "Последние ошибки: "
                + "; ".join(f"{e.get('at', '')}: {e.get('error', '')}" for e in errors[-3:])
            )
        parts.append(
            "Правило: не создавай дублей — перед добавлением лида проверяй username/ссылку в базе; "
            "продолжай с текущего места, вся база лидов в контекст не загружается."
        )
        return "\n".join(parts)

    # ------------------------------------------------------------- checkpoint
    def checkpoint_path(self) -> Path:
        return self.sessions_dir / f"session_{self.session_id}" / f"context_{self.role}.json"

    def checkpoint(self, reason: str) -> dict[str, Any]:
        """Persist state to disk and DB. Raises ContextCheckpointError on failure."""
        with self.lock:
            summary = self.progress_summary()
            data = {
                "session_id": self.session_id,
                "role": self.role,
                "reason": reason,
                "created_at": now_iso(),
                "tokens_used": self.tokens_used,
                "total_tokens": self.total_tokens,
                "resets": self.resets,
                "state": self.state,
                "summary": summary,
            }
            path = self.checkpoint_path()
            tmp_path = path.with_suffix(".tmp")
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                os.replace(tmp_path, path)
            except OSError as exc:
                raise ContextCheckpointError(f"Не удалось сохранить чекпоинт контекста: {exc}") from exc
            try:
                self.db.add_context_checkpoint(
                    self.session_id, self.role, reason, self.tokens_used, summary, data
                )
                # tokens_used in the session is an aggregate across all workers,
                # so it is incremented atomically elsewhere and never overwritten here.
                self.db.update_session(
                    self.session_id,
                    checkpoint=data,
                    summary=summary,
                )
            except Exception as exc:  # noqa: BLE001 - DB failure also aborts reset
                raise ContextCheckpointError(f"Не удалось записать чекпоинт в БД: {exc}") from exc
            self.last_checkpoint = data
            return data

    # ------------------------------------------------------------- build/reset
    def _build_history(
        self,
        task: str,
        *,
        instructions: str | None = None,
        summary: str | None = None,
        checkpoint_analysis: str = "",
    ) -> None:
        if instructions is None:
            instructions = self.load_instructions()  # re-read from files
        if summary is None:
            summary = self.progress_summary()
        self.state["current_task"] = task
        self.history = [
            {"role": "system", "content": instructions},
            {"role": "system", "content": "Краткая сводка прогресса (из файла сессии):\n" + summary},
        ]
        if checkpoint_analysis:
            self.history.append(
                {
                    "role": "system",
                    "content": "Анализ чекпоинта после достижения лимита контекста "
                               "(инструкции перечитаны заново, продолжай с этого места без дублей):\n"
                               + checkpoint_analysis,
                }
            )
        self.history.append({"role": "user", "content": f"Текущая задача: {task}"})

    def _analyze_checkpoint(
        self,
        checkpoint_data: dict[str, Any],
        instructions: str,
        summary: str,
        next_task: str,
    ) -> str:
        """LLM review of the saved checkpoint with freshly re-read instructions.

        Called when the context token limit is reached. If the LLM is unavailable
        or fails, a deterministic checkpoint analysis is returned instead so the
        reset can always complete.
        """
        state = dict(checkpoint_data.get("state") or {})
        state.pop("checkpoint_analysis", None)
        payload = {
            "reason": checkpoint_data.get("reason"),
            "role": self.role,
            "tokens_before_reset": checkpoint_data.get("tokens_used"),
            "limit": self.token_limit,
            "session_summary": summary,
            "worker_state": state,
            "next_task": next_task,
        }
        prompt = (
            "Достигнут лимит контекста (500 000 токенов). Перед сбросом контекста проанализируй "
            "сохранённый чекпоинт сессии и кратко зафиксируй план продолжения. Опирайся только на чекпоинт, "
            "не выдумывай данные. Верни обычный текст (не JSON), до 1200 символов, по пунктам:\n"
            "1) что уже сделано;\n2) что осталось / что в работе;\n3) следующий конкретный шаг;\n"
            "4) важные ограничения и ошибки;\n5) что нельзя дублировать.\n\n"
            "ЧЕКПОИНТ:\n" + json.dumps(payload, ensure_ascii=False)[:8000]
        )
        messages = [
            {"role": "system", "content": instructions},
            {"role": "user", "content": prompt},
        ]
        try:
            resp = self.llm.chat(messages, temperature=0.2, max_tokens=900, json_mode=False)
            text = (getattr(resp, "content", "") or "").strip()
            if not text:
                raise ValueError("пустой ответ LLM")
            used = int(
                getattr(resp, "total_tokens", 0)
                or (estimate_messages_tokens(messages) + estimate_tokens(text))
            )
            self.tokens_used += used
            self.total_tokens += used
            self.db.add_session_tokens(self.session_id, used)
            return text[:2500]
        except Exception as exc:  # noqa: BLE001 - analysis must never block the reset
            errors = state.get("errors") or []
            last_err = ""
            if errors:
                last_err = f" Последняя ошибка: {str(errors[-1].get('error', ''))[:200]}."
            return (
                f"Анализ чекпоинта без LLM ({type(exc).__name__}: {str(exc)[:160]}). "
                f"Сводка прогресса: {summary}. Следующая задача: {next_task}.{last_err} "
                "Продолжай с текущего места, не создавай дублей."
            )[:2500]

    def reset(self, reason: str, task: str | None = None, *, analyze_checkpoint: bool | None = None) -> dict[str, Any]:
        """Checkpoint → clear history → (on token limit: re-read instructions + analyze
        checkpoint) → rebuild context from instructions + summary + analysis + task."""
        with self.lock:
            next_task = task or self.state.get("current_task") or "Продолжи работу с текущего места без дублей."
            tokens_before = self.tokens_used
            data = self.checkpoint(reason)  # mandatory BEFORE clearing; may raise
            self.history = []
            self.tokens_used = 0
            self.consecutive_errors = 0
            session = self.db.get_session(self.session_id) or {}
            self.resets = int(session.get("resets_count") or 0) + 1
            self.state["last_reset_reason"] = reason
            self.state["last_reset_at"] = now_iso()

            # Re-read instructions from disk AFTER the checkpoint is safely saved.
            instructions = self.load_instructions()
            summary = self.progress_summary()

            do_analyze = (reason == "token_limit") if analyze_checkpoint is None else analyze_checkpoint
            analysis_text = ""
            if do_analyze:
                analysis_text = self._analyze_checkpoint(data, instructions, summary, next_task)
                self.state["checkpoint_analysis"] = analysis_text
                self.state["checkpoint_analysis_at"] = now_iso()
                data["checkpoint_analysis"] = analysis_text
                # Persist the analysis next to the checkpoint (best effort).
                try:
                    path = self.checkpoint_path()
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                    os.replace(tmp, path)
                    self.db.update_session(self.session_id, checkpoint=data, summary=summary)
                except OSError:
                    pass

            self._build_history(
                next_task,
                instructions=instructions,
                summary=summary,
                checkpoint_analysis=analysis_text,
            )
            self.db.update_session(self.session_id, resets_count=self.resets)
            if analysis_text:
                msg = (
                    f"Контекст ({self.role}) сброшен: {reason}. Чекпоинт сохранён, инструкции перечитаны, "
                    f"чекпоинт проанализирован, контекст пересобран (сводка + анализ + задача)."
                )
            else:
                msg = (
                    f"Контекст ({self.role}) сброшен: {reason}. Чекпоинт сохранён, инструкции перечитаны, "
                    f"сводка прогресса пересобрана."
                )
            self.db.log(
                self.session_id,
                None,
                "context_reset",
                msg,
                data={
                    "role": self.role,
                    "reason": reason,
                    "tokens_before": tokens_before,
                    "resets": self.resets,
                    "checkpoint_analyzed": bool(analysis_text),
                    "checkpoint_analysis": analysis_text[:800],
                },
            )
            return data

    def complete_subtask(self, next_task: str) -> None:
        """Subtask finished — checkpoint and start the next one with a clean context."""
        self.reset("subtask_complete", next_task)

    def note_contradiction(self, detail: str = "") -> None:
        """Loop / contradictory data detected — reset and re-read instructions."""
        if detail:
            self.state.setdefault("errors", []).append({"at": now_iso(), "error": detail[:300]})
            self.state["errors"] = self.state["errors"][-10:]
        self.reset("contradiction", self.state.get("current_task"))

    def reset_manual(self, next_task: str | None = None) -> dict[str, Any]:
        return self.reset("manual", next_task)

    # ------------------------------------------------------------- LLM calls
    def should_reset(self, incoming_tokens: int = 0) -> bool:
        return (self.tokens_used + incoming_tokens) >= self.token_limit

    def ask(
        self,
        task: str,
        *,
        temperature: float = 0.3,
        max_tokens: int | None = None,
        json_mode: bool = False,
        system_extra: str = "",
    ) -> LLMResponse:
        """Run one LLM call with context threshold enforcement and loop recovery."""
        with self.lock:
            if not self.history:
                self._build_history(task)
            else:
                incoming = estimate_messages_tokens(self.history) + estimate_tokens(task)
                if self.tokens_used >= self.token_limit or self.should_reset(incoming):
                    self.reset("token_limit", task)
            self.state["current_task"] = task
            loop_retried = False
            while True:
                messages = list(self.history)
                if system_extra:
                    messages.append({"role": "system", "content": system_extra})
                messages.append({"role": "user", "content": task})
                try:
                    resp = self.llm.chat(
                        messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        json_mode=json_mode,
                    )
                    break
                except Exception as exc:  # noqa: BLE001
                    self.consecutive_errors += 1
                    self.state.setdefault("errors", []).append(
                        {"at": now_iso(), "error": str(exc)[:300], "task": task[:120]}
                    )
                    self.state["errors"] = self.state["errors"][-10:]
                    if self.consecutive_errors >= 3 and not loop_retried:
                        # Loop detected: checkpoint, reset, re-read instructions, retry once.
                        self.reset("loop_detected", task)
                        loop_retried = True
                        continue
                    raise
            self.consecutive_errors = 0
            used = int(
                getattr(resp, "total_tokens", 0)
                or (estimate_messages_tokens(messages) + estimate_tokens(resp.content))
            )
            self.tokens_used += used
            self.total_tokens += used
            self.history.append({"role": "user", "content": task})
            self.history.append({"role": "assistant", "content": resp.content})
            # Aggregate across all worker contexts of the session (atomic increment).
            self.db.add_session_tokens(self.session_id, used)
            if self.tokens_used >= self.token_limit:
                # Threshold reached: checkpoint and clear immediately.
                self.reset("token_limit", task)
            return resp

    def set_task(self, task: str) -> None:
        with self.lock:
            self.state["current_task"] = task

    def update_state(self, **kwargs: Any) -> None:
        with self.lock:
            self.state.update(kwargs)
