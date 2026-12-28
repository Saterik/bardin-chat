"""Lead pipeline: enrichment → analysis → message; sending; replies; follow-ups."""

from __future__ import annotations

import random
import time
from datetime import datetime, timezone
from typing import Any, Callable

from .db import normalize_username, to_iso
from .enrichment import extract_prices, extract_urls, is_non_expert_organization
from .messaging import (
    MessageService,
    fallback_followup_message,
    validate_followup_message,
)
from .models import (
    DIALOGUE_STATUSES,
    REPLYABLE_STATUSES,
    STATUS_DEAD,
    STATUS_FIRST_TOUCH,
    STATUS_FOLLOW_UP,
    STATUS_MESSAGE_READY,
    STATUS_REJECTED,
    STATUS_REPLIED,
    STATUS_UNUSABLE,
    is_refusal,
)
from .ratelimit import SendGate
from .sources.tme import tme_username_from_url
from .telegram_runtime import (
    TelegramAccountError,
    TelegramFloodWait,
    TelegramNotConfigured,
    TelegramRecipientError,
    TelegramTransientError,
)


def _dt(now: float) -> datetime:
    return datetime.fromtimestamp(now, tz=timezone.utc)


def _iso(now: float) -> str:
    return to_iso(_dt(now)) or ""


class LeadPipeline:
    def __init__(self, db, settings, enricher, analysis_service, message_service, outreach):
        self.db = db
        self.settings = settings
        self.enricher = enricher
        self.analysis_service = analysis_service
        self.message_service = message_service
        self.outreach = outreach

    def process_new_lead(self, lead_id: int, ctx) -> dict[str, Any]:
        """Enrich + analyze one lead. The caller handles context resets per subtask."""
        lead = self.enricher.enrich(lead_id)
        if not lead or lead.get("contact_type") == "none":
            return lead or self.db.get_lead(lead_id)
        if is_non_expert_organization(lead):
            updated = self.db.update_lead(
                lead_id, status=STATUS_UNUSABLE,
                last_error="Банк/организация, а не персональный эксперт — пропущен",
            )
            self.db.log(
                lead.get("session_id"), lead_id, "non_expert_filtered",
                f"Лид «{lead.get('name') or lead_id}» пропущен: банк/организация, не эксперт",
                level="warn",
            )
            return updated or lead
        return self.analysis_service.analyze_lead(lead_id, ctx)


class OutreachService:
    def __init__(
        self,
        db,
        settings,
        runtime,
        gate: SendGate | None = None,
        *,
        rng: random.Random | None = None,
        clock: Callable[[], float] = time.time,
    ):
        self.db = db
        self.settings = settings
        self.runtime = runtime
        self.gate = gate or SendGate(db, settings, rng=rng, clock=clock)
        self.rng = rng or self.gate.rng
        self.clock = clock

    # ------------------------------------------------------------------ incoming
    def process_incoming(
        self,
        account_name: str,
        username: str | None,
        user_id: int | None,
        text: str,
        tg_message_id: int | None = None,
    ) -> dict[str, Any] | None:
        lead = None
        if username:
            lead = self.db.find_lead_by_tg_username(username)
        if lead is None and user_id is not None:
            lead = self.db.find_lead_by_tg_user_id(user_id)
        if lead is None:
            self.db.log(
                None, None, "incoming_unknown",
                f"Входящее от неизвестного контакта @{username or user_id}: {text[:120]}",
            )
            return None
        lead_id = lead["id"]
        now = self.clock()
        self.db.add_message(
            lead_id, "in", "reply", text, session_id=lead.get("session_id"), status="received",
            account=account_name, tg_message_id=tg_message_id, sent_at=_iso(now),
        )
        updates: dict[str, Any] = {}
        if user_id is not None and not lead.get("tg_user_id"):
            updates["tg_user_id"] = user_id
        if not lead.get("replied_at"):
            updates["replied_at"] = _iso(now)

        if is_refusal(text):
            updates.update({"status": STATUS_REJECTED, "followup_due_at": None})
            self.db.update_lead(lead_id, **updates)
            self.db.log(
                lead.get("session_id"), lead_id, "reply_refusal",
                f"Получен отказ от {lead.get('name') or username}: дальнейшие обращения прекращены",
                level="warn", data={"text": text[:300]},
            )
        elif lead.get("status") in REPLYABLE_STATUSES or lead.get("status") in {
            STATUS_MESSAGE_READY, "analyzed", "new"
        }:
            updates.update({"status": STATUS_REPLIED, "followup_due_at": None, "last_error": None})
            self.db.update_lead(lead_id, **updates)
            self.db.log(
                lead.get("session_id"), lead_id, "reply_received",
                f"Получен ответ от {lead.get('name') or username} — статус «Получен ответ», follow-up отменён",
                level="success", data={"text": text[:300]},
            )
        else:
            self.db.update_lead(lead_id, **updates)
            self.db.log(
                lead.get("session_id"), lead_id, "reply_received",
                f"Новое входящее от {lead.get('name') or username} (статус: {lead.get('status')})",
                data={"text": text[:300]},
            )
        return self.db.get_lead(lead_id)

    # ------------------------------------------------------------------ accounts
    def _connected_names(self) -> set[str]:
        if self.runtime is None:
            return set()
        try:
            return set(self.runtime.connected_accounts())
        except Exception:  # noqa: BLE001
            return set()

    def choose_account(self, kind: str, now: float | None = None) -> tuple[dict[str, Any] | None, float, str]:
        now = self.clock() if now is None else now
        connected = self._connected_names()
        if not connected:
            return None, 0.0, "Telegram-аккаунт не подключён — выполните вход в Telegram"
        accounts = [a for a in self.db.list_accounts() if a["name"] in connected]
        if not accounts:
            return None, 0.0, "Нет подключённых Telegram-аккаунтов"
        allowed: list[tuple[int, str]] = []
        min_wait: float | None = None
        min_reason = ""
        for acc in accounts:
            decision = self.gate.evaluate(acc["name"], kind, now)
            if decision.allowed:
                load = int(acc.get("sent_hour") if kind == "warm" else acc.get("sent_today")) or 0
                allowed.append((load, acc["name"]))
            elif acc.get("status") != "stopped" and decision.wait_seconds > 0:
                if min_wait is None or decision.wait_seconds < min_wait:
                    min_wait = decision.wait_seconds
                    min_reason = decision.reason
        if allowed:
            allowed.sort()
            return self.db.get_account(allowed[0][1]), 0.0, "ok"
        if min_wait is None:
            return None, 0.0, "Все Telegram-аккаунты остановлены после ошибок/ограничений"
        return None, min_wait, min_reason

    # ------------------------------------------------------------------ send first touch
    def send_first_touch(self, lead_id: int, now: float | None = None) -> dict[str, Any]:
        lead = self.db.get_lead(lead_id)
        if not lead:
            return {"status": "skipped", "reason": "лид не найден"}
        if lead.get("status") != STATUS_MESSAGE_READY:
            return {"status": "skipped", "reason": f"статус {lead.get('status')}"}
        if lead.get("contact_type") != "telegram" or not lead.get("contact_url"):
            return {"status": "skipped", "reason": "прямой контакт не Telegram — отправка только вручную"}
        username = tme_username_from_url(lead["contact_url"]) or normalize_username(lead["contact_url"])
        text = (lead.get("message_first") or "").strip()
        if not username or not text:
            return {"status": "skipped", "reason": "нет username или текста сообщения"}
        if self.settings.dry_run:
            self.db.log(
                lead.get("session_id"), lead_id, "dry_run",
                f"DRY_RUN: отправка @{username} пропущена, сообщение осталось готовым", level="warn",
            )
            return {"status": "dry_run", "wait_seconds": 1.0}

        account, wait, reason = self.choose_account("cold", now)
        if account is None:
            return {"status": "wait", "wait_seconds": wait, "reason": reason}

        try:
            result = self.runtime.send_message(account["name"], username, text)
        except TelegramFloodWait as exc:
            outcome = self.gate.on_floodwait(account["name"], exc.seconds, now=self.clock())
            self.db.log(
                lead.get("session_id"), lead_id, "floodwait",
                f"FloodWait {exc.seconds:.0f}с на аккаунте «{account['name']}» — пауза "
                f"{outcome['wait_seconds']:.0f}с (срабатывание №{outcome['count']} за день, действие: {outcome['action']})",
                level="warn",
            )
            return {"status": "floodwait", "wait_seconds": outcome["wait_seconds"], "action": outcome["action"]}
        except TelegramAccountError as exc:
            self.gate.on_account_error(account["name"], str(exc))
            self.db.log(
                lead.get("session_id"), lead_id, "account_stopped",
                f"Аккаунт «{account['name']}» остановлен: {str(exc)[:200]}", level="error",
            )
            return {"status": "account_error", "error": str(exc)}
        except TelegramRecipientError as exc:
            self.db.update_lead(lead_id, status=STATUS_UNUSABLE, last_error=str(exc)[:300])
            self.db.log(
                lead.get("session_id"), lead_id, "recipient_error",
                f"Не удалось написать @{username}: {str(exc)[:200]} — лид помечен как непригодный", level="error",
            )
            return {"status": "recipient_error", "error": str(exc)}
        except TelegramNotConfigured as exc:
            return {"status": "wait", "wait_seconds": 5.0, "reason": str(exc)}
        except TelegramTransientError as exc:
            self.db.update_lead(lead_id, last_error=str(exc)[:300])
            self.db.log(
                lead.get("session_id"), lead_id, "send_error",
                f"Временная ошибка отправки @{username}: {str(exc)[:200]}", level="warn",
            )
            return {"status": "error", "error": str(exc)}

        sent_at = self.clock()
        self.gate.on_sent(account["name"], "cold", sent_at)
        followup_hours = self.rng.uniform(self.settings.followup_min_hours, self.settings.followup_max_hours)
        updates: dict[str, Any] = {
            "status": STATUS_FIRST_TOUCH,
            "first_touch_at": _iso(sent_at),
            "followup_due_at": _iso(sent_at + followup_hours * 3600),
            "message_status": "sent",
            "last_error": None,
        }
        if result.get("user_id"):
            updates["tg_user_id"] = result["user_id"]
        self.db.update_lead(lead_id, **updates)
        draft = self.db.query_one(
            "SELECT id FROM messages WHERE lead_id = ? AND kind = 'first' AND direction = 'out' "
            "AND status = 'draft' ORDER BY id DESC LIMIT 1",
            (lead_id,),
        )
        if draft:
            self.db.update_message(
                draft["id"], status="sent", account=account["name"],
                tg_message_id=result.get("message_id"), sent_at=_iso(sent_at), error=None,
            )
        else:
            self.db.add_message(
                lead_id, "out", "first", text, session_id=lead.get("session_id"), status="sent",
                account=account["name"], tg_message_id=result.get("message_id"), sent_at=_iso(sent_at),
            )
        self.db.log(
            lead.get("session_id"), lead_id, "first_touch_sent",
            f"Первое касание отправлено @{username} ({lead.get('name') or '—'}) через аккаунт «{account['name']}». "
            f"Повторное касание запланировано через ~{followup_hours:.0f}ч.",
            level="success", data={"account": account["name"]},
        )
        return {"status": "sent", "account": account["name"]}

    # ------------------------------------------------------------------ send follow-up
    def send_followup(self, lead_id: int, text: str, now: float | None = None) -> dict[str, Any]:
        lead = self.db.get_lead(lead_id)
        if not lead:
            return {"status": "skipped", "reason": "лид не найден"}
        if lead.get("status") != STATUS_FIRST_TOUCH:
            return {"status": "skipped", "reason": f"статус {lead.get('status')}"}
        if lead.get("contact_type") != "telegram" or not lead.get("contact_url"):
            return {"status": "skipped", "reason": "контакт не Telegram"}
        username = tme_username_from_url(lead["contact_url"]) or normalize_username(lead["contact_url"])
        if not username or not (text or "").strip():
            return {"status": "skipped", "reason": "нет username или текста follow-up"}
        if self.settings.dry_run:
            self.db.log(lead.get("session_id"), lead_id, "dry_run", "DRY_RUN: follow-up пропущен", level="warn")
            return {"status": "dry_run", "wait_seconds": 1.0}

        account, wait, reason = self.choose_account("warm", now)
        if account is None:
            return {"status": "wait", "wait_seconds": wait, "reason": reason}
        try:
            result = self.runtime.send_message(account["name"], username, text)
        except TelegramFloodWait as exc:
            outcome = self.gate.on_floodwait(account["name"], exc.seconds, now=self.clock())
            self.db.log(
                lead.get("session_id"), lead_id, "floodwait",
                f"FloodWait {exc.seconds:.0f}с на аккаунте «{account['name']}» (follow-up) — пауза "
                f"{outcome['wait_seconds']:.0f}с (срабатывание №{outcome['count']}, действие: {outcome['action']})",
                level="warn",
            )
            return {"status": "floodwait", "wait_seconds": outcome["wait_seconds"], "action": outcome["action"]}
        except TelegramAccountError as exc:
            self.gate.on_account_error(account["name"], str(exc))
            self.db.log(
                lead.get("session_id"), lead_id, "account_stopped",
                f"Аккаунт «{account['name']}» остановлен: {str(exc)[:200]}", level="error",
            )
            return {"status": "account_error", "error": str(exc)}
        except TelegramRecipientError as exc:
            self.db.update_lead(lead_id, status=STATUS_DEAD, last_error=str(exc)[:300])
            self.db.log(
                lead.get("session_id"), lead_id, "followup_undeliverable",
                f"Follow-up не доставлен @{username}: {str(exc)[:200]} — лид помечен как мёртвый", level="warn",
            )
            return {"status": "recipient_error", "error": str(exc)}
        except TelegramNotConfigured as exc:
            return {"status": "wait", "wait_seconds": 5.0, "reason": str(exc)}
        except TelegramTransientError as exc:
            self.db.log(
                lead.get("session_id"), lead_id, "send_error",
                f"Временная ошибка follow-up @{username}: {str(exc)[:200]}", level="warn",
            )
            return {"status": "error", "error": str(exc)}

        sent_at = self.clock()
        self.gate.on_sent(account["name"], "warm", sent_at)
        self.db.update_lead(
            lead_id,
            status=STATUS_FOLLOW_UP,
            followup_sent_at=_iso(sent_at),
            dead_after=_iso(sent_at + self.settings.dead_after_days * 86400),
            last_error=None,
        )
        self.db.add_message(
            lead_id, "out", "follow_up", text, session_id=lead.get("session_id"), status="sent",
            account=account["name"], tg_message_id=result.get("message_id"), sent_at=_iso(sent_at),
        )
        self.db.log(
            lead.get("session_id"), lead_id, "followup_sent",
            f"Повторное касание отправлено @{username} через аккаунт «{account['name']}»",
            level="success", data={"account": account["name"]},
        )
        return {"status": "sent", "account": account["name"]}

    # ------------------------------------------------------------------ scheduled work
    def process_due_followups(
        self,
        message_service: MessageService | None = None,
        ctx=None,
        *,
        now: float | None = None,
        stop_event=None,
        limit: int = 20,
    ) -> dict[str, Any]:
        """Send due follow-ups (24–48h) and mark dead leads after the silence window."""
        now = self.clock() if now is None else now
        now_dt = _dt(now)
        dead_marked = 0
        for lead in self.db.leads_due_dead(now_dt):
            self.db.update_lead(lead["id"], status=STATUS_DEAD)
            self.db.log(
                lead.get("session_id"), lead["id"], "lead_dead",
                f"Лид «{lead.get('name') or lead['id']}» помечен как мёртвый: нет ответа после follow-up",
                level="warn",
            )
            dead_marked += 1

        due = self.db.leads_due_followup(now_dt, limit=limit)
        sent = 0
        last_wait = 0.0
        for lead in due:
            if stop_event is not None and stop_event.is_set():
                break
            if lead.get("contact_type") != "telegram":
                continue
            text = (lead.get("message_followup") or "").strip()
            ok, _ = validate_followup_message(text, lead) if text else (False, "")
            if not ok:
                try:
                    if message_service is not None and ctx is not None:
                        text = message_service.generate_followup_message(lead["id"], ctx)
                    else:
                        text = fallback_followup_message(lead)
                        self.db.update_lead(lead["id"], message_followup=text)
                except Exception as exc:  # noqa: BLE001
                    self.db.log(
                        lead.get("session_id"), lead["id"], "followup_error",
                        f"Не удалось подготовить follow-up: {str(exc)[:200]}", level="warn",
                    )
                    continue
            result = self.send_followup(lead["id"], text, now=self.clock())
            if result["status"] == "sent":
                sent += 1
                continue
            if result["status"] in {"wait", "floodwait", "dry_run"}:
                last_wait = float(result.get("wait_seconds") or 0)
                if result["status"] == "dry_run":
                    break
                if last_wait > 0:
                    break
                continue
            if result["status"] in {"account_error", "error"}:
                # Stop this pass on account trouble; the account is already stopped/logged.
                if not self.choose_account("warm")[0]:
                    break
                continue
        return {"followups_sent": sent, "dead_marked": dead_marked, "wait_seconds": last_wait}
