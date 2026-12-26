"""Telegram sending safety: randomized delays, daily/hourly limits, batches, FloodWait.

All rules from the functional spec are encoded here and unit-tested with a
fake clock / seeded RNG:
- cold DM delay 45–120s (random), new account 40/day, warmed 80–150/day;
- warm DM 15–30 messages/hour, no hard daily limit;
- batches of 10 cold messages, then a 2–5 minute pause;
- FloodWait: wait seconds + 30%; 2nd time today → pace −20%; 3rd → 24h pause;
- account errors/complaints → stop the account.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

from .db import from_iso, to_iso


@dataclass
class GateDecision:
    allowed: bool
    wait_seconds: float = 0.0
    reason: str = ""


def _dt(now: float) -> datetime:
    return datetime.fromtimestamp(now, tz=timezone.utc)


def _day(now: float) -> str:
    return _dt(now).date().isoformat()


def _hour_bucket(now: float) -> str:
    return _dt(now).replace(minute=0, second=0, microsecond=0).isoformat()


def _seconds_to_next_day(now: float) -> float:
    dt = _dt(now)
    next_day = dt.replace(hour=0, minute=0, second=0, microsecond=0)
    return max(1.0, (next_day.timestamp() + 86400) - now)


def _seconds_to_next_hour(now: float) -> float:
    return max(1.0, 3600 - (_dt(now).minute * 60 + _dt(now).second))


class SendGate:
    def __init__(
        self,
        db,
        settings,
        *,
        rng: random.Random | None = None,
        clock: Callable[[], float] = time.time,
    ):
        self.db = db
        self.settings = settings
        self.rng = rng or random.Random()
        self.clock = clock

    # ------------------------------------------------------------------ helpers
    def _load(self, name: str) -> dict[str, Any]:
        acc = self.db.get_account(name)
        if not acc:
            raise ValueError(f"Аккаунт {name} не найден")
        return acc

    def _normalize(self, account: dict[str, Any], now: float) -> dict[str, Any]:
        """Reset daily/hourly counters and auto-expire cooldowns."""
        name = account["name"]
        updates: dict[str, Any] = {}
        today = _day(now)
        status = account.get("status") or "new"

        cooldown = from_iso(account.get("cooldown_until"))
        if status in {"cooldown", "paused_24h"} and cooldown is not None:
            if now >= cooldown.timestamp():
                status = "active"
                updates["status"] = "active"
                updates["cooldown_until"] = None
                updates["batch_count"] = 0
                updates["next_allowed_at"] = None
        elif status == "new":
            status = "active"
            updates["status"] = "active"

        if account.get("sent_date") != today:
            updates["sent_date"] = today
            updates["sent_today"] = 0
        if account.get("flood_date") != today:
            updates["flood_date"] = today
            updates["flood_count_today"] = 0

        bucket = _hour_bucket(now)
        if account.get("hour_window_start") != bucket:
            updates["hour_window_start"] = bucket
            updates["sent_hour"] = 0
            base_limit = self.rng.randint(
                int(self.settings.warm_hourly_min), int(self.settings.warm_hourly_max)
            )
            pace = float(account.get("pace_multiplier") or 1.0)
            updates["hour_limit"] = max(1, int(base_limit * pace))

        if updates:
            self.db.update_account(name, **updates)
            account = {**account, **updates}
        account["status"] = status
        return account

    # ------------------------------------------------------------------ delays
    def delay_for(self, kind: str, pace: float = 1.0) -> float:
        if kind == "warm":
            base = self.rng.uniform(self.settings.warm_delay_min, self.settings.warm_delay_max)
        else:
            base = self.rng.uniform(self.settings.cold_delay_min, self.settings.cold_delay_max)
        # A reduced pace (pace_multiplier < 1) lengthens delays proportionally.
        return base / max(0.1, pace)

    def batch_pause(self) -> float:
        return self.rng.uniform(self.settings.batch_pause_min, self.settings.batch_pause_max)

    # ------------------------------------------------------------------ evaluate
    def evaluate(self, account_name: str, kind: str, now: float | None = None) -> GateDecision:
        now = self.clock() if now is None else now
        account = self._load(account_name)
        if account.get("status") == "stopped":
            return GateDecision(False, 0.0, "аккаунт остановлен после ошибки/ограничения")
        account = self._normalize(account, now)
        status = account.get("status")
        cooldown = from_iso(account.get("cooldown_until"))
        if status in {"cooldown", "paused_24h"}:
            wait = max(0.0, cooldown.timestamp() - now) if cooldown else 0.0
            reason = "пауза 24 часа после третьего FloodWait" if status == "paused_24h" else "FloodWait-пауза"
            if wait > 0:
                return GateDecision(False, wait, reason)
        if status == "stopped":
            return GateDecision(False, 0.0, "аккаунт остановлен после ошибки/ограничения")

        pace = float(account.get("pace_multiplier") or 1.0)
        if kind != "warm":
            limit = int(int(account.get("daily_limit") or self.settings.new_account_daily_limit) * pace)
            if int(account.get("sent_today") or 0) >= limit:
                return GateDecision(False, _seconds_to_next_day(now), f"дневной лимит {limit} сообщений исчерпан")
        else:
            hour_limit = int(account.get("hour_limit") or 20)
            if int(account.get("sent_hour") or 0) >= hour_limit:
                return GateDecision(False, _seconds_to_next_hour(now), f"часовой лимит тёплых сообщений {hour_limit} исчерпан")

        next_allowed = from_iso(account.get("next_allowed_at"))
        if next_allowed is not None and next_allowed.timestamp() > now:
            return GateDecision(False, next_allowed.timestamp() - now, "пауза между сообщениями")
        return GateDecision(True, 0.0, "ok")

    # ------------------------------------------------------------------ events
    def on_sent(self, account_name: str, kind: str, now: float | None = None) -> dict[str, Any]:
        now = self.clock() if now is None else now
        account = self._normalize(self._load(account_name), now)
        name = account["name"]
        updates: dict[str, Any] = {
            "sent_today": int(account.get("sent_today") or 0) + 1,
            "sent_hour": int(account.get("sent_hour") or 0) + 1,
        }
        pace = float(account.get("pace_multiplier") or 1.0)
        if kind == "warm":
            updates["next_allowed_at"] = to_iso(_dt(now + self.delay_for("warm", pace)))
        else:
            batch_count = int(account.get("batch_count") or 0) + 1
            if batch_count >= int(self.settings.batch_size):
                pause = self.batch_pause()
                updates["batch_count"] = 0
                updates["next_allowed_at"] = to_iso(_dt(now + pause))
            else:
                updates["batch_count"] = batch_count
                updates["next_allowed_at"] = to_iso(_dt(now + self.delay_for("cold", pace)))
        self.db.update_account(name, **updates)
        return self._load(name)

    def on_floodwait(self, account_name: str, seconds: float, now: float | None = None) -> dict[str, Any]:
        """FloodWait: wait seconds+30%; 2nd/day → pace −20%; 3rd/day → pause 24h."""
        now = self.clock() if now is None else now
        account = self._normalize(self._load(account_name), now)
        name = account["name"]
        count = int(account.get("flood_count_today") or 0) + 1
        wait = max(0.0, float(seconds)) * float(self.settings.floodwait_buffer)
        updates: dict[str, Any] = {"flood_count_today": count}
        if count == 1:
            action = "wait"
            updates["status"] = "cooldown"
            updates["cooldown_until"] = to_iso(_dt(now + wait))
        elif count == 2:
            action = "slow_down"
            pace = max(0.5, float(account.get("pace_multiplier") or 1.0) * 0.8)
            updates["pace_multiplier"] = pace
            updates["status"] = "cooldown"
            updates["cooldown_until"] = to_iso(_dt(now + wait))
        else:
            action = "pause_24h"
            updates["status"] = "paused_24h"
            updates["cooldown_until"] = to_iso(_dt(now + 86400))
            updates["batch_count"] = 0
            wait = 86400.0
        self.db.update_account(name, **updates)
        return {"action": action, "count": count, "wait_seconds": wait, "status": updates["status"]}

    def on_account_error(self, account_name: str, error: str, now: float | None = None) -> None:
        self.db.update_account(
            account_name,
            status="stopped",
            last_error=(error or "ошибка аккаунта")[:300],
            cooldown_until=None,
        )

    def resume(self, account_name: str) -> dict[str, Any] | None:
        return self.db.update_account(
            account_name,
            status="active",
            cooldown_until=None,
            next_allowed_at=None,
            flood_count_today=0,
            pace_multiplier=1.0,
            batch_count=0,
            last_error=None,
        )
