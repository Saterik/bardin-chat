"""Telegram MTProto userbot runtime (Telethon).

Used ONLY for user-account actions: sending personalized DMs, listening for
replies, follow-ups and the one-time interactive login. Validation of channels
and discovery never touch Telegram accounts (plain HTTP only).

The Telethon event loop runs in a dedicated background thread; synchronous
callers use ``call()`` to schedule coroutines on it.
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Any, Callable

from .db import now_iso


class TelegramError(Exception):
    pass


class TelegramNotConfigured(TelegramError):
    pass


class TelegramFloodWait(TelegramError):
    def __init__(self, seconds: float, message: str = ""):
        super().__init__(message or f"FloodWait {seconds}с")
        self.seconds = float(seconds)


class TelegramAccountError(TelegramError):
    """Account-level restriction / ban / session problem — stop the account."""


class TelegramRecipientError(TelegramError):
    """Recipient username cannot be resolved."""


class TelegramTransientError(TelegramError):
    """Temporary network/Telegram error."""


FATAL_ERROR_NAMES = (
    "PeerFloodError",
    "UserBannedInChannelError",
    "ChatWriteForbiddenError",
    "AuthKeyError",
    "AuthKeyUnregisteredError",
    "AuthKeyDuplicatedError",
    "UserDeactivatedError",
    "UserDeactivatedBanError",
    "SessionRevokedError",
    "SessionExpiredError",
    "PhoneNumberBannedError",
    "UserRestrictedError",
    "PasswordHashInvalidError",
)
RECIPIENT_ERROR_NAMES = (
    "UsernameNotOccupiedError",
    "UsernameInvalidError",
    "PeerIdInvalidError",
    "InputUserDeactivatedError",
    "YouBlockedUserError",
    "UserIsBlockedError",
    "UserBlockedError",
)


def _error_types(errors_mod, names: tuple[str, ...]) -> tuple[type[BaseException], ...]:
    out = []
    for n in names:
        cls = getattr(errors_mod, n, None)
        if isinstance(cls, type) and issubclass(cls, BaseException):
            out.append(cls)
    return tuple(out)


class TelegramRuntime:
    def __init__(self, settings, db, on_incoming: Callable[..., Any] | None = None):
        self.settings = settings
        self.db = db
        self.on_incoming = on_incoming
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._clients: dict[str, Any] = {}
        self._pending: dict[str, dict[str, Any]] = {}
        self._registered: set[str] = set()
        self._connected: set[str] = set()
        self._state_lock = threading.RLock()
        self._start_lock = threading.Lock()
        self._started = False

    # ------------------------------------------------------------------ config
    def account_config(self, name: str):
        for cfg in getattr(self.settings, "accounts", []) or []:
            if cfg.name == name:
                return cfg
        return None

    def session_path(self, cfg) -> Path:
        base = Path(self.settings.tg_sessions_dir)
        if getattr(cfg, "session_file", None):
            p = Path(cfg.session_file)
            return p if p.is_absolute() else base / p
        return base / f"{cfg.name}.session"

    def has_session_file(self, cfg) -> bool:
        return self.session_path(cfg).exists()

    def sync_accounts_to_db(self) -> None:
        for cfg in getattr(self.settings, "accounts", []) or []:
            public = cfg.public_dict()
            limit = cfg.daily_limit or (
                self.settings.warmed_account_daily_limit if cfg.warmed else self.settings.new_account_daily_limit
            )
            acc = self.db.ensure_account(
                cfg.name,
                label=cfg.name,
                phone_masked=public["phone_masked"],
                warmed=cfg.warmed,
                daily_limit=int(limit),
            )
            updates: dict[str, Any] = {}
            if acc.get("label") != cfg.name:
                updates["label"] = cfg.name
            if acc.get("phone") != public["phone_masked"]:
                updates["phone"] = public["phone_masked"]
            if bool(acc.get("warmed")) != bool(cfg.warmed):
                updates["warmed"] = cfg.warmed
            if int(acc.get("daily_limit") or 0) != int(limit):
                updates["daily_limit"] = int(limit)
            if updates:
                self.db.update_account(cfg.name, **updates)

    def configured_accounts(self) -> list[Any]:
        return list(getattr(self.settings, "accounts", []) or [])

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        with self._start_lock:
            if self._started:
                return
            self.sync_accounts_to_db()
            self._thread = threading.Thread(target=self._run_loop, name="telegram-runtime", daemon=True)
            self._thread.start()
            self._ready.wait(timeout=10)
            self._started = True
        try:
            self.call(self._connect_existing(), timeout=60)
        except Exception as exc:  # noqa: BLE001
            self.db.log(None, None, "telegram_runtime", f"Не удалось подключить сохранённые сессии: {exc}", level="warn")

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        self._ready.set()
        try:
            loop.run_forever()
        finally:
            try:
                pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
                for task in pending:
                    task.cancel()
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            except Exception:  # noqa: BLE001
                pass
            loop.close()

    def stop(self) -> None:
        if not self._started:
            return
        try:
            self.call(self._disconnect_all(), timeout=15)
        except Exception:  # noqa: BLE001
            pass
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=10)
        self._started = False
        with self._state_lock:
            self._connected.clear()
            self._clients.clear()
            self._pending.clear()
            self._registered.clear()

    def call(self, coro, timeout: float = 60.0):
        if self._loop is None or not self._ready.is_set():
            coro.close()
            raise TelegramNotConfigured("Telegram runtime не запущен")
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return fut.result(timeout=timeout)

    # ------------------------------------------------------------------ telethon helpers
    @staticmethod
    def _import_telethon():
        try:
            from telethon import TelegramClient, events, errors
        except ImportError as exc:  # pragma: no cover - dependency is in requirements
            raise TelegramNotConfigured("Библиотека telethon не установлена") from exc
        return TelegramClient, events, errors

    def _build_client(self, cfg):
        TelegramClient, _, _ = self._import_telethon()
        if not cfg.api_id or not cfg.api_hash:
            raise TelegramNotConfigured(
                f"Аккаунт {cfg.name}: не заданы api_id/api_hash (заполните data/accounts.json)"
            )
        path = self.session_path(cfg)
        path.parent.mkdir(parents=True, exist_ok=True)
        proxy = None
        if cfg.proxy:
            p = cfg.proxy
            proxy = {
                "proxy_type": p.get("proxy_type") or p.get("type") or "socks5",
                "addr": p.get("addr") or p.get("host"),
                "port": int(p.get("port")),
                "rdns": True,
            }
            if p.get("username"):
                proxy["username"] = p["username"]
            if p.get("password"):
                proxy["password"] = p["password"]
        return TelegramClient(str(path), int(cfg.api_id), cfg.api_hash, proxy=proxy)

    def _register_listener(self, name: str, client) -> None:
        if name in self._registered:
            return
        _, events, _ = self._import_telethon()

        async def handler(event) -> None:
            try:
                if not getattr(event, "is_private", False):
                    return
                sender = await event.get_sender()
                username = getattr(sender, "username", None)
                user_id = getattr(sender, "id", None)
                text = getattr(event.message, "message", "") or ""
                msg_id = getattr(event.message, "id", None)
                callback = self.on_incoming
                if callback is not None:
                    loop = asyncio.get_running_loop()
                    await loop.run_in_executor(
                        None, callback, name, username, user_id, text, msg_id
                    )
            except Exception as exc:  # noqa: BLE001
                self.db.log(None, None, "listener_error", f"Ошибка обработки входящего: {str(exc)[:200]}", level="error")

        client.add_event_handler(handler, events.NewMessage(incoming=True))
        self._registered.add(name)

    async def _disconnect_all(self) -> None:
        for client in list(self._clients.values()) + [p.get("client") for p in self._pending.values()]:
            if client is None:
                continue
            try:
                await client.disconnect()
            except Exception:  # noqa: BLE001
                pass

    async def _connect_existing(self) -> None:
        _, _, _ = self._import_telethon()
        for cfg in self.configured_accounts():
            db_acc = self.db.get_account(cfg.name) or {}
            if db_acc.get("status") == "stopped":
                continue
            if not self.has_session_file(cfg):
                continue
            if cfg.name in self._clients:
                continue
            try:
                client = self._build_client(cfg)
                await client.connect()
                authorized = await client.is_user_authorized()
            except Exception as exc:  # noqa: BLE001
                self.db.update_account(cfg.name, last_error=f"Подключение не удалось: {str(exc)[:200]}")
                continue
            if not authorized:
                try:
                    await client.disconnect()
                except Exception:  # noqa: BLE001
                    pass
                continue
            self._clients[cfg.name] = client
            self._register_listener(cfg.name, client)
            with self._state_lock:
                self._connected.add(cfg.name)
            if db_acc.get("status") == "new":
                self.db.update_account(cfg.name, status="active", last_error=None)
            self.db.log(None, None, "telegram_connected", f"Telegram-аккаунт «{cfg.name}» подключён (сессия загружена)")

    # ------------------------------------------------------------------ sending
    def connected_accounts(self) -> list[str]:
        with self._state_lock:
            return sorted(self._connected)

    def reconnect(self) -> None:
        """Try to connect saved sessions again (e.g. after manual account resume)."""
        if not self._started:
            return
        self.call(self._connect_existing(), timeout=60)

    def _ensure_client(self, name: str):
        if name not in self._connected or name not in self._clients:
            raise TelegramNotConfigured(f"Аккаунт «{name}» не подключён — выполните вход в Telegram")
        return self._clients[name]

    async def _send(self, name: str, username: str, text: str) -> dict[str, Any]:
        _, _, errors = self._import_telethon()
        client = self._ensure_client(name)
        flood_types = _error_types(errors, ("FloodWaitError", "SlowModeWaitError"))
        fatal_types = _error_types(errors, FATAL_ERROR_NAMES)
        recipient_types = _error_types(errors, RECIPIENT_ERROR_NAMES)
        try:
            entity = await client.get_entity(username)
            msg = await client.send_message(entity, text)
            user_id = getattr(entity, "id", None) or getattr(entity, "user_id", None)
            return {"message_id": getattr(msg, "id", None), "user_id": user_id}
        except flood_types as exc:  # type: ignore[misc]
            raise TelegramFloodWait(float(getattr(exc, "seconds", 60) or 60)) from exc
        except fatal_types as exc:  # type: ignore[misc]
            raise TelegramAccountError(f"{type(exc).__name__}: {str(exc)[:200]}") from exc
        except recipient_types as exc:  # type: ignore[misc]
            raise TelegramRecipientError(f"Получатель @{username} недоступен: {type(exc).__name__}") from exc
        except ValueError as exc:
            raise TelegramRecipientError(f"Получатель @{username} не найден: {str(exc)[:160]}") from exc
        except TelegramError:
            raise
        except Exception as exc:  # noqa: BLE001
            err_name = type(exc).__name__
            err_text = str(exc)
            upper = f"{err_name} {err_text}".upper()
            if (
                "PAYMENT_REQUIRED" in upper
                or "ALLOW_PAYMENT_REQUIRED" in upper
                or "YOU BLOCKED THIS USER" in upper
                or "USER IS BLOCKED" in upper
                or err_name in {"YouBlockedUserError", "UserIsBlockedError", "UserBlockedError"}
            ):
                raise TelegramRecipientError(
                    f"Получатель @{username} недоступен: {err_name}: {err_text[:180]}"
                ) from exc
            raise TelegramTransientError(f"{err_name}: {err_text[:200]}") from exc

    def send_message(self, account_name: str, username: str, text: str, timeout: float = 90.0) -> dict[str, Any]:
        if account_name not in self.connected_accounts():
            raise TelegramNotConfigured(f"Аккаунт «{account_name}» не подключён")
        return self.call(self._send(account_name, username, text), timeout=timeout)

    # ------------------------------------------------------------------ public channel info (pinned posts)
    async def _fetch_channel_posts(self, username: str, limit: int = 25) -> dict[str, Any]:
        """Read recent channel posts and the pinned post via a connected userbot (read-only)."""
        from telethon.tl.functions.channels import GetFullChannelRequest

        names = self.connected_accounts()
        if not names:
            return {}
        client = self._clients.get(names[0])
        if client is None:
            return {}
        entity = await client.get_entity(username)
        pinned_posts: list[dict[str, Any]] = []
        posts: list[dict[str, Any]] = []

        def _post_dict(m, *, pinned: bool) -> dict[str, Any] | None:
            text = (getattr(m, "message", None) or "").strip()
            if not text:
                return None
            dt = getattr(m, "date", None)
            return {
                "id": getattr(m, "id", None),
                "text": text,
                "date": dt.isoformat() if dt is not None else None,
                "views": str(getattr(m, "views", "") or ""),
                "pinned": pinned,
            }

        pinned_id = None
        try:
            full = await client(GetFullChannelRequest(entity))
            pinned_id = getattr(getattr(full, "full_chat", None), "pinned_msg_id", None)
        except Exception:  # noqa: BLE001
            pinned_id = None
        if pinned_id:
            try:
                pmsgs = await client.get_messages(entity, ids=[pinned_id])
                if pmsgs is not None and not isinstance(pmsgs, list):
                    pmsgs = [pmsgs]
                for m in pmsgs or []:
                    item = _post_dict(m, pinned=True)
                    if item:
                        pinned_posts.append(item)
            except Exception:  # noqa: BLE001
                pass
        try:
            msgs = await client.get_messages(entity, limit=limit)
            for m in msgs or []:
                if pinned_id and getattr(m, "id", None) == pinned_id:
                    continue
                item = _post_dict(m, pinned=bool(getattr(m, "pinned", False)))
                if item:
                    posts.append(item)
        except Exception:  # noqa: BLE001
            pass
        return {"pinned_posts": pinned_posts, "posts": posts}

    def fetch_channel_posts(self, username: str, limit: int = 25, timeout: float = 25.0) -> dict[str, Any]:
        if not self.connected_accounts():
            return {}
        try:
            return self.call(self._fetch_channel_posts(username, limit), timeout=timeout)
        except Exception:  # noqa: BLE001
            return {}

    # ------------------------------------------------------------------ login flow
    async def _start_login(self, cfg) -> dict[str, Any]:
        TelegramClient, _, errors = self._import_telethon()
        existing = self._clients.get(cfg.name)
        if existing is not None:
            try:
                if await existing.is_user_authorized():
                    return {"status": "already_authorized", "name": cfg.name}
            except Exception:  # noqa: BLE001
                pass
        if not cfg.phone:
            raise TelegramNotConfigured(f"Аккаунт {cfg.name}: не указан phone в data/accounts.json")
        old = self._pending.pop(cfg.name, None)
        if old and old.get("client") is not None:
            try:
                await old["client"].disconnect()
            except Exception:  # noqa: BLE001
                pass
        client = self._build_client(cfg)
        await client.connect()
        try:
            sent = await client.send_code_request(cfg.phone)
        except errors.FloodWaitError as exc:
            await client.disconnect()
            raise TelegramFloodWait(float(getattr(exc, "seconds", 60) or 60)) from exc
        except Exception as exc:  # noqa: BLE001
            await client.disconnect()
            raise TelegramError(f"Не удалось отправить код: {str(exc)[:200]}") from exc
        self._pending[cfg.name] = {
            "client": client,
            "cfg": cfg,
            "phone_code_hash": getattr(sent, "phone_code_hash", None),
        }
        return {"status": "code_sent", "name": cfg.name, "phone_masked": cfg.public_dict()["phone_masked"]}

    async def _finalize_login(self, name: str, client) -> None:
        cfg = self.account_config(name)
        self._clients[name] = client
        self._register_listener(name, client)
        with self._state_lock:
            self._connected.add(name)
        self.db.update_account(name, status="active", last_error=None, cooldown_until=None, next_allowed_at=None)
        self.db.log(None, None, "telegram_login", f"Telegram-аккаунт «{name}» авторизован, сессия сохранена")

    async def _submit_code(self, name: str, code: str) -> dict[str, Any]:
        _, _, errors = self._import_telethon()
        pending = self._pending.get(name)
        if not pending:
            raise TelegramError("Сначала запросите код подтверждения")
        client, cfg = pending["client"], pending["cfg"]
        try:
            await client.sign_in(phone=cfg.phone, code=code, phone_code_hash=pending.get("phone_code_hash"))
        except errors.SessionPasswordNeededError:
            return {"status": "password_needed", "name": name}
        except errors.FloodWaitError as exc:
            raise TelegramFloodWait(float(getattr(exc, "seconds", 60) or 60)) from exc
        except Exception as exc:  # noqa: BLE001
            raise TelegramError(f"Не удалось войти: {str(exc)[:200]}") from exc
        self._pending.pop(name, None)
        await self._finalize_login(name, client)
        return {"status": "authorized", "name": name}

    async def _submit_password(self, name: str, password: str) -> dict[str, Any]:
        pending = self._pending.get(name)
        if not pending:
            raise TelegramError("Сначала запросите код подтверждения")
        client = pending["client"]
        try:
            await client.sign_in(password=password)
        except Exception as exc:  # noqa: BLE001
            raise TelegramError(f"Не удалось войти с паролем: {str(exc)[:200]}") from exc
        self._pending.pop(name, None)
        await self._finalize_login(name, client)
        return {"status": "authorized", "name": name}

    def start_login(self, name: str) -> dict[str, Any]:
        cfg = self.account_config(name)
        if cfg is None:
            raise TelegramNotConfigured(f"Аккаунт «{name}» не найден в data/accounts.json")
        return self.call(self._start_login(cfg), timeout=90)

    def submit_code(self, name: str, code: str) -> dict[str, Any]:
        return self.call(self._submit_code(name, str(code).strip()), timeout=90)

    def submit_password(self, name: str, password: str) -> dict[str, Any]:
        return self.call(self._submit_password(name, password), timeout=90)

    def public_accounts(self) -> list[dict[str, Any]]:
        """Merged config + DB + connection state for the UI (no secrets)."""
        self.sync_accounts_to_db()
        connected = set(self.connected_accounts())
        out: list[dict[str, Any]] = []
        for cfg in self.configured_accounts():
            public = cfg.public_dict()
            db_acc = self.db.get_account(cfg.name) or {}
            out.append(
                {
                    "name": cfg.name,
                    "phone_masked": public["phone_masked"],
                    "warmed": bool(cfg.warmed),
                    "daily_limit": db_acc.get("daily_limit", public.get("daily_limit")),
                    "status": db_acc.get("status", "new"),
                    "connected": cfg.name in connected,
                    "has_session": self.has_session_file(cfg),
                    "sent_today": db_acc.get("sent_today", 0),
                    "sent_hour": db_acc.get("sent_hour", 0),
                    "hour_limit": db_acc.get("hour_limit", 0),
                    "flood_count_today": db_acc.get("flood_count_today", 0),
                    "pace_multiplier": db_acc.get("pace_multiplier", 1.0),
                    "cooldown_until": db_acc.get("cooldown_until"),
                    "next_allowed_at": db_acc.get("next_allowed_at"),
                    "last_error": db_acc.get("last_error"),
                    "pending_login": cfg.name in self._pending,
                    "has_proxy": public["has_proxy"],
                }
            )
        return out
