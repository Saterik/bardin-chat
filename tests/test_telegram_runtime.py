from __future__ import annotations

import asyncio
import sys
import threading
import types
from pathlib import Path

import pytest

from app.config import AccountConfig, Settings
from app.db import Database
from app.telegram_runtime import (
    TelegramAccountError,
    TelegramError,
    TelegramFloodWait,
    TelegramNotConfigured,
    TelegramRecipientError,
    TelegramRuntime,
)


class FakeErrors:
    class FloodWaitError(Exception):
        def __init__(self, seconds=30):
            super().__init__(f"flood {seconds}")
            self.seconds = seconds

    class SlowModeWaitError(Exception):
        def __init__(self, seconds=30):
            super().__init__(f"slow {seconds}")
            self.seconds = seconds

    class SessionPasswordNeededError(Exception):
        pass

    class PhoneCodeInvalidError(Exception):
        pass

    class PasswordHashInvalidError(Exception):
        pass

    class PeerFloodError(Exception):
        pass

    class UserBannedInChannelError(Exception):
        pass

    class ChatWriteForbiddenError(Exception):
        pass

    class AuthKeyError(Exception):
        pass

    class UserDeactivatedError(Exception):
        pass

    class UsernameNotOccupiedError(Exception):
        pass

    class UsernameInvalidError(Exception):
        pass

    class PeerIdInvalidError(Exception):
        pass

    class YouBlockedUserError(Exception):
        pass

    class UserIsBlockedError(Exception):
        pass

    class ForbiddenError(Exception):
        pass


class FakeEvents:
    @staticmethod
    def NewMessage(**kwargs):
        return ("new_message", kwargs)


def make_fake_telethon():
    clients: list = []

    class FakeClient:
        def __init__(self, session, api_id, api_hash, proxy=None):
            self.session = session
            self.api_id = api_id
            self.api_hash = api_hash
            self.proxy = proxy
            self.connected = False
            self.authorized = Path(session).exists()
            self.handlers: list = []
            self.sent: list = []
            clients.append(self)

        async def connect(self):
            self.connected = True
            return True

        async def disconnect(self):
            self.connected = False

        async def is_user_authorized(self):
            return self.authorized

        async def send_code_request(self, phone):
            self.phone = phone
            return types.SimpleNamespace(phone_code_hash="hash123")

        async def sign_in(self, phone=None, code=None, phone_code_hash=None, password=None):
            if code is not None:
                if code == "bad":
                    raise FakeErrors.PhoneCodeInvalidError("bad code")
                if code == "2fa":
                    raise FakeErrors.SessionPasswordNeededError()
                if phone_code_hash != "hash123":
                    raise FakeErrors.PhoneCodeInvalidError("bad hash")
                self.authorized = True
                Path(self.session).touch()
                return types.SimpleNamespace(id=1)
            if password is not None:
                if password == "wrong":
                    raise FakeErrors.PasswordHashInvalidError("wrong password")
                self.authorized = True
                Path(self.session).touch()
                return types.SimpleNamespace(id=1)
            raise AssertionError("sign_in called without code/password")

        async def get_entity(self, username):
            if username == "missing":
                raise ValueError("Cannot find any entity corresponding to missing")
            return types.SimpleNamespace(id=12345, username=username)

        async def send_message(self, entity, text):
            if text == "flood":
                raise FakeErrors.FloodWaitError(seconds=42)
            if text == "ban":
                raise FakeErrors.PeerFloodError("account limited")
            if text == "forbidden":
                raise FakeErrors.ChatWriteForbiddenError("blocked")
            if text == "blocked_by_me":
                raise FakeErrors.YouBlockedUserError("You blocked this user (caused by SendMessageRequest)")
            if text == "payment_required":
                raise FakeErrors.ForbiddenError(
                    "RPCError 403: ALLOW_PAYMENT_REQUIRED_35000 (caused by SendMessageRequest)"
                )
            self.sent.append((entity.id, text))
            return types.SimpleNamespace(id=777)

        def add_event_handler(self, handler, event_builder):
            self.handlers.append((handler, event_builder))

    module = types.ModuleType("telethon")
    module.TelegramClient = FakeClient
    module.events = FakeEvents
    module.errors = FakeErrors
    return module, clients


def make_settings(tmp_path, with_account=True):
    s = Settings(
        data_dir=tmp_path / "tg_data",
        prompts_dir=Path(__file__).resolve().parent.parent / "app" / "prompts",
        scheduler_interval=3600,
        accounts=[AccountConfig(name="main", api_id=111, api_hash="hash", phone="+79990000000", warmed=False)] if with_account else [],
    )
    s.ensure_dirs()
    return s


def test_login_send_listen_and_errors(tmp_path, monkeypatch):
    fake_module, fake_clients = make_fake_telethon()
    monkeypatch.setitem(sys.modules, "telethon", fake_module)

    settings = make_settings(tmp_path)
    db = Database(settings.db_path)
    incoming: list = []
    got_incoming = threading.Event()

    def on_incoming(*args):
        incoming.append(args)
        got_incoming.set()

    rt = TelegramRuntime(settings, db, on_incoming=on_incoming)
    rt.start()
    try:
        acc = db.get_account("main")
        assert acc["status"] == "new" and acc["daily_limit"] == 40
        assert rt.connected_accounts() == []
        pub = rt.public_accounts()
        assert pub[0]["has_session"] is False and pub[0]["connected"] is False
        assert "api_hash" not in pub[0] and "hash" not in str(pub[0].get("phone_masked"))

        # Login flow: code → wrong code → 2FA → wrong password → success.
        res = rt.start_login("main")
        assert res["status"] == "code_sent"
        assert rt.public_accounts()[0]["pending_login"] is True
        with pytest.raises(TelegramError):
            rt.submit_code("main", "bad")
        res = rt.submit_code("main", "2fa")
        assert res["status"] == "password_needed"
        with pytest.raises(TelegramError):
            rt.submit_password("main", "wrong")
        res = rt.submit_password("main", "right")
        assert res["status"] == "authorized"
        assert rt.connected_accounts() == ["main"]
        assert db.get_account("main")["status"] == "active"
        assert rt.has_session_file(settings.accounts[0]) is True
        pub = rt.public_accounts()[0]
        assert pub["connected"] is True and pub["has_session"] is True and pub["pending_login"] is False
        client = fake_clients[-1]
        assert client.connected and client.authorized
        assert len(client.handlers) == 1
        assert client.handlers[0][1] == ("new_message", {"incoming": True})

        # Sending through MTProto userbot.
        sent = rt.send_message("main", "mark_barton", "Привет")
        assert sent == {"message_id": 777, "user_id": 12345}
        assert client.sent == [(12345, "Привет")]
        with pytest.raises(TelegramRecipientError):
            rt.send_message("main", "missing", "x")
        with pytest.raises(TelegramFloodWait) as exc:
            rt.send_message("main", "mark_barton", "flood")
        assert exc.value.seconds == 42
        with pytest.raises(TelegramAccountError):
            rt.send_message("main", "mark_barton", "ban")
        with pytest.raises(TelegramAccountError):
            rt.send_message("main", "mark_barton", "forbidden")
        # Permanent recipient-side errors must not be treated as transient retries.
        with pytest.raises(TelegramRecipientError):
            rt.send_message("main", "mark_barton", "blocked_by_me")
        with pytest.raises(TelegramRecipientError):
            rt.send_message("main", "mark_barton", "payment_required")
        with pytest.raises(TelegramNotConfigured):
            rt.send_message("other", "x", "y")

        # Incoming private message handler calls the pipeline callback.
        handler = client.handlers[0][0]

        class FakeEvent:
            is_private = True
            message = types.SimpleNamespace(message="Здравствуйте, давайте обсудим", id=501)

            async def get_sender(self):
                return types.SimpleNamespace(username="mark_barton", id=12345)

        rt.call(handler(FakeEvent()), timeout=5)
        assert got_incoming.wait(timeout=3)
        assert incoming[0] == ("main", "mark_barton", 12345, "Здравствуйте, давайте обсудим", 501)

        # Non-private messages are ignored.
        class GroupEvent(FakeEvent):
            is_private = False

        rt.call(handler(GroupEvent()), timeout=5)
        assert len(incoming) == 1
    finally:
        rt.stop()
    assert rt.connected_accounts() == []

    # A new runtime reconnects using the saved session file; stopped accounts are skipped until resumed.
    db.update_account("main", status="stopped")
    rt2 = TelegramRuntime(settings, db, on_incoming=on_incoming)
    rt2.start()
    try:
        assert rt2.connected_accounts() == []
        db.update_account("main", status="active")
        rt2.reconnect()
        assert rt2.connected_accounts() == ["main"]
        pub = rt2.public_accounts()[0]
        assert pub["connected"] is True and pub["status"] == "active"
    finally:
        rt2.stop()


def test_runtime_without_accounts_and_unknown_login(tmp_path, monkeypatch):
    fake_module, _ = make_fake_telethon()
    monkeypatch.setitem(sys.modules, "telethon", fake_module)
    settings = make_settings(tmp_path, with_account=False)
    db = Database(settings.db_path)
    rt = TelegramRuntime(settings, db)
    rt.start()
    try:
        assert rt.connected_accounts() == []
        assert rt.public_accounts() == []
        with pytest.raises(TelegramNotConfigured):
            rt.start_login("nope")
    finally:
        rt.stop()
