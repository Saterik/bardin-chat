"""Runtime configuration.

All secrets come from the environment / a local config file (``.env`` or
``data/config.local.env``). Nothing secret is stored in the repository and
nothing secret is ever returned by the HTTP API.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Public credentials of the official open-source Telegram Desktop client
# (https://github.com/telegramdesktop/tdesktop). Used as defaults so the user
# only needs to enter a phone number to log in; can be overridden in accounts.json.
DEFAULT_TG_API_ID = 2040
DEFAULT_TG_API_HASH = "b18441a1ff607e10a989891a5462e627"


def _bool(value: str | None, default: bool = False) -> bool:
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on", "да"}


def _int(value: str | None, default: int) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return default


def _float(value: str | None, default: float) -> float:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return default


@dataclass
class AccountConfig:
    """One Telegram user-account (MTProto). Secrets live in local config only."""

    name: str
    api_id: int = 0
    api_hash: str = ""
    phone: str = ""
    proxy: dict[str, Any] | None = None
    warmed: bool = False
    daily_limit: int | None = None
    session_file: str | None = None

    def public_dict(self) -> dict[str, Any]:
        """Safe representation for the UI (no api_hash, no full phone)."""
        phone = self.phone or ""
        masked = ("*" * max(0, len(phone) - 4)) + phone[-4:] if len(phone) > 4 else phone
        return {
            "name": self.name,
            "phone_masked": masked,
            "warmed": self.warmed,
            "daily_limit": self.daily_limit,
            "has_proxy": bool(self.proxy),
        }


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")
    prompts_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "app" / "prompts")
    web_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "web")

    # LLM (OpenAI-compatible, NVIDIA by default)
    nvidia_api_key: str = ""
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    nvidia_model: str = "nvidia/nemotron-3-ultra-550b-a55b"
    nvidia_fallback_model: str = "moonshotai/kimi-k3.1-pro"
    nvidia_fallback_model_2: str = "nvidia/nemotron-3.5-lightning-30b-a3b"
    llm_timeout: float = 90.0
    llm_max_retries: int = 2
    llm_max_tokens: int = 2500
    llm_disable_thinking: bool = True

    # Context management
    token_limit: int = 500_000

    # Sources
    tgstat_token: str = ""
    tgden_min_interval: float = 0.5
    tgden_hourly_limit: int = 240
    search_max_web_queries_per_lead: int = 4
    min_subscribers: int = 300

    # Agent defaults
    target_leads: int = 10
    time_limit_minutes: int = 180
    max_concurrent_sessions: int = 3
    followup_min_hours: float = 24.0
    followup_max_hours: float = 48.0
    dead_after_days: float = 5.0
    scheduler_interval: float = 30.0

    # Telegram sending safety limits
    cold_delay_min: float = 45.0
    cold_delay_max: float = 120.0
    warm_delay_min: float = 120.0
    warm_delay_max: float = 240.0
    warm_hourly_min: int = 15
    warm_hourly_max: int = 30
    new_account_daily_limit: int = 40
    warmed_account_daily_limit: int = 100
    batch_size: int = 10
    batch_pause_min: float = 120.0
    batch_pause_max: float = 300.0
    floodwait_buffer: float = 1.3
    dry_run: bool = False

    # Web server
    host: str = "127.0.0.1"
    port: int = 8787
    accounts: list[AccountConfig] = field(default_factory=list)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "app.db"

    @property
    def sessions_dir(self) -> Path:
        return self.data_dir / "sessions"

    @property
    def tg_sessions_dir(self) -> Path:
        return self.data_dir / "telegram_sessions"

    @property
    def style_examples_path(self) -> Path:
        return self.data_dir / "style_examples.md"

    @property
    def accounts_path(self) -> Path:
        return self.data_dir / "accounts.json"

    @property
    def llm_configured(self) -> bool:
        return bool(self.nvidia_api_key)

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.tg_sessions_dir.mkdir(parents=True, exist_ok=True)

    def public_dict(self) -> dict[str, Any]:
        return {
            "llm": {
                "configured": self.llm_configured,
                "model": self.nvidia_model,
                "models": [self.nvidia_model, self.nvidia_fallback_model, self.nvidia_fallback_model_2],
                "fallback_model": self.nvidia_fallback_model,
                "fallback_model_2": self.nvidia_fallback_model_2,
                "base_url": self.nvidia_base_url,
                "timeout_seconds": self.llm_timeout,
            },
            "sources": {
                "tgden": True,
                "tgstat": bool(self.tgstat_token),
                "infohit": True,
                "websearch": True,
            },
            "limits": {
                "token_limit": self.token_limit,
                "target_leads": self.target_leads,
                "time_limit_minutes": self.time_limit_minutes,
                "max_concurrent_sessions": self.max_concurrent_sessions,
                "new_account_daily_limit": self.new_account_daily_limit,
                "warmed_account_daily_limit": self.warmed_account_daily_limit,
                "cold_delay": [self.cold_delay_min, self.cold_delay_max],
                "warm_delay": [self.warm_delay_min, self.warm_delay_max],
                "batch_size": self.batch_size,
                "followup_hours": [self.followup_min_hours, self.followup_max_hours],
                "dead_after_days": self.dead_after_days,
                "dry_run": self.dry_run,
            },
        }


def _load_accounts(settings: Settings) -> list[AccountConfig]:
    """Load Telegram accounts from data/accounts.json or single-account env vars."""
    accounts: list[AccountConfig] = []
    if settings.accounts_path.exists():
        try:
            raw = json.loads(settings.accounts_path.read_text(encoding="utf-8"))
            items = raw.get("accounts", raw) if isinstance(raw, dict) else raw
            for item in items or []:
                if not isinstance(item, dict) or not item.get("name"):
                    continue
                accounts.append(_account_from_dict(item))
        except (OSError, ValueError):
            # A malformed local config must not crash the app; it is reported in the UI
            # as "not configured".
            accounts = []

    if not accounts:
        api_id = _int(os.getenv("TG_API_ID"), DEFAULT_TG_API_ID)
        api_hash = (os.getenv("TG_API_HASH") or "").strip() or DEFAULT_TG_API_HASH
        phone = (os.getenv("TG_PHONE") or "").strip()
        if phone:
            accounts.append(
                AccountConfig(
                    name=os.getenv("TG_ACCOUNT_NAME", "main"),
                    api_id=api_id,
                    api_hash=api_hash,
                    phone=phone,
                    warmed=_bool(os.getenv("TG_WARMED"), False),
                    daily_limit=_int(os.getenv("TG_DAILY_LIMIT"), 0) or None,
                )
            )
    return accounts


def _account_from_dict(item: dict[str, Any]) -> AccountConfig:
    return AccountConfig(
        name=str(item["name"]),
        api_id=int(item.get("api_id") or 0),
        api_hash=str(item.get("api_hash") or ""),
        phone=str(item.get("phone") or ""),
        proxy=item.get("proxy") or None,
        warmed=bool(item.get("warmed", False)),
        daily_limit=item.get("daily_limit"),
        session_file=item.get("session_file"),
    )


def save_local_account(
    settings: Settings,
    *,
    name: str | None,
    api_id: int | None = None,
    api_hash: str | None = None,
    phone: str,
    warmed: bool = False,
    daily_limit: int | None = None,
) -> AccountConfig:
    """Add or update a Telegram account in the local data/accounts.json.

    The file is gitignored and never exposed via the API (only masked phone).
    Existing fields (proxy, warmed, daily_limit) are preserved on update.
    """
    import re

    raw_name = (name or "").strip()
    if not raw_name:
        raw_name = "main" if not settings.accounts else "account"
    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", raw_name).strip("_")[:32] or "main"
    if not raw_name or raw_name != safe_name:
        # If the sanitized name is empty or was only punctuation, fall back to a default.
        safe_name = safe_name or "main"

    if api_id is not None and int(api_id) < 0:
        raise ValueError("api_id должен быть положительным числом")
    api_id = int(api_id) if api_id else DEFAULT_TG_API_ID
    api_hash = (api_hash or "").strip() or DEFAULT_TG_API_HASH
    phone = (phone or "").strip()
    if not phone or len(re.sub(r"\D", "", phone)) < 7:
        raise ValueError("Укажите телефон в формате +79990000000")

    raw: dict[str, Any] = {"accounts": []}
    if settings.accounts_path.exists():
        try:
            loaded = json.loads(settings.accounts_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("accounts"), list):
                raw = loaded
            elif isinstance(loaded, list):
                raw = {"accounts": loaded}
        except (OSError, ValueError):
            raw = {"accounts": []}
    items: list[dict[str, Any]] = [dict(i) for i in raw.get("accounts", []) if isinstance(i, dict)]
    if not items and settings.accounts:
        # The file did not exist yet, but accounts may have come from env vars:
        # keep them when persisting the new/updated account.
        for cfg in settings.accounts:
            items.append({
                "name": cfg.name, "api_id": cfg.api_id, "api_hash": cfg.api_hash, "phone": cfg.phone,
                "warmed": cfg.warmed, "daily_limit": cfg.daily_limit, "proxy": cfg.proxy,
                "session_file": cfg.session_file,
            })
    existing = next((i for i in items if str(i.get("name")) == safe_name), None)
    if existing is None:
        # Avoid collisions when auto-naming an additional account.
        if any(str(i.get("name")) == safe_name for i in items):
            i = 2
            while any(str(x.get("name")) == f"{safe_name}{i}" for x in items):
                i += 1
            safe_name = f"{safe_name}{i}"
        existing = {"name": safe_name, "warmed": bool(warmed), "daily_limit": daily_limit, "proxy": None}
        items.append(existing)
    existing["api_id"] = api_id
    existing["api_hash"] = api_hash
    existing["phone"] = phone
    if "warmed" not in existing:
        existing["warmed"] = bool(warmed)
    if daily_limit is not None:
        existing["daily_limit"] = daily_limit
    raw["accounts"] = items
    settings.ensure_dirs()
    tmp = settings.accounts_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, settings.accounts_path)
    settings.accounts = [_account_from_dict(i) for i in items]
    cfg = next(c for c in settings.accounts if c.name == safe_name)
    return cfg


def load_settings(
    *,
    env_file: str | os.PathLike[str] | None = None,
    data_dir: str | os.PathLike[str] | None = None,
    overrides: dict[str, Any] | None = None,
) -> Settings:
    """Build settings from local files + environment.

    ``.env`` in the project root is loaded if present, then ``data/config.local.env``
    (or ``CONFIG_FILE``) can override values. Tests pass ``overrides`` directly.
    """
    explicit_env = env_file or os.getenv("CONFIG_FILE")
    if explicit_env:
        load_dotenv(explicit_env, override=False)
    else:
        root_env = PROJECT_ROOT / ".env"
        if root_env.exists():
            load_dotenv(root_env, override=False)
        local_env = Path(os.getenv("DATA_DIR", str(PROJECT_ROOT / "data"))) / "config.local.env"
        if local_env.exists():
            load_dotenv(local_env, override=False)

    data_path = Path(data_dir or os.getenv("DATA_DIR") or (PROJECT_ROOT / "data"))
    settings = Settings(
        data_dir=data_path,
        nvidia_api_key=(os.getenv("NVIDIA_API_KEY") or "").strip(),
        nvidia_base_url=(os.getenv("NVIDIA_BASE_URL") or "https://integrate.api.nvidia.com/v1").strip(),
        nvidia_model=(os.getenv("NVIDIA_MODEL") or "nvidia/nemotron-3-ultra-550b-a55b").strip(),
        nvidia_fallback_model=(
            os.getenv("NVIDIA_FALLBACK_MODEL") or "moonshotai/kimi-k3.1-pro"
        ).strip(),
        nvidia_fallback_model_2=(
            os.getenv("NVIDIA_FALLBACK_MODEL_2") or "nvidia/nemotron-3.5-lightning-30b-a3b"
        ).strip(),
        llm_timeout=_float(os.getenv("LLM_TIMEOUT"), 90.0),
        llm_max_retries=_int(os.getenv("LLM_MAX_RETRIES"), 2),
        llm_max_tokens=_int(os.getenv("LLM_MAX_TOKENS"), 2500),
        llm_disable_thinking=_bool(os.getenv("LLM_DISABLE_THINKING"), True),
        token_limit=_int(os.getenv("CONTEXT_TOKEN_LIMIT"), 500_000),
        tgstat_token=(os.getenv("TGSTAT_API_TOKEN") or "").strip(),
        min_subscribers=_int(os.getenv("MIN_SUBSCRIBERS"), 300),
        target_leads=_int(os.getenv("TARGET_LEADS"), 10),
        time_limit_minutes=_int(os.getenv("TIME_LIMIT_MINUTES"), 180),
        max_concurrent_sessions=_int(os.getenv("MAX_CONCURRENT_SESSIONS"), 3),
        followup_min_hours=_float(os.getenv("FOLLOWUP_MIN_HOURS"), 24.0),
        followup_max_hours=_float(os.getenv("FOLLOWUP_MAX_HOURS"), 48.0),
        dead_after_days=_float(os.getenv("DEAD_AFTER_DAYS"), 5.0),
        scheduler_interval=_float(os.getenv("SCHEDULER_INTERVAL"), 30.0),
        dry_run=_bool(os.getenv("DRY_RUN"), False),
        host=(os.getenv("HOST") or "127.0.0.1").strip(),
        port=_int(os.getenv("PORT"), 8787),
    )
    settings.ensure_dirs()
    settings.accounts = _load_accounts(settings)

    for key, value in (overrides or {}).items():
        if hasattr(settings, key):
            setattr(settings, key, value)
    if settings.accounts is None:
        settings.accounts = []
    return settings
