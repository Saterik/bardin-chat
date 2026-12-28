"""SQLite persistence layer.

Everything the agent needs between LLM calls lives here or in session
checkpoint files on disk. LLM conversation history is never stored in the DB.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator
from urllib.parse import urlparse

from .niches_seed import NICHE_SEED

JSON_LEAD_FIELDS = {"socials", "products", "sources", "analysis", "raw"}
JSON_SESSION_FIELDS = {"checkpoint"}
JSON_WORKER_FIELDS = {"stats"}
JSON_EVENT_FIELDS = {"data"}

_TRANSLIT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "h", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "sch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def to_iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


def from_iso(value: str | datetime | None) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def now_iso() -> str:
    return to_iso(utcnow()) or ""


def slugify(value: str) -> str:
    text = "".join(_TRANSLIT.get(ch, ch) for ch in (value or "").strip().lower())
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    return text or "niche"


def normalize_username(value: str | None) -> str | None:
    if not value:
        return None
    u = value.strip().lower().lstrip("@")
    for prefix in ("https://", "http://"):
        if u.startswith(prefix):
            u = u[len(prefix):]
    if u.startswith("www."):
        u = u[4:]
    for host in ("t.me/", "telegram.me/"):
        if u.startswith(host):
            u = u[len(host):]
            if u.startswith("s/"):
                u = u[2:]
            break
    u = u.split("?", 1)[0].split("/", 1)[0].strip()
    return u or None


def _py_lower(value: Any) -> Any:
    return value.lower() if isinstance(value, str) else value


def domain_of(url: str | None) -> str | None:
    if not url:
        return None
    try:
        host = (urlparse(url if "://" in url else "https://" + url).hostname or "").lower()
    except ValueError:
        return None
    if host.startswith("www."):
        host = host[4:]
    return host or None


def keys_for_candidate(candidate: dict[str, Any]) -> list[str]:
    """Stable identity keys used for idempotent upsert (no duplicates after resets)."""
    keys: list[str] = []
    tg = normalize_username(candidate.get("tg_username") or candidate.get("username"))
    if tg:
        keys.append(f"tg:{tg}")
    for url in [candidate.get("contact_url"), candidate.get("website"), candidate.get("url")]:
        d = domain_of(url)
        if d and d not in {"t.me", "telegram.me", "vk.com", "youtube.com", "youtu.be", "instagram.com"}:
            keys.append(f"site:{d}")
    if candidate.get("source") and candidate.get("source_id"):
        keys.append(f"src:{candidate['source']}:{candidate['source_id']}")
    # Preserve order, drop duplicates
    return list(dict.fromkeys(keys))


class Database:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.init_schema()
        self.seed_niches()

    # ------------------------------------------------------------------ core
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path), timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 30000")
        conn.create_function("py_lower", 1, _py_lower)
        return conn

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def execute(self, sql: str, params: Iterable[Any] = ()) -> int:
        with self._lock, self.tx() as conn:
            cur = conn.execute(sql, tuple(params))
            return int(cur.lastrowid or 0)

    def executemany(self, sql: str, rows: Iterable[Iterable[Any]]) -> None:
        with self._lock, self.tx() as conn:
            conn.executemany(sql, [tuple(r) for r in rows])

    def query(self, sql: str, params: Iterable[Any] = ()) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                return [dict(r) for r in conn.execute(sql, tuple(params)).fetchall()]
            finally:
                conn.close()

    def query_one(self, sql: str, params: Iterable[Any] = ()) -> dict[str, Any] | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    # ------------------------------------------------------------------ schema
    def init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS niches (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    slug TEXT NOT NULL UNIQUE,
                    name TEXT NOT NULL,
                    kind TEXT NOT NULL DEFAULT 'soft',
                    keywords TEXT NOT NULL DEFAULT '[]',
                    enabled INTEGER NOT NULL DEFAULT 1,
                    sort INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    niche_id INTEGER NOT NULL REFERENCES niches(id),
                    mode TEXT NOT NULL DEFAULT 'full',
                    status TEXT NOT NULL DEFAULT 'running',
                    target_leads INTEGER NOT NULL DEFAULT 10,
                    time_limit_minutes INTEGER NOT NULL DEFAULT 180,
                    tokens_used INTEGER NOT NULL DEFAULT 0,
                    token_limit INTEGER NOT NULL DEFAULT 500000,
                    resets_count INTEGER NOT NULL DEFAULT 0,
                    checkpoint TEXT NOT NULL DEFAULT '{}',
                    summary TEXT NOT NULL DEFAULT '',
                    error TEXT,
                    stop_requested INTEGER NOT NULL DEFAULT 0,
                    started_at TEXT NOT NULL,
                    ended_at TEXT
                );

                CREATE TABLE IF NOT EXISTS leads (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    niche_id INTEGER NOT NULL REFERENCES niches(id),
                    session_id INTEGER REFERENCES sessions(id),
                    name TEXT NOT NULL DEFAULT '',
                    niche_label TEXT NOT NULL DEFAULT '',
                    activity TEXT NOT NULL DEFAULT '',
                    contact_type TEXT NOT NULL DEFAULT 'none',
                    contact_url TEXT,
                    tg_username TEXT,
                    tg_user_id INTEGER,
                    socials TEXT NOT NULL DEFAULT '[]',
                    website TEXT,
                    subscribers INTEGER,
                    products TEXT NOT NULL DEFAULT '[]',
                    sources TEXT NOT NULL DEFAULT '[]',
                    status TEXT NOT NULL DEFAULT 'new',
                    analysis TEXT,
                    message_first TEXT,
                    message_followup TEXT,
                    message_status TEXT NOT NULL DEFAULT 'none',
                    first_touch_at TEXT,
                    followup_due_at TEXT,
                    followup_sent_at TEXT,
                    replied_at TEXT,
                    dead_after TEXT,
                    last_error TEXT,
                    notes TEXT NOT NULL DEFAULT '',
                    raw TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_leads_niche_status ON leads(niche_id, status);
                CREATE INDEX IF NOT EXISTS idx_leads_session ON leads(session_id);
                CREATE INDEX IF NOT EXISTS idx_leads_tg_username ON leads(tg_username);
                CREATE INDEX IF NOT EXISTS idx_leads_status_followup ON leads(status, followup_due_at);

                CREATE TABLE IF NOT EXISTS lead_keys (
                    key TEXT PRIMARY KEY,
                    lead_id INTEGER NOT NULL REFERENCES leads(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_lead_keys_lead ON lead_keys(lead_id);

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    lead_id INTEGER NOT NULL REFERENCES leads(id) ON DELETE CASCADE,
                    session_id INTEGER,
                    direction TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    text TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'draft',
                    account TEXT,
                    tg_message_id INTEGER,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    sent_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_messages_lead ON messages(lead_id);

                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER,
                    lead_id INTEGER,
                    level TEXT NOT NULL DEFAULT 'info',
                    type TEXT NOT NULL,
                    message TEXT NOT NULL,
                    data TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_events_created ON events(id DESC);

                CREATE TABLE IF NOT EXISTS workers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'starting',
                    stats TEXT NOT NULL DEFAULT '{}',
                    last_error TEXT,
                    heartbeat_at TEXT,
                    started_at TEXT NOT NULL,
                    stopped_at TEXT
                );

                CREATE TABLE IF NOT EXISTS accounts (
                    name TEXT PRIMARY KEY,
                    label TEXT NOT NULL DEFAULT '',
                    phone TEXT,
                    status TEXT NOT NULL DEFAULT 'new',
                    warmed INTEGER NOT NULL DEFAULT 0,
                    daily_limit INTEGER NOT NULL DEFAULT 40,
                    sent_today INTEGER NOT NULL DEFAULT 0,
                    sent_date TEXT,
                    hour_window_start TEXT,
                    sent_hour INTEGER NOT NULL DEFAULT 0,
                    hour_limit INTEGER NOT NULL DEFAULT 20,
                    flood_count_today INTEGER NOT NULL DEFAULT 0,
                    flood_date TEXT,
                    pace_multiplier REAL NOT NULL DEFAULT 1.0,
                    cooldown_until TEXT,
                    next_allowed_at TEXT,
                    batch_count INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS context_checkpoints (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    tokens_used INTEGER NOT NULL DEFAULT 0,
                    summary TEXT NOT NULL DEFAULT '',
                    checkpoint TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )
            conn.commit()
        finally:
            conn.close()

    def seed_niches(self) -> None:
        existing = self.query_one("SELECT COUNT(*) AS c FROM niches")
        if existing and existing["c"] > 0:
            return
        now = now_iso()
        with self._lock, self.tx() as conn:
            for i, item in enumerate(NICHE_SEED):
                conn.execute(
                    "INSERT OR IGNORE INTO niches (slug, name, kind, keywords, enabled, sort, created_at) "
                    "VALUES (?, ?, ?, ?, 1, ?, ?)",
                    (
                        item["slug"],
                        item["name"],
                        item["kind"],
                        json.dumps(item["keywords"], ensure_ascii=False),
                        i,
                        now,
                    ),
                )

    # ------------------------------------------------------------------ niches
    def _hydrate_niche(self, row: dict[str, Any]) -> dict[str, Any]:
        row = dict(row)
        try:
            row["keywords"] = json.loads(row.get("keywords") or "[]")
        except ValueError:
            row["keywords"] = []
        row["enabled"] = bool(row.get("enabled"))
        return row

    def list_niches(self, include_stats: bool = True) -> list[dict[str, Any]]:
        rows = self.query("SELECT * FROM niches ORDER BY sort, id")
        niches = [self._hydrate_niche(r) for r in rows]
        if include_stats:
            counts = self.query(
                "SELECT niche_id, status, COUNT(*) AS c FROM leads GROUP BY niche_id, status"
            )
            stats: dict[int, dict[str, int]] = {}
            for row in counts:
                stats.setdefault(row["niche_id"], {})[row["status"]] = row["c"]
            for n in niches:
                st = stats.get(n["id"], {})
                n["stats"] = {
                    "leads": sum(st.values()),
                    "analyzed": st.get("analyzed", 0),
                    "message_ready": st.get("message_ready", 0),
                    "first_touch": st.get("first_touch", 0),
                    "follow_up": st.get("follow_up", 0),
                    "replied": st.get("replied", 0),
                    "sent": st.get("first_touch", 0) + st.get("follow_up", 0)
                    + sum(v for k, v in st.items() if k not in {
                        "new", "analyzed", "message_ready", "first_touch", "follow_up",
                        "replied", "rejected", "dead", "unusable",
                    }),
                    "by_status": st,
                }
        return niches

    def get_niche(self, niche_id: int) -> dict[str, Any] | None:
        row = self.query_one("SELECT * FROM niches WHERE id = ?", (niche_id,))
        return self._hydrate_niche(row) if row else None

    def get_niche_by_slug(self, slug: str) -> dict[str, Any] | None:
        row = self.query_one("SELECT * FROM niches WHERE slug = ?", (slug,))
        return self._hydrate_niche(row) if row else None

    def add_niche(self, name: str, kind: str = "soft", keywords: list[str] | None = None) -> dict[str, Any]:
        name = (name or "").strip()
        if not name:
            raise ValueError("Название ниши не может быть пустым")
        kind = kind if kind in {"hard", "soft"} else "soft"
        base = slugify(name)
        slug = base
        i = 2
        while self.get_niche_by_slug(slug):
            slug = f"{base}-{i}"
            i += 1
        keywords = [k.strip() for k in (keywords or []) if k and k.strip()] or [name]
        max_sort = self.query_one("SELECT COALESCE(MAX(sort), 0) AS m FROM niches")
        niche_id = self.execute(
            "INSERT INTO niches (slug, name, kind, keywords, enabled, sort, created_at) VALUES (?, ?, ?, ?, 1, ?, ?)",
            (slug, name, kind, json.dumps(keywords, ensure_ascii=False), (max_sort["m"] if max_sort else 0) + 1, now_iso()),
        )
        return self.get_niche(niche_id)  # type: ignore[return-value]

    def update_niche(self, niche_id: int, fields: dict[str, Any]) -> dict[str, Any] | None:
        allowed = {"name", "kind", "keywords", "enabled"}
        sets: list[str] = []
        params: list[Any] = []
        for key, value in fields.items():
            if key not in allowed or value is None:
                continue
            if key == "keywords":
                if isinstance(value, str):
                    value = [v.strip() for v in re.split(r"[,\n]", value) if v.strip()]
                value = json.dumps(list(value), ensure_ascii=False)
            elif key == "enabled":
                value = 1 if value else 0
            elif key == "kind":
                value = value if value in {"hard", "soft"} else "soft"
            elif key == "name":
                value = str(value).strip()
                if not value:
                    continue
            sets.append(f"{key} = ?")
            params.append(value)
        if not sets:
            return self.get_niche(niche_id)
        params.append(niche_id)
        self.execute(f"UPDATE niches SET {', '.join(sets)} WHERE id = ?", params)
        return self.get_niche(niche_id)

    def delete_niche(self, niche_id: int) -> tuple[bool, str]:
        leads = self.query_one("SELECT COUNT(*) AS c FROM leads WHERE niche_id = ?", (niche_id,))
        if leads and leads["c"] > 0:
            return False, "В нише уже есть лиды — её можно только отключить"
        sessions = self.query_one("SELECT COUNT(*) AS c FROM sessions WHERE niche_id = ?", (niche_id,))
        if sessions and sessions["c"] > 0:
            return False, "По нише уже есть сессии — её можно только отключить"
        self.execute("DELETE FROM niches WHERE id = ?", (niche_id,))
        return True, "ok"

    # ------------------------------------------------------------------ sessions
    def _hydrate_session(self, row: dict[str, Any] | None) -> dict[str, Any] | None:
        if not row:
            return None
        row = dict(row)
        for f in JSON_SESSION_FIELDS:
            if f in row:
                try:
                    row[f] = json.loads(row[f] or "{}")
                except ValueError:
                    row[f] = {}
        return row

    def create_session(
        self,
        niche_id: int,
        mode: str = "full",
        target_leads: int = 10,
        time_limit_minutes: int = 180,
        token_limit: int = 500_000,
    ) -> dict[str, Any]:
        now = now_iso()
        sid = self.execute(
            "INSERT INTO sessions (niche_id, mode, status, target_leads, time_limit_minutes, token_limit, started_at) "
            "VALUES (?, ?, 'running', ?, ?, ?, ?)",
            (niche_id, mode, target_leads, time_limit_minutes, token_limit, now),
        )
        return self.get_session(sid)  # type: ignore[return-value]

    def get_session(self, session_id: int) -> dict[str, Any] | None:
        row = self.query_one("SELECT * FROM sessions WHERE id = ?", (session_id,))
        return self._hydrate_session(row)

    def list_sessions(self, active_only: bool = False, limit: int = 50) -> list[dict[str, Any]]:
        sql = "SELECT * FROM sessions"
        params: list[Any] = []
        if active_only:
            sql += " WHERE status IN ('running', 'stopping')"
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        return [self._hydrate_session(r) for r in self.query(sql, params)]  # type: ignore[misc]

    def add_session_tokens(self, session_id: int, delta: int) -> None:
        """Atomically add LLM tokens to the session total (shared by all workers)."""
        if delta <= 0:
            return
        self.execute(
            "UPDATE sessions SET tokens_used = tokens_used + ? WHERE id = ?",
            (int(delta), session_id),
        )

    def update_session(self, session_id: int, **fields: Any) -> dict[str, Any] | None:
        allowed = {
            "status", "tokens_used", "resets_count", "checkpoint", "summary", "error",
            "stop_requested", "ended_at", "target_leads", "time_limit_minutes",
        }
        sets: list[str] = []
        params: list[Any] = []
        for key, value in fields.items():
            if key not in allowed:
                continue
            if key == "checkpoint" and not isinstance(value, str):
                value = json.dumps(value, ensure_ascii=False)
            if key == "stop_requested":
                value = 1 if value else 0
            sets.append(f"{key} = ?")
            params.append(value)
        if sets:
            params.append(session_id)
            self.execute(f"UPDATE sessions SET {', '.join(sets)} WHERE id = ?", params)
        return self.get_session(session_id)

    def active_session_for_niche(self, niche_id: int) -> dict[str, Any] | None:
        row = self.query_one(
            "SELECT * FROM sessions WHERE niche_id = ? AND status IN ('running', 'stopping') ORDER BY id DESC LIMIT 1",
            (niche_id,),
        )
        return self._hydrate_session(row)

    def count_active_sessions(self) -> int:
        row = self.query_one("SELECT COUNT(*) AS c FROM sessions WHERE status IN ('running', 'stopping')")
        return int(row["c"]) if row else 0

    def add_context_checkpoint(
        self, session_id: int, role: str, reason: str, tokens_used: int, summary: str, checkpoint: dict[str, Any]
    ) -> int:
        return self.execute(
            "INSERT INTO context_checkpoints (session_id, role, reason, tokens_used, summary, checkpoint, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (session_id, role, reason, tokens_used, summary, json.dumps(checkpoint, ensure_ascii=False), now_iso()),
        )

    def list_context_checkpoints(self, session_id: int, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.query(
            "SELECT * FROM context_checkpoints WHERE session_id = ? ORDER BY id DESC LIMIT ?",
            (session_id, limit),
        )
        for r in rows:
            try:
                r["checkpoint"] = json.loads(r.get("checkpoint") or "{}")
            except ValueError:
                r["checkpoint"] = {}
        return rows

    # ------------------------------------------------------------------ workers
    def _hydrate_worker(self, row: dict[str, Any] | None) -> dict[str, Any] | None:
        if not row:
            return None
        row = dict(row)
        for f in JSON_WORKER_FIELDS:
            try:
                row[f] = json.loads(row.get(f) or "{}")
            except ValueError:
                row[f] = {}
        return row

    def create_worker(self, session_id: int, role: str) -> dict[str, Any]:
        now = now_iso()
        wid = self.execute(
            "INSERT INTO workers (session_id, role, status, stats, heartbeat_at, started_at) "
            "VALUES (?, ?, 'starting', '{}', ?, ?)",
            (session_id, role, now, now),
        )
        return self.get_worker(wid)  # type: ignore[return-value]

    def get_worker(self, worker_id: int) -> dict[str, Any] | None:
        return self._hydrate_worker(self.query_one("SELECT * FROM workers WHERE id = ?", (worker_id,)))

    def update_worker(self, worker_id: int, **fields: Any) -> None:
        allowed = {"status", "stats", "last_error", "heartbeat_at", "stopped_at"}
        sets: list[str] = []
        params: list[Any] = []
        for key, value in fields.items():
            if key not in allowed:
                continue
            if key == "stats" and not isinstance(value, str):
                value = json.dumps(value, ensure_ascii=False)
            sets.append(f"{key} = ?")
            params.append(value)
        if sets:
            params.append(worker_id)
            self.execute(f"UPDATE workers SET {', '.join(sets)} WHERE id = ?", params)

    def list_workers(self, session_id: int | None = None) -> list[dict[str, Any]]:
        if session_id is None:
            rows = self.query("SELECT * FROM workers ORDER BY id DESC LIMIT 200")
        else:
            rows = self.query("SELECT * FROM workers WHERE session_id = ? ORDER BY id", (session_id,))
        return [self._hydrate_worker(r) for r in rows]  # type: ignore[misc]

    # ------------------------------------------------------------------ leads
    def _hydrate_lead(self, row: dict[str, Any] | None) -> dict[str, Any] | None:
        if not row:
            return None
        row = dict(row)
        for f in JSON_LEAD_FIELDS:
            raw = row.get(f)
            if raw is None:
                row[f] = None if f == "analysis" else ([] if f in {"socials", "products", "sources"} else {})
                continue
            if isinstance(raw, str):
                try:
                    row[f] = json.loads(raw)
                except ValueError:
                    row[f] = None if f == "analysis" else ([] if f in {"socials", "products", "sources"} else {})
        return row

    def get_lead(self, lead_id: int) -> dict[str, Any] | None:
        return self._hydrate_lead(self.query_one("SELECT * FROM leads WHERE id = ?", (lead_id,)))

    def find_lead_id_by_keys(self, keys: Iterable[str]) -> int | None:
        keys = list(keys)
        if not keys:
            return None
        placeholders = ",".join("?" for _ in keys)
        row = self.query_one(f"SELECT lead_id FROM lead_keys WHERE key IN ({placeholders}) LIMIT 1", keys)
        return int(row["lead_id"]) if row else None

    def find_lead_by_tg_username(self, username: str | None) -> dict[str, Any] | None:
        u = normalize_username(username)
        if not u:
            return None
        row = self.query_one("SELECT * FROM leads WHERE lower(tg_username) = ? LIMIT 1", (u,))
        if row:
            return self._hydrate_lead(row)
        row = self.query_one(
            "SELECT l.* FROM leads l JOIN lead_keys k ON k.lead_id = l.id WHERE k.key = ? LIMIT 1",
            (f"tg:{u}",),
        )
        return self._hydrate_lead(row)

    def find_lead_by_tg_user_id(self, user_id: int | None) -> dict[str, Any] | None:
        if user_id is None:
            return None
        return self._hydrate_lead(self.query_one("SELECT * FROM leads WHERE tg_user_id = ? LIMIT 1", (user_id,)))

    def create_lead(self, data: dict[str, Any]) -> int:
        now = now_iso()
        fields = {
            "niche_id": data.get("niche_id"),
            "session_id": data.get("session_id"),
            "name": data.get("name") or "",
            "niche_label": data.get("niche_label") or "",
            "activity": data.get("activity") or "",
            "contact_type": data.get("contact_type") or "none",
            "contact_url": data.get("contact_url"),
            "tg_username": normalize_username(data.get("tg_username")),
            "tg_user_id": data.get("tg_user_id"),
            "socials": data.get("socials") or [],
            "website": data.get("website"),
            "subscribers": data.get("subscribers"),
            "products": data.get("products") or [],
            "sources": data.get("sources") or [],
            "status": data.get("status") or "new",
            "analysis": data.get("analysis"),
            "raw": data.get("raw") or {},
            "notes": data.get("notes") or "",
        }
        cols = list(fields.keys()) + ["created_at", "updated_at"]
        vals: list[Any] = []
        for k, v in fields.items():
            if k in JSON_LEAD_FIELDS:
                v = json.dumps(v, ensure_ascii=False)
            vals.append(v)
        vals += [now, now]
        placeholders = ",".join("?" for _ in cols)
        return self.execute(f"INSERT INTO leads ({', '.join(cols)}) VALUES ({placeholders})", vals)

    def add_lead_keys(self, lead_id: int, keys: Iterable[str]) -> None:
        rows = [(k, lead_id) for k in dict.fromkeys(keys) if k]
        if not rows:
            return
        with self._lock, self.tx() as conn:
            conn.executemany("INSERT OR IGNORE INTO lead_keys (key, lead_id) VALUES (?, ?)", rows)

    def lead_keys(self, lead_id: int) -> list[str]:
        rows = self.query("SELECT key FROM lead_keys WHERE lead_id = ?", (lead_id,))
        return [r["key"] for r in rows]

    def upsert_candidate(self, candidate: dict[str, Any], niche_id: int, session_id: int | None) -> tuple[int, bool]:
        """Idempotently create/find a lead from a discovery candidate.

        Returns (lead_id, created). Existing leads are enriched with any new
        metrics/links from the candidate but never duplicated.
        """
        keys = keys_for_candidate(candidate)
        existing_id = self.find_lead_id_by_keys(keys)
        if existing_id is None:
            tg = normalize_username(candidate.get("tg_username"))
            if tg:
                existing = self.find_lead_by_tg_username(tg)
                existing_id = existing["id"] if existing else None
        if existing_id is not None:
            lead = self.get_lead(existing_id)
            if lead:
                updates: dict[str, Any] = {}
                # Merge sources (keep unique by url/title).
                sources = list(lead.get("sources") or [])
                for src in candidate.get("sources") or []:
                    if src and src not in sources:
                        sources.append(src)
                if sources != (lead.get("sources") or []):
                    updates["sources"] = sources
                if candidate.get("subscribers") and not lead.get("subscribers"):
                    updates["subscribers"] = candidate["subscribers"]
                if candidate.get("description") and not lead.get("activity"):
                    updates["activity"] = candidate["description"]
                if candidate.get("url") and not lead.get("website") and candidate.get("source") not in {"tgden", "tgstat"}:
                    updates["website"] = candidate["url"]
                if updates:
                    self.update_lead(existing_id, **updates)
            self.add_lead_keys(existing_id, keys)
            return existing_id, False

        source = candidate.get("source") or "unknown"
        sources = list(candidate.get("sources") or [])
        if not sources:
            src_entry: dict[str, Any] = {"type": source, "title": candidate.get("source_title") or source}
            if candidate.get("url"):
                src_entry["url"] = candidate["url"]
            sources = [src_entry]
        raw = candidate.get("raw") or {}
        raw.setdefault("candidate", {
            "source": source,
            "source_id": candidate.get("source_id"),
            "description": candidate.get("description") or "",
            "url": candidate.get("url"),
            "tg_username": candidate.get("tg_username"),
            "title": candidate.get("name"),
        })
        data = {
            "niche_id": niche_id,
            "session_id": session_id,
            "name": candidate.get("name") or "",
            "niche_label": candidate.get("niche_label") or "",
            "activity": candidate.get("description") or "",
            "tg_username": candidate.get("tg_username"),
            "contact_type": "none",
            "socials": candidate.get("socials") or [],
            "website": candidate.get("website") or (candidate.get("url") if source not in {"tgden", "tgstat"} else None),
            "subscribers": candidate.get("subscribers"),
            "products": [],
            "sources": sources,
            "status": "new",
            "raw": raw,
        }
        lead_id = self.create_lead(data)
        self.add_lead_keys(lead_id, keys)
        return lead_id, True

    def update_lead(self, lead_id: int, **fields: Any) -> dict[str, Any] | None:
        allowed = {
            "niche_id", "session_id", "name", "niche_label", "activity", "contact_type",
            "contact_url", "tg_username", "tg_user_id", "socials", "website", "subscribers",
            "products", "sources", "status", "analysis", "message_first", "message_followup",
            "message_status", "first_touch_at", "followup_due_at", "followup_sent_at",
            "replied_at", "dead_after", "last_error", "notes", "raw",
        }
        sets: list[str] = []
        params: list[Any] = []
        for key, value in fields.items():
            if key not in allowed:
                continue
            if key in JSON_LEAD_FIELDS and value is not None and not isinstance(value, str):
                value = json.dumps(value, ensure_ascii=False)
            if key == "tg_username":
                value = normalize_username(value)
            sets.append(f"{key} = ?")
            params.append(value)
        if sets:
            sets.append("updated_at = ?")
            params.append(now_iso())
            params.append(lead_id)
            self.execute(f"UPDATE leads SET {', '.join(sets)} WHERE id = ?", params)
        return self.get_lead(lead_id)

    def list_leads(
        self,
        niche_id: int | None = None,
        status: str | None = None,
        q: str | None = None,
        session_id: int | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        where: list[str] = []
        params: list[Any] = []
        if niche_id is not None:
            where.append("niche_id = ?")
            params.append(niche_id)
        if status:
            where.append("status = ?")
            params.append(status)
        if session_id is not None:
            where.append("session_id = ?")
            params.append(session_id)
        if q:
            where.append(
                "(py_lower(name) LIKE ? OR py_lower(activity) LIKE ? OR py_lower(tg_username) LIKE ? "
                "OR py_lower(contact_url) LIKE ?)"
            )
            like = f"%{q.strip().lower()}%"
            params += [like, like, like, like]
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        total_row = self.query_one(f"SELECT COUNT(*) AS c FROM leads{clause}", params)
        rows = self.query(
            f"SELECT * FROM leads{clause} ORDER BY id DESC LIMIT ? OFFSET ?",
            params + [limit, offset],
        )
        return [self._hydrate_lead(r) for r in rows], int(total_row["c"]) if total_row else 0  # type: ignore[misc]

    def count_leads_by_status(self, niche_id: int | None = None, session_id: int | None = None) -> dict[str, int]:
        where: list[str] = []
        params: list[Any] = []
        if niche_id is not None:
            where.append("niche_id = ?")
            params.append(niche_id)
        if session_id is not None:
            where.append("session_id = ?")
            params.append(session_id)
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        rows = self.query(f"SELECT status, COUNT(*) AS c FROM leads{clause} GROUP BY status", params)
        return {r["status"]: int(r["c"]) for r in rows}

    def session_leads(self, session_id: int) -> list[dict[str, Any]]:
        rows = self.query("SELECT * FROM leads WHERE session_id = ? ORDER BY id", (session_id,))
        return [self._hydrate_lead(r) for r in rows]  # type: ignore[misc]

    def next_lead_by_status(self, status: str, niche_id: int | None = None, contact_type: str | None = None) -> dict[str, Any] | None:
        where = ["status = ?"]
        params: list[Any] = [status]
        if niche_id is not None:
            where.append("niche_id = ?")
            params.append(niche_id)
        if contact_type is not None:
            where.append("contact_type = ?")
            params.append(contact_type)
        row = self.query_one(
            f"SELECT * FROM leads WHERE {' AND '.join(where)} ORDER BY id ASC LIMIT 1", params
        )
        return self._hydrate_lead(row)

    def leads_due_followup(self, now: datetime, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.query(
            "SELECT * FROM leads WHERE status = 'first_touch' AND followup_due_at IS NOT NULL "
            "AND followup_due_at <= ? ORDER BY followup_due_at ASC, id ASC LIMIT ?",
            (to_iso(now), limit),
        )
        return [self._hydrate_lead(r) for r in rows]  # type: ignore[misc]

    def leads_due_dead(self, now: datetime, limit: int = 50) -> list[dict[str, Any]]:
        rows = self.query(
            "SELECT * FROM leads WHERE status = 'follow_up' AND dead_after IS NOT NULL "
            "AND dead_after <= ? ORDER BY dead_after ASC LIMIT ?",
            (to_iso(now), limit),
        )
        return [self._hydrate_lead(r) for r in rows]  # type: ignore[misc]

    def total_tokens_used(self) -> int:
        row = self.query_one("SELECT COALESCE(SUM(tokens_used), 0) AS s FROM sessions")
        return int(row["s"]) if row else 0

    def global_counters(self) -> dict[str, int]:
        leads = self.query_one("SELECT COUNT(*) AS c FROM leads")
        sent = self.query_one("SELECT COUNT(*) AS c FROM messages WHERE direction = 'out' AND status = 'sent'")
        replies = self.query_one("SELECT COUNT(*) AS c FROM messages WHERE direction = 'in'")
        prepared = self.query_one(
            "SELECT COUNT(*) AS c FROM leads WHERE status IN ('message_ready', 'first_touch', 'follow_up', 'replied', "
            "'qualified', 'call_agreed', 'sales_call', 'contract')"
        )
        replied_leads = self.query_one(
            "SELECT COUNT(*) AS c FROM leads WHERE replied_at IS NOT NULL OR status IN "
            "('replied','qualified','call_agreed','sales_call','contract')"
        )
        return {
            "leads": int(leads["c"]) if leads else 0,
            "messages_sent": int(sent["c"]) if sent else 0,
            "replies": int(replies["c"]) if replies else 0,
            "replied_leads": int(replied_leads["c"]) if replied_leads else 0,
            "prepared": int(prepared["c"]) if prepared else 0,
            "active_sessions": self.count_active_sessions(),
        }

    # ------------------------------------------------------------------ messages
    def add_message(
        self,
        lead_id: int,
        direction: str,
        kind: str,
        text: str,
        *,
        session_id: int | None = None,
        status: str = "draft",
        account: str | None = None,
        tg_message_id: int | None = None,
        error: str | None = None,
        sent_at: str | None = None,
    ) -> int:
        return self.execute(
            "INSERT INTO messages (lead_id, session_id, direction, kind, text, status, account, tg_message_id, error, created_at, sent_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (lead_id, session_id, direction, kind, text, status, account, tg_message_id, error, now_iso(), sent_at),
        )

    def update_message(self, message_id: int, **fields: Any) -> None:
        allowed = {"status", "account", "tg_message_id", "error", "sent_at", "text"}
        sets: list[str] = []
        params: list[Any] = []
        for key, value in fields.items():
            if key in allowed:
                sets.append(f"{key} = ?")
                params.append(value)
        if sets:
            params.append(message_id)
            self.execute(f"UPDATE messages SET {', '.join(sets)} WHERE id = ?", params)

    def list_messages(self, lead_id: int) -> list[dict[str, Any]]:
        return self.query("SELECT * FROM messages WHERE lead_id = ? ORDER BY id ASC", (lead_id,))

    def has_message(self, lead_id: int, kind: str, direction: str = "out") -> bool:
        row = self.query_one(
            "SELECT id FROM messages WHERE lead_id = ? AND kind = ? AND direction = ? ORDER BY id DESC LIMIT 1",
            (lead_id, kind, direction),
        )
        return bool(row)

    # ------------------------------------------------------------------ events
    def log(
        self,
        session_id: int | None,
        lead_id: int | None,
        event_type: str,
        message: str,
        level: str = "info",
        data: dict[str, Any] | None = None,
    ) -> int:
        return self.execute(
            "INSERT INTO events (session_id, lead_id, level, type, message, data, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (session_id, lead_id, level, event_type, message, json.dumps(data or {}, ensure_ascii=False), now_iso()),
        )

    def list_events(
        self,
        limit: int = 80,
        session_id: int | None = None,
        lead_id: int | None = None,
        min_level: str | None = None,
    ) -> list[dict[str, Any]]:
        where: list[str] = []
        params: list[Any] = []
        if session_id is not None:
            where.append("session_id = ?")
            params.append(session_id)
        if lead_id is not None:
            where.append("lead_id = ?")
            params.append(lead_id)
        if min_level in {"warn", "error"}:
            levels = ["warn", "error"] if min_level == "warn" else ["error"]
            where.append(f"level IN ({','.join('?' for _ in levels)})")
            params += levels
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        rows = self.query(f"SELECT * FROM events{clause} ORDER BY id DESC LIMIT ?", params + [limit])
        for r in rows:
            try:
                r["data"] = json.loads(r.get("data") or "{}")
            except ValueError:
                r["data"] = {}
        return rows

    # ------------------------------------------------------------------ accounts
    def ensure_account(
        self,
        name: str,
        *,
        label: str = "",
        phone_masked: str = "",
        warmed: bool = False,
        daily_limit: int = 40,
    ) -> dict[str, Any]:
        existing = self.get_account(name)
        if existing:
            return existing
        self.execute(
            "INSERT INTO accounts (name, label, phone, status, warmed, daily_limit, updated_at) "
            "VALUES (?, ?, ?, 'new', ?, ?, ?)",
            (name, label or name, phone_masked, 1 if warmed else 0, daily_limit, now_iso()),
        )
        return self.get_account(name)  # type: ignore[return-value]

    def get_account(self, name: str) -> dict[str, Any] | None:
        row = self.query_one("SELECT * FROM accounts WHERE name = ?", (name,))
        if row:
            row["warmed"] = bool(row.get("warmed"))
        return row

    def list_accounts(self) -> list[dict[str, Any]]:
        rows = self.query("SELECT * FROM accounts ORDER BY name")
        for r in rows:
            r["warmed"] = bool(r.get("warmed"))
        return rows

    def update_account(self, name: str, **fields: Any) -> dict[str, Any] | None:
        allowed = {
            "label", "phone", "status", "warmed", "daily_limit", "sent_today", "sent_date",
            "hour_window_start", "sent_hour", "hour_limit", "flood_count_today", "flood_date",
            "pace_multiplier", "cooldown_until", "next_allowed_at", "batch_count", "last_error",
        }
        sets: list[str] = []
        params: list[Any] = []
        for key, value in fields.items():
            if key not in allowed:
                continue
            if key == "warmed":
                value = 1 if value else 0
            sets.append(f"{key} = ?")
            params.append(value)
        if sets:
            sets.append("updated_at = ?")
            params.append(now_iso())
            params.append(name)
            self.execute(f"UPDATE accounts SET {', '.join(sets)} WHERE name = ?", params)
        return self.get_account(name)

    # ------------------------------------------------------------------ settings
    def get_setting(self, key: str, default: str | None = None) -> str | None:
        row = self.query_one("SELECT value FROM settings WHERE key = ?", (key,))
        return row["value"] if row else default

    def set_setting(self, key: str, value: str) -> None:
        self.execute(
            "INSERT INTO settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )
