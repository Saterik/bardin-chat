"""Regenerate first messages for all leads that already have a prepared message.

Usage:
    python scripts/regenerate_messages.py [--status message_ready] [--all-with-message] [--model ...]

Uses the same prompts/examples and validation as the app. Intended for applying
a new message style to leads prepared earlier.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import load_settings  # noqa: E402
from app.context import ContextManager  # noqa: E402
from app.db import Database  # noqa: E402
from app.llm import LLMClient  # noqa: E402
from app.messaging import MessageService, validate_first_message  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--status", default="message_ready")
    parser.add_argument("--all-with-message", action="store_true")
    parser.add_argument("--model", default=None, help="модель для перегенерации (по умолчанию быстрая Lightning)")
    parser.add_argument("--fallback-only", action="store_true", help="без LLM: собрать сообщения шаблоном по фактам карточки")
    parser.add_argument("--niche-id", type=int, default=None)
    args = parser.parse_args()

    settings = load_settings()
    db = Database(settings.db_path)
    model = args.model or settings.nvidia_fallback_model_2 or settings.nvidia_model
    llm = LLMClient(
        "" if args.fallback_only else settings.nvidia_api_key, settings.nvidia_base_url, model,
        timeout=settings.llm_timeout, max_retries=1, max_tokens=settings.llm_max_tokens,
        disable_thinking=settings.llm_disable_thinking,
    )
    service = MessageService(db, settings)

    where = ["status = ?"]
    params: list = [args.status]
    if args.all_with_message:
        where = ["(status = ? OR message_first IS NOT NULL)"]
    if args.niche_id is not None:
        where.append("niche_id = ?")
        params.append(args.niche_id)
    rows = db.query(
        f"SELECT id FROM leads WHERE {' AND '.join(where)} ORDER BY id", params
    )
    print(f"Модель: {'шаблон без LLM' if args.fallback_only else model}. Лидов к перегенерации: {len(rows)}")
    ok_count = 0
    for row in rows:
        lead_id = row["id"]
        lead = db.get_lead(lead_id)
        if not lead or not lead.get("analysis"):
            print(f"#{lead_id}: пропуск (нет анализа)")
            continue
        session_id = lead.get("session_id")
        if not session_id or not db.get_session(session_id):
            print(f"#{lead_id}: пропуск (нет сессии для чекпоинта)")
            continue
        ctx = ContextManager(db, settings, session_id, "outreach", llm)
        try:
            updated = service.generate_first_message(lead_id, ctx, force=True)
            text = updated.get("message_first") or ""
            valid, reason = validate_first_message(text, updated, allow_ty=True)
            events = [e for e in db.list_events(lead_id=lead_id, limit=5) if e["type"] == "message_prepared"]
            source = events[0]["data"].get("source") if events and events[0].get("data") else "?"
            print(f"\n=== #{lead_id} {updated.get('name')} [{updated.get('status')}] len={len(text)} valid={valid} source={source} ===")
            print(text)
            if valid:
                ok_count += 1
        except Exception as exc:  # noqa: BLE001
            print(f"#{lead_id}: ошибка — {type(exc).__name__}: {exc}")
    print(f"\nГотово: {ok_count}/{len(rows)} сообщений обновлено и валидно.")
    return 0 if ok_count == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
