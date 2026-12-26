"""Live end-to-end smoke test: real tgden/DDG/t.me + real LLM + real pipeline.

Usage:
    python scripts/live_smoke.py --niche "Психология" --limit 2 --data-dir data_smoke

It does not send anything to Telegram; it only checks discovery, enrichment,
business analysis and message generation. The data dir is disposable.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.analysis import AnalysisService  # noqa: E402
from app.config import load_settings  # noqa: E402
from app.context import ContextManager  # noqa: E402
from app.db import Database  # noqa: E402
from app.enrichment import Enricher  # noqa: E402
from app.llm import LLMClient  # noqa: E402
from app.messaging import MessageService, validate_first_message  # noqa: E402
from app.pipeline import LeadPipeline, OutreachService  # noqa: E402
from app.ratelimit import SendGate  # noqa: E402
from app.search_service import SearchService  # noqa: E402
from app.sources.http import HttpClient  # noqa: E402
from app.sources.websearch import DuckDuckGoSource  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--niche", default="Психология")
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--data-dir", default="data_smoke")
    parser.add_argument("--no-llm", action="store_true")
    args = parser.parse_args()

    settings = load_settings(data_dir=(ROOT / args.data_dir))
    if args.no_llm:
        settings.nvidia_api_key = ""
    if not settings.llm_configured:
        print("WARN: NVIDIA_API_KEY не задан — будет использован базовый режим без LLM")
    settings.ensure_dirs()
    db = Database(settings.db_path)
    niche = db.get_niche_by_slug("psychology") if args.niche == "Психология" else None
    if niche is None:
        niche = next((n for n in db.list_niches() if n["name"].lower() == args.niche.lower()), None)
    if niche is None:
        print(f"Ниша не найдена: {args.niche}")
        return 2
    print(f"Ниша: {niche['name']} (#{niche['id']}), LLM: {settings.nvidia_model if settings.llm_configured else 'off'}")
    session = db.create_session(niche["id"], mode="search", target_leads=args.limit, time_limit_minutes=30, token_limit=settings.token_limit)
    http = HttpClient()
    llm = LLMClient(settings.nvidia_api_key, settings.nvidia_base_url, settings.nvidia_model,
                    timeout=settings.llm_timeout, max_retries=settings.llm_max_retries,
                    max_tokens=settings.llm_max_tokens, disable_thinking=settings.llm_disable_thinking,
                    fallback_model=settings.nvidia_fallback_model,
                    fallback_model_2=settings.nvidia_fallback_model_2)
    websearch = DuckDuckGoSource(http)
    search = SearchService(db, http, settings, websearch=websearch)
    enricher = Enricher(db, http, settings, websearch)
    analysis = AnalysisService(db, settings)
    messages = MessageService(db, settings)
    outreach = OutreachService(db, settings, runtime=None, gate=SendGate(db, settings))
    pipeline = LeadPipeline(db, settings, enricher, analysis, messages, outreach)
    ctx = ContextManager(db, settings, session["id"], "searcher", llm)
    cursor: dict = {}

    started = time.time()
    created, exhausted = search.discover_batch(
        niche["id"], session["id"], limit=args.limit, cursor=cursor, ctx=ctx
    )
    print(f"Discovery: создано лидов {len(created)}, источники исчерпаны={exhausted}, за {time.time() - started:.1f}с")
    if not created:
        print("Лиды не найдены — проверьте доступность источников.")
        return 1

    processed = 0
    for lead_id in created:
        lead = db.get_lead(lead_id)
        print(f"\n--- Лид #{lead_id}: {lead['name']} (@{lead.get('tg_username')}) ---")
        t = time.time()
        try:
            updated = pipeline.process_new_lead(lead_id, ctx)
        except Exception as exc:  # noqa: BLE001
            print(f"Ошибка обработки: {type(exc).__name__}: {exc}")
            continue
        print(f"Обработка за {time.time() - t:.1f}с. Статус: {updated['status']}")
        print(f"Контакт: {updated['contact_type']} {updated['contact_url']}")
        print(f"Имя: {updated['name']} | подписчики: {updated['subscribers']} | сайт: {updated.get('website')}")
        print(f"Соцсети: {[(s.get('type'), s.get('url'), s.get('followers')) for s in updated.get('socials', [])]}")
        print(f"Продукты: {[(p.get('name'), p.get('price')) for p in updated.get('products', [])]}")
        if updated.get("analysis"):
            a = updated["analysis"]
            print(f"Анализ (fallback={a.get('meta', {}).get('fallback')}):")
            print("  Факты:", [f.get("claim") for f in a.get("facts", [])][:3])
            print("  Гипотезы:", [h.get("claim") for h in a.get("hypotheses", [])][:2])
            print("  Точки роста:", a.get("growth_points"))
            print("  Услуги:", a.get("services_we_offer"))
        if updated.get("contact_type") != "none":
            t = time.time()
            try:
                ctx_m = ContextManager(db, settings, session["id"], "outreach", llm)
                updated = messages.generate_first_message(lead_id, ctx_m, force=True)
                print(f"Сообщение за {time.time() - t:.1f}с ({len(updated['message_first'])} символов), статус: {updated['status']}")
                print("-----")
                print(updated["message_first"])
                print("-----")
                print("Валидация:", validate_first_message(updated["message_first"], updated))
                ctx_m.reset_manual("Продолжить со следующего лида")
            except Exception as exc:  # noqa: BLE001
                print(f"Ошибка подготовки сообщения: {type(exc).__name__}: {exc}")
        processed += 1
        ctx.complete_subtask("Продолжи со следующим лида")

    print(f"\nГотово: обработано {processed} из {len(created)} за {time.time() - started:.1f}с. "
          f"Токенов: {db.get_session(session['id'])['tokens_used']}")
    return 0 if processed else 1


if __name__ == "__main__":
    sys.exit(main())
