from __future__ import annotations

from app.db import normalize_username, slugify
from app.niches_seed import NICHE_SEED


def test_seed_niches_complete(db):
    niches = db.list_niches()
    assert len(niches) == len(NICHE_SEED) == 42
    assert sum(1 for n in niches if n["kind"] == "hard") == 19
    assert sum(1 for n in niches if n["kind"] == "soft") == 23
    assert all(n["enabled"] for n in niches)
    names = {n["name"] for n in niches}
    assert "Инвестиции" in names and "Психология" in names and "Ретриты и трансформационные путешествия" in names
    # seeding is idempotent
    db.seed_niches()
    assert len(db.list_niches()) == 42


def test_add_update_toggle_delete_niche(db, niche):
    added = db.add_niche("Нутрициология PRO", "hard", ["нутрициолог", "рацион"])
    assert added["slug"].startswith("nutritsiologiya")
    assert added["keywords"] == ["нутрициолог", "рацион"]
    duplicate = db.add_niche("Нутрициология PRO", "soft", None)
    assert duplicate["slug"] != added["slug"]
    assert duplicate["keywords"] == ["Нутрициология PRO"]

    updated = db.update_niche(added["id"], {"enabled": False, "keywords": "нутрициолог, витамины\nБАДы"})
    assert updated["enabled"] is False
    assert updated["keywords"] == ["нутрициолог", "витамины", "БАДы"]

    ok, _ = db.delete_niche(added["id"])
    assert ok is True
    assert db.get_niche(added["id"]) is None

    # A niche with leads cannot be deleted, only disabled.
    db.create_lead({"niche_id": niche["id"], "name": "X", "status": "new"})
    ok, msg = db.delete_niche(niche["id"])
    assert ok is False and "отключить" in msg


def test_slugify_and_normalize_username():
    assert slugify("Продюсирование и запуски") == "prodyusirovanie-i-zapuski"
    assert slugify("   ") == "niche"
    assert normalize_username("@MarkBarton") == "markbarton"
    assert normalize_username("https://t.me/MarkBarton?x=1") == "markbarton"
    assert normalize_username("t.me/achaplyuk/") == "achaplyuk"
    assert normalize_username("") is None


def test_upsert_candidate_is_idempotent(db, niche):
    session = db.create_session(niche["id"])
    candidate = {
        "source": "tgden",
        "source_id": "abc-1",
        "name": "Психолог Марк Бартон",
        "description": "Канал психолога",
        "tg_username": "MarkBarton_MB",
        "subscribers": 86000,
        "url": "https://t.me/MarkBarton_MB",
        "sources": [{"type": "tgden", "title": "tgden", "url": "https://t.me/MarkBarton_MB"}],
    }
    lead_id, created = db.upsert_candidate(candidate, niche["id"], session["id"])
    assert created is True
    # Same expert found again via another source / different case / @ prefix -> no duplicate.
    again = {**candidate, "source": "tgstat", "source_id": "zzz-2", "tg_username": "@markbarton_mb",
             "sources": [{"type": "tgstat", "title": "TGStat", "url": "https://t.me/markbarton_mb"}]}
    lead_id2, created2 = db.upsert_candidate(again, niche["id"], session["id"])
    assert lead_id2 == lead_id and created2 is False
    lead = db.get_lead(lead_id)
    assert {s["type"] for s in lead["sources"]} == {"tgden", "tgstat"}
    assert db.find_lead_by_tg_username("@MARKBARTON_MB")["id"] == lead_id

    # Website-based candidate resolves to the same lead via site domain key.
    web_candidate = {
        "source": "infohit",
        "source_id": "school-x",
        "name": "Школа X",
        "url": "https://info-hit.ru/company-school-x/",
    }
    id_a, created_a = db.upsert_candidate(web_candidate, niche["id"], session["id"])
    assert created_a is True
    assert db.upsert_candidate({**web_candidate, "source_id": "other-id"}, niche["id"], session["id"]) == (id_a, False)

    # Another candidate with the same domain (via website) also maps to the same lead.
    same_site = {
        "source": "websearch", "source_id": "site-x", "name": "Школа X",
        "website": "https://info-hit.ru/company-school-x/?utm=1",
    }
    assert db.upsert_candidate(same_site, niche["id"], session["id"]) == (id_a, False)
    assert len(db.session_leads(session["id"])) == 2


def test_leads_filters_and_counters(db, niche):
    s = db.create_session(niche["id"])
    l1 = db.create_lead({"niche_id": niche["id"], "session_id": s["id"], "name": "Анна", "status": "analyzed", "activity": "Психолог"})
    l2 = db.create_lead({"niche_id": niche["id"], "session_id": s["id"], "name": "Иван", "status": "message_ready", "activity": "Коуч"})
    db.create_lead({"niche_id": niche["id"], "session_id": s["id"], "name": "Пётр", "status": "unusable"})
    items, total = db.list_leads(niche_id=niche["id"], status="analyzed")
    assert total == 1 and items[0]["id"] == l1
    items, total = db.list_leads(q="коуч")
    assert total == 1 and items[0]["id"] == l2
    assert db.count_leads_by_status(session_id=s["id"]) == {"analyzed": 1, "message_ready": 1, "unusable": 1}
    assert db.next_lead_by_status("analyzed", niche["id"])["id"] == l1
    assert db.global_counters()["leads"] == 3
    assert db.global_counters()["prepared"] == 1
    # sessions
    assert db.active_session_for_niche(niche["id"])["id"] == s["id"]
    assert db.count_active_sessions() == 1
    db.update_session(s["id"], status="completed")
    assert db.active_session_for_niche(niche["id"]) is None


def test_events_and_messages(db, niche):
    lead_id = db.create_lead({"niche_id": niche["id"], "name": "Лид"})
    db.log(None, lead_id, "test", "Привет", level="info", data={"a": 1})
    events = db.list_events(lead_id=lead_id)
    assert events[0]["message"] == "Привет" and events[0]["data"] == {"a": 1}
    mid = db.add_message(lead_id, "out", "first", "текст", status="draft")
    db.update_message(mid, status="sent", tg_message_id=42)
    msgs = db.list_messages(lead_id)
    assert msgs[0]["status"] == "sent" and msgs[0]["tg_message_id"] == 42
    assert db.has_message(lead_id, "first")
