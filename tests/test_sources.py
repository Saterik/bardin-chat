from __future__ import annotations

import json

import httpx
import pytest

from app.enrichment import (
    Enricher,
    classify_url,
    clean_name,
    extract_prices,
    extract_urls,
    is_relevant_result,
    search_name,
    significant_name_tokens,
)
from app.sources.common import SourceError
from app.sources.http import HttpClient
from app.sources.infohit import parse_infohit_search
from app.sources.tgden import TgdenSource
from app.sources.tgstat import TgstatSource
from app.sources.tme import fetch_tme, parse_count, parse_tme_page, tme_username_from_url
from app.sources.websearch import DuckDuckGoSource, parse_ddg_html, parse_yahoo_html

CHANNEL_HTML = """
<html><head>
<meta property="og:title" content="Психолог Марк Бартон">
<meta property="og:description" content="Канал психолога Марка Бартона. Связь: @barton_dm">
</head><body>
<div class="tgme_channel_info">
  <div class="tgme_channel_info_header_title"><span dir="auto">Психолог Марк Бартон</span></div>
  <div class="tgme_channel_info_counters">
    <div class="tgme_channel_info_counter"><span class="counter_value">5.4K</span> <span class="counter_type">subscribers</span></div>
    <div class="tgme_channel_info_counter"><span class="counter_value">108</span> <span class="counter_type">photos</span></div>
  </div>
  <div class="tgme_channel_info_description">Канал психолога. Личный блог: https://t.me/mindvestor</div>
</div>
<div class="tgme_widget_message" data-post="markbarton_mb/10">
  <div class="tgme_widget_message_text">Новый выпуск про отношения. Пишите @barton_dm</div>
  <time datetime="2026-12-01T10:00:00+00:00"></time>
  <span class="tgme_widget_message_views">1.2K</span>
</div>
<div class="tgme_widget_message" data-post="markbarton_mb/11">
  <div class="tgme_widget_message_text">Сайт: https://barton.ru и <a href="https://t.me/barton_dm">@barton_dm</a></div>
</div>
</body></html>
"""

DEAD_HTML = """
<html><head><meta property="og:title" content="Telegram – a new era of messaging"></head>
<body><div class="tgme_page_title"></div></body></html>
"""

USER_HTML = """
<html><head><meta property="og:title" content="Andrei Chaplyuk">
<meta property="og:description" content="Финансовый советник. Блог: https://t.me/mindvestor"></head>
<body><div class="tgme_page_title"><span>Andrei Chaplyuk</span></div>
<div class="tgme_page_extra">@achaplyuk</div>
<a class="tgme_page_action" href="tg://resolve?domain=achaplyuk">Send Message</a></body></html>
"""

BOT_HTML = """
<html><head><meta property="og:title" content="Helper Bot"></head>
<body><div class="tgme_page_title">Helper Bot</div><div class="tgme_page_extra">@helper_bot</div>
<a class="tgme_page_action">Send Message</a></body></html>
"""


def test_parse_count():
    assert parse_count("9.62M") == 9_620_000
    assert parse_count("5 400") == 5400
    assert parse_count("5,4 тыс.") == 5400
    assert parse_count("1.2K") == 1200
    assert parse_count("12 345 678") == 12_345_678
    assert parse_count("1,1 млн") == 1_100_000
    assert parse_count("9 619 474 subscribers") == 9_619_474
    assert parse_count("") is None
    assert parse_count("нет данных") is None


def test_parse_tme_channel_page():
    p = parse_tme_page(CHANNEL_HTML, "markbarton_mb")
    assert p.is_alive and p.kind == "channel"
    assert p.title == "Психолог Марк Бартон"
    assert p.subscribers == 5400
    assert len(p.posts) == 2
    assert "barton_dm" in p.mentions and "mindvestor" in p.mentions
    assert p.posts[0]["date"] == "2026-12-01T10:00:00+00:00"
    assert any("barton.ru" in u for u in p.links)
    assert p.posts_text


def test_parse_tme_dead_user_bot():
    dead = parse_tme_page(DEAD_HTML, "nobody_here_zzz")
    assert dead.kind == "dead" and not dead.is_alive
    user = parse_tme_page(USER_HTML, "achaplyuk")
    assert user.kind == "user" and user.is_alive and user.title == "Andrei Chaplyuk"
    assert user.subscribers is None
    bot = parse_tme_page(BOT_HTML, "helper_bot")
    assert bot.kind == "bot" and bot.is_alive


def test_tme_username_from_url():
    assert tme_username_from_url("https://t.me/achaplyuk") == "achaplyuk"
    assert tme_username_from_url("https://t.me/s/mindvestor") == "mindvestor"
    assert tme_username_from_url("https://telegram.me/durov/123") == "durov"
    assert tme_username_from_url("https://t.me/+invitehash") is None
    assert tme_username_from_url("https://example.com/achaplyuk") is None
    assert tme_username_from_url("https://t.me/joinchat/abc") is None


def test_fetch_tme_falls_back_to_profile_page():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/s/achaplyuk":
            return httpx.Response(200, text="<html><head><meta property='og:title' content='Telegram – a new era of messaging'></head></html>")
        if request.url.path == "/achaplyuk":
            return httpx.Response(200, text=USER_HTML)
        return httpx.Response(404)

    http = HttpClient(transport=httpx.MockTransport(handler), sleep=lambda s: None)
    p = fetch_tme(http, "achaplyuk")
    assert p.kind == "user" and p.is_alive
    dead = fetch_tme(http, "nobody_here_zzz")
    assert dead.kind == "dead" and not dead.is_alive


def test_tgden_source_parses_catalog_and_filters_private():
    payload = {
        "items": [
            {
                "id": "uuid-1", "entity_type": "channel", "title": "Психолог Марк Бартон",
                "username": "markbarton_mb", "description_ai_summary": "Канал психолога",
                "subscribers_count": 86000, "is_private": False, "categories": ["health"], "language": ["ru"],
            },
            {"id": "uuid-2", "title": "Закрытый", "username": "private_x", "is_private": True},
            {"id": "uuid-3", "title": "Без юзернейма", "username": "", "is_private": False},
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "tgden.com"
        assert request.url.params["q"] == "психология"
        assert request.url.params["type"] == "channel"
        return httpx.Response(200, json=payload)

    http = HttpClient(transport=httpx.MockTransport(handler), sleep=lambda s: None)
    src = TgdenSource(http, min_interval=0.0, sleep=lambda s: None)
    cands = src.search("психология", limit=10)
    assert len(cands) == 1
    c = cands[0]
    assert c.source == "tgden" and c.tg_username == "markbarton_mb"
    assert c.subscribers == 86000 and c.name == "Психолог Марк Бартон"
    assert c.raw["tgden"]["id"] == "uuid-1"


def test_tgden_hourly_limit():
    calls = {"n": 0}
    clock = {"t": 1000.0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json={"items": []})

    http = HttpClient(transport=httpx.MockTransport(handler), sleep=lambda s: None)
    src = TgdenSource(http, min_interval=0.0, hourly_limit=2, clock=lambda: clock["t"], sleep=lambda s: None)
    src.search("a")
    src.search("b")
    with pytest.raises(SourceError):
        src.search("c")
    clock["t"] += 3601
    assert src.search("c") == []


def test_tgstat_source_requires_token_and_parses():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["token"] == "secret-token"
        return httpx.Response(200, json={"status": "ok", "response": {"items": [
            {"id": 1, "username": "trader_x", "title": "Трейдер X", "about": "Обучение трейдингу", "participants_count": 12000}
        ]}})

    http = HttpClient(transport=httpx.MockTransport(handler), sleep=lambda s: None)
    assert TgstatSource(http, "").search("трейдинг") == []
    src = TgstatSource(http, "secret-token")
    cands = src.search("трейдинг")
    assert len(cands) == 1 and cands[0].tg_username == "trader_x" and cands[0].subscribers == 12000


def test_tgstat_error_does_not_leak_token():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "error", "error": {"code": "access_denied"}})

    http = HttpClient(transport=httpx.MockTransport(handler), sleep=lambda s: None)
    src = TgstatSource(http, "super-secret-token")
    with pytest.raises(SourceError) as exc:
        src.search("x")
    assert "super-secret-token" not in str(exc.value)


DDG_HTML = """
<html><body>
<div class="result result--ad"><a class="result__a" href="https://ads.example.com">Реклама</a></div>
<div class="result results_links">
  <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Ft.me%2Fmindvestor&amp;rut=abc">Telegram: View @mindvestor</a>
  <a class="result__snippet">Андрей Чаплюк — финансовый советник. Telegram-канал @mindvestor</a>
</div>
<div class="result results_links">
  <a class="result__a" href="https://finavigator.ru/">Финансовый Навигатор</a>
  <div class="result__snippet">Клуб и индивидуальное сопровождение.</div>
</div>
</body></html>
"""


def test_parse_ddg_html_decodes_redirects_and_skips_ads():
    results = parse_ddg_html(DDG_HTML)
    assert len(results) == 2
    assert results[0].url == "https://t.me/mindvestor"
    assert "Чаплюк" in results[0].snippet
    assert results[1].url == "https://finavigator.ru/"


YAHOO_HTML = """
<html><body>
<div class="algo algo-ad"><h3><a href="https://ads.example.com">Реклама</a></h3></div>
<div class="algo"><h3><a href="https://r.search.yahoo.com/_ylt=abc/RV=2/RE=123/RO=10/RU=https%3A%2F%2Fmark-barton.com%2F/RK=2/RS=xyz">Марк Бартон — психолог</a></h3>
  <div class="compText">Официальный сайт Марка Бартона.</div></div>
<div class="algo"><h3><a href="https://r.search.yahoo.com/_ylt=abc/RV=2/RE=123/RO=10/RU=https%3A%2F%2Fvk.com%2Fmark_barton/RK=2/RS=xyz">VK</a></h3>
  <p>Марк Бартон | Психолог</p></div>
</body></html>
"""


def test_parse_yahoo_html_decodes_redirects_and_skips_ads():
    results = parse_yahoo_html(YAHOO_HTML)
    assert [r.url for r in results] == ["https://mark-barton.com/", "https://vk.com/mark_barton"]
    assert results[0].title.startswith("Марк Бартон")
    assert "Официальный сайт" in results[0].snippet
    assert results[1].snippet == "Марк Бартон | Психолог"


def test_websearch_prefers_yahoo_and_falls_back_on_errors():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "search.yahoo.com":
            return httpx.Response(200, text=YAHOO_HTML)
        return httpx.Response(200, text="<html></html>")

    http = HttpClient(transport=httpx.MockTransport(handler), sleep=lambda s: None)
    src = DuckDuckGoSource(http, sleep=lambda s: None)
    res = src.search("Марк Бартон психолог")
    assert len(res) == 2 and res[0].url == "https://mark-barton.com/"
    assert calls == ["search.yahoo.com"]  # no fallback needed

    def blocked_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "search.yahoo.com":
            return httpx.Response(500)
        if "duckduckgo.com" in request.url.host:
            return httpx.Response(200, text="<html>Unfortunately, bots use DuckDuckGo too. anomaly</html>")
        if request.url.host == "www.bing.com":
            return httpx.Response(200, text='<html><body><li class="b_algo"><h2><a href="https://barton.ru/">Бартон</a></h2><div class="b_caption"><p>Сайт</p></div></li></body></html>')
        return httpx.Response(404)

    http2 = HttpClient(transport=httpx.MockTransport(blocked_handler), sleep=lambda s: None, max_retries=0)
    src2 = DuckDuckGoSource(http2, sleep=lambda s: None)
    res2 = src2.search("запрос")
    assert len(res2) == 1 and res2[0].url == "https://barton.ru/" and res2[0].snippet == "Сайт"


def test_ddg_source_falls_back_to_lite():
    def handler(request: httpx.Request) -> httpx.Response:
        if "html.duckduckgo.com" in str(request.url):
            return httpx.Response(200, text="<html><body>no results</body></html>")
        return httpx.Response(200, text='<html><body><table><tr><td><a class="result-link" href="https://example.com/a">Example</a></td></tr><tr><td><span class="result-snippet">Snippet</span></td></tr></table></body></html>')

    http = HttpClient(transport=httpx.MockTransport(handler), sleep=lambda s: None)
    src = DuckDuckGoSource(http)
    res = src.search("test")
    assert len(res) == 1 and res[0].url == "https://example.com/a" and res[0].snippet == "Snippet"


INFOHIT_SEARCH_HTML = """
<html><body>
<a href="/company-shkola-amalgama/">Онлайн-школа «Амальгама»</a>
<a href="/company-shkola-amalgama/">Онлайн-школа «Амальгама»</a>
<a href="/company-onlayn-institut-smart-child/">Институт психологии Smart</a>
<a href="/course-something/">Курс</a>
</body></html>
"""


def test_parse_infohit_search():
    cands = parse_infohit_search(INFOHIT_SEARCH_HTML, limit=10)
    assert len(cands) == 2
    assert cands[0].source == "infohit"
    assert cands[0].name == "Онлайн-школа «Амальгама»"
    assert cands[0].url == "https://info-hit.ru/company-shkola-amalgama/"
    assert cands[0].source_id == "shkola-amalgama"


def test_classify_url_and_extract_helpers():
    assert classify_url("https://t.me/achaplyuk/123") == ("telegram", "https://t.me/achaplyuk")
    assert classify_url("https://vk.com/finavigator?w=wall")[0] == "vk"
    assert classify_url("https://www.youtube.com/@achaplyuk")[0] == "youtube"
    assert classify_url("https://barton.ru/courses")[0] == "website"
    assert classify_url("https://tgstat.ru/channel/@x")[0] == "aggregator"
    assert classify_url("https://max.ru/u/abc")[0] == "max"

    urls = extract_urls("Смотрите https://t.me/mindvestor. И сайт finavigator.ru, а также t.me/achaplyuk")
    assert "https://t.me/mindvestor" in urls and "https://t.me/achaplyuk" in urls
    assert "https://finavigator.ru" not in urls  # bare domains without scheme are not links

    prices = extract_prices("Клуб 20 900 ₽ в год, сопровождение от 150 000 руб., курс $99")
    assert any("20 900" in p for p in prices)
    assert any("150 000" in p for p in prices)
    assert any("$99" in p for p in prices)

    assert clean_name("Психолог Марк Бартон 🔑 | Психология") == "Психолог Марк Бартон | Психология"
    assert search_name("Изида Кадырова | Цифровая психология 🔑") == "Изида Кадырова"
    assert search_name("Психолог Марк Бартон") == "Психолог Марк Бартон"


def test_search_result_relevance_filter():
    assert significant_name_tokens("Психолог Марк Бартон") == ["марк", "бартон"]
    assert significant_name_tokens("Онлайн-школа «Амальгама»") == ["амальгама"]
    assert significant_name_tokens("Психолог") == []
    tokens = significant_name_tokens("Психолог Марк Бартон")
    assert is_relevant_result("Марк Бартон — психолог, официальный сайт mark-barton.com", tokens)
    assert not is_relevant_result("Психолог — Википедия. Кто такой психолог", tokens)
    assert not is_relevant_result("Психологи онлайн в Германии - Prusakova.com", tokens)
    assert is_relevant_result("что угодно", [])  # no distinctive tokens -> no filtering


def test_classify_url_ignores_video_links_and_telegram_service():
    assert classify_url("https://vkvideo.ru/video-127791385_456340662")[0] == "aggregator"
    assert classify_url("https://vk.com/video-127791385_456339962")[0] == "other"
    assert classify_url("https://youtu.be/N1Obs_K5hdo")[0] == "other"
    assert classify_url("https://www.youtube.com/watch?v=abc")[0] == "other"
    assert classify_url("https://www.youtube.com/@achaplyuk") == ("youtube", "https://www.youtube.com/@achaplyuk")
    assert classify_url("https://www.instagram.com/p/ABC123/")[0] == "other"
    assert classify_url("https://www.instagram.com/achaplyuk/") == ("instagram", "https://www.instagram.com/achaplyuk")
    assert classify_url("https://t.me/durov")[0] == "other"
    assert classify_url("https://t.me/mark_barton") == ("telegram", "https://t.me/mark_barton")
    assert classify_url("https://max.ru/markbarton") == ("max", "https://max.ru/markbarton")


def test_enricher_fetch_website_follows_internal_pages_and_extracts_prices(settings, db):
    pages = {
        "https://barton.ru/": """
            <html><head><title>Марк Бартон — психолог</title><meta name="description" content="Клуб и консультации"></head>
            <body><h1>Марк Бартон</h1><p>Клуб «Бартон» — 20 900 ₽ в год.</p>
            <a href="/catalog">Курсы и клуб</a><a href="https://t.me/barton_dm">Telegram</a>
            <a href="https://vk.com/barton">VK</a></body></html>""",
        "https://barton.ru/catalog": """
            <html><head><title>Каталог</title></head>
            <body><p>Индивидуальная консультация — 15 000 руб.</p>
            <a href="https://youtube.com/@barton">YouTube</a></body></html>""",
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "broken.example":
            return httpx.Response(404, text="not found")
        return httpx.Response(200, text=pages.get(str(request.url), "not found"))

    http = HttpClient(transport=httpx.MockTransport(handler), sleep=lambda s: None)
    enricher = Enricher(db, http, settings)
    site = enricher.fetch_website("https://barton.ru/")
    assert site is not None
    assert site["title"].startswith("Марк Бартон")
    assert len(site["pages"]) == 2
    assert any("20 900" in p for p in site["prices"])
    assert any("15 000" in p for p in site["prices"])
    assert "https://youtube.com/@barton" in site["links"]
    assert enricher.fetch_website("https://broken.example/") is None
