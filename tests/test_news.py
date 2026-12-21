# -*- coding: utf-8 -*-
from mega_invest.data import DataError
from mega_invest.instruments import get_instrument
from mega_invest.news import (
    KOMMERSANT_RSS,
    RBK_RSS,
    NewsService,
    _keyword_hits,
    _match_words,
    parse_rss,
    score_text,
)


def _rss(items: list[tuple[str, str, str]]) -> str:
    parts = ['<?xml version="1.0" encoding="UTF-8"?><rss version="2.0"><channel><title>Test</title>']
    for title, desc, date in items:
        parts.append(f"<item><title>{title}</title><link>https://example.org/news</link>"
                     f"<description><![CDATA[{desc}]]></description><pubDate>{date}</pubDate></item>")
    parts.append("</channel></rss>")
    return "".join(parts)


class FakeHttp:
    def __init__(self, feeds: dict[str, str], fail_urls: set[str] | None = None):
        self.feeds = feeds
        self.fail_urls = fail_urls or set()
        self.calls: list[str] = []

    def get_text(self, url, *, params=None, timeout=None, allow_http_fallback=False, encoding=None):
        self.calls.append(url)
        if url in self.fail_urls:
            raise DataError("timeout")
        return self.feeds.get(url, _rss([]))


def test_score_text_russian_and_english():
    score, pos, neg = score_text("Сбербанк увеличил прибыль и рекордные дивиденды")
    assert pos >= 2 and neg == 0 and score > 0.5
    score, pos, neg = score_text("Убыток, падение и санкции обрушили рынок")
    assert neg >= 2 and pos == 0 and score < -0.5
    score, pos, neg = score_text("Компания не получила прибыль")
    assert neg >= 1 and score < 0
    score, pos, neg = score_text("Stocks rally as earnings beat estimates")
    assert pos >= 2 and score > 0
    score, pos, neg = score_text("Shares plunge after profit warning and downgrade")
    assert neg >= 2 and score < 0
    assert score_text("Погода в Москве без осадков") == (0.0, 0, 0)


def test_parse_rss_plain_and_malformed():
    xml = _rss([("Заголовок один", "Описание", "Mon, 21 Dec 2026 10:00:00 +0300")])
    items = parse_rss(xml, "Тест")
    assert len(items) == 1
    assert items[0]["title"] == "Заголовок один"
    assert items[0]["source"] == "Тест"
    # мягкий фолбэк при некорректном XML
    broken = "<rss><channel><item><title>Плохой XML</title><link>http://x</link></item></channel>"
    items = parse_rss(broken, "Тест")
    assert items and items[0]["title"] == "Плохой XML"
    assert parse_rss("", "Тест") == []


def test_keyword_matching_is_token_based():
    words = _match_words(get_instrument("IMOEX"))
    assert _keyword_hits("Индекс Мосбиржи обновил минимум, рынок акций снижается", words) >= 2
    assert _keyword_hits("Китайские ученые представили таблетку от реакции", words) == 0
    assert _keyword_hits("Пашинян прибыл в Россию с визитом", words) == 0
    words = _match_words(get_instrument("SBER"))
    assert _keyword_hits("Сбербанк повысил прогноз по дивидендам", words) >= 1
    assert _keyword_hits("Сбер раскрыл отчетность", words) >= 1
    assert _keyword_hits("Сбережения граждан выросли", words) == 0


def test_news_service_selects_relevant_russian_items():
    rbk = _rss([
        ("Сбербанк повысил прогноз по дивидендам", "Сбербанк ожидает рекордную прибыль", "Mon, 21 Dec 2026 12:00:00 +0300"),
        ("Пашинян прибыл в Россию с визитом", "Политика и переговоры", "Mon, 21 Dec 2026 11:00:00 +0300"),
        ("Газпром увеличил добычу газа", "Газпром нарастил экспорт", "Sun, 20 Dec 2026 10:00:00 +0300"),
    ])
    kom = _rss([
        ("Сбербанк сообщил о росте чистой прибыли", "Сбербанк увеличил прибыль", "Mon, 21 Dec 2026 13:00:00 +0300"),
    ])
    http = FakeHttp({RBK_RSS: rbk, KOMMERSANT_RSS: kom})
    svc = NewsService(http=http, ttl=0)
    res = svc.get_news(get_instrument("SBER"))
    titles = [it["title"] for it in res["items"]]
    assert len(titles) == 2
    assert all("Сбербанк" in t for t in titles)
    assert res["label_key"] == "positive"
    assert res["general_fallback"] is False
    assert "РБК" in res["sources"] and "Коммерсантъ" in res["sources"]
    assert res["errors"] == []


def test_news_service_fallback_only_financial_news():
    rbk = _rss([
        ("Пашинян прибыл в Россию с рабочим визитом", "Премьер-министр прибыл в Санкт-Петербург", "Mon, 21 Dec 2026 12:00:00 +0300"),
        ("UWW обсудит перенос турниров из-за санкций", "Спортивные соревнования", "Mon, 21 Dec 2026 11:00:00 +0300"),
        ("ЦБ оставил курс доллара выше 83 рублей", "Официальный курс валют установлен ЦБ", "Mon, 21 Dec 2026 10:00:00 +0300"),
        ("Индекс Мосбиржи обновил минимум", "Рынок акций снижается", "Mon, 21 Dec 2026 09:00:00 +0300"),
    ])
    http = FakeHttp({RBK_RSS: rbk})
    res = NewsService(http=http, ttl=0).get_news(get_instrument("LKOH"))
    assert res["general_fallback"] is True
    titles = [it["title"] for it in res["items"]]
    assert len(titles) == 2
    assert any("ЦБ" in t for t in titles) and any("Мосбиржи" in t for t in titles)
    assert not any("Пашинян" in t or "UWW" in t for t in titles)


def test_news_service_no_finance_items_returns_empty():
    rbk = _rss([
        ("Пашинян прибыл в Россию с визитом", "Политика", "Mon, 21 Dec 2026 12:00:00 +0300"),
        ("Британский композитор умерла в возрасте 52 лет", "Культура", "Mon, 21 Dec 2026 11:00:00 +0300"),
    ])
    res = NewsService(http=FakeHttp({RBK_RSS: rbk}), ttl=0).get_news(get_instrument("ROSN"))
    assert res["items"] == []
    assert res["count"] == 0
    assert res["label_key"] == "unknown"


def test_news_service_tolerates_feed_failures():
    kom = _rss([("Сбербанк увеличил прибыль", "Рекордные дивиденды Сбербанка", "Mon, 21 Dec 2026 13:00:00 +0300")])
    http = FakeHttp({KOMMERSANT_RSS: kom}, fail_urls={RBK_RSS})
    res = NewsService(http=http, ttl=0).get_news(get_instrument("SBER"))
    assert res["count"] == 1
    assert any("РБК" in e for e in res["errors"])
    assert "Коммерсантъ" in res["sources"]
