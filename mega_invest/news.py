# -*- coding: utf-8 -*-
"""Новости и эвристический анализ тональности (русский/английский) без API-ключей.

Источники: Yahoo Finance RSS (по тикеру), РБК RSS, Коммерсантъ RSS.
Тональность — словарная эвристика с учётом отрицаний; это не LLM и не точная
семантическая оценка, поэтому в интерфейсе она подписана как «эвристика».
"""
from __future__ import annotations

import html
import logging
import math
import re
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

from .instruments import CATEGORY_RU, Instrument

log = logging.getLogger(__name__)

YAHOO_RSS = "https://feeds.finance.yahoo.com/rss/2.0/headline"
RBK_RSS = "https://rssexport.rbc.ru/rbcnews/news/30/full.rss"
KOMMERSANT_RSS = "https://www.kommersant.ru/RSS/news.xml"
BFM_RSS = "https://www.bfm.ru/news.rss"
INTERFAX_RSS = "https://www.interfax.ru/rss.asp"
VEDOMOSTI_RSS = "https://www.vedomosti.ru/rss/rubric/economics"
RU_FEEDS: list[tuple[str, str]] = [
    ("РБК", RBK_RSS),
    ("Коммерсантъ", KOMMERSANT_RSS),
    ("BFM", BFM_RSS),
    ("Интерфакс", INTERFAX_RSS),
    ("Ведомости", VEDOMOSTI_RSS),
]
_FINANCE_FALLBACK_STEMS = (
    "акци", "рын", "индекс", "мосбирж", "рубл", "доллар", "=евро", "=евра", "юан", "нефт",
    "газпром", "золот", "ставк", "ставок", "инфляц", "=цб", "центробанк", "дивиденд",
    "выручк", "убыт", "бирж", "бюджет", "налог", "экспорт", "импорт", "инвест", "фондов",
    "облигац", "кредит", "ипотек", "валют", "тариф", "=цен", "=цена", "=цены", "=цене",
    "=ценой", "ipo", "фрс", "трейдер", "котиров", "биржев", "эмитент", "отчетност", "финанс",
    "топлив", "энерг", "металл", "добыч", "экспортер", "доходн", "расход", "торги", "поставк",
)

POSITIVE_RU = (
    "рост", "рекорд", "прибыл", "увеличил", "увеличен", "подорож", "инвестиц", "дивиденд",
    "стабильн", "поддержк", "позитив", "оптимизм", "восстанов", "укреп", "прорыв", "покупк",
    "бычь", "ралли", "превыс", "улучш", "повыс", "выигра", "успешн", "сильн", "перспектив",
    "оздоров", "высок", "лидер", "спрос", "нараст", "экспанс",
)
NEGATIVE_RU = (
    "паден", "пада", "убыт", "кризис", "снижен", "снижа", "подешев", "санкц", "инфляц",
    "рецесс", "негатив", "пессимизм", "ослаб", "понижен", "понижа", "продаж", "медвеж",
    "обвал", "крах", "спад", "дефолт", "банкрот", "риск", "штраф", "авар", "войн",
    "конфликт", "огранич", "отток", "проблем", "угроз", "расследован", "потер", "ухудш",
    "давлен", "волатильн", "запрет", "приостан", "сокращ", "дорожа", "дешеве", "слабе",
)
POSITIVE_EN = {
    "growth", "grow", "grows", "record", "profit", "profits", "beat", "beats", "upgrade", "upgraded",
    "surge", "surges", "rally", "rallies", "gain", "gains", "rise", "rises", "jump", "jumps",
    "boost", "boosts", "strong", "stronger", "recovery", "optimism", "bullish", "outperform",
    "dividend", "dividends", "buyback", "expansion", "expands", "soar", "soars", "wins", "win",
    "higher", "positive", "upside", "breakout", "demand", "accelerate", "accelerates",
}
NEGATIVE_EN = {
    "fall", "falls", "drop", "drops", "plunge", "plunges", "loss", "losses", "downgrade", "downgraded",
    "weak", "weaker", "recession", "crisis", "sanction", "sanctions", "default", "bankruptcy", "lawsuit",
    "probe", "warning", "warns", "slump", "slumps", "crash", "crashes", "selloff", "bearish", "decline",
    "declines", "tumble", "tumbles", "fraud", "miss", "misses", "fear", "fears", "risk", "risks",
    "pressure", "strike", "war", "conflict", "tariff", "tariffs", "layoff", "layoffs", "halt", "halts",
    "lower", "negative", "downside", "sell-off", "cut", "cuts", "slowdown", "slowing",
}
NEGATIONS = {"не", "ни", "без", "нет", "not", "no", "never", "without", "nor"}
_WORD_RE = re.compile(r"[a-zA-Zа-яА-ЯёЁ0-9\-]+", re.UNICODE)
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def _norm_text(text: str) -> str:
    text = html.unescape(_TAG_RE.sub(" ", text or ""))
    text = text.replace("ё", "е").replace("Ё", "Е").lower()
    return _WS_RE.sub(" ", text).strip()


def score_text(text: str) -> tuple[float, int, int]:
    """Оценивает тональность текста: (полярность −1..1, позитивных совпадений, негативных)."""
    clean = _norm_text(text)
    tokens = _WORD_RE.findall(clean)
    pos = neg = 0
    for i, tok in enumerate(tokens):
        kind = 0
        if re.fullmatch(r"[a-z\-]+", tok):
            if tok in POSITIVE_EN:
                kind = 1
            elif tok in NEGATIVE_EN or tok.replace("-", "") in NEGATIVE_EN:
                kind = -1
        else:
            if any(tok.startswith(stem) for stem in POSITIVE_RU):
                kind = 1
            elif any(tok.startswith(stem) for stem in NEGATIVE_RU):
                kind = -1
            elif tok in POSITIVE_EN:
                kind = 1
            elif tok in NEGATIVE_EN:
                kind = -1
        if kind == 0:
            continue
        prev = tokens[max(0, i - 2):i]
        if any(p in NEGATIONS for p in prev):
            kind = -kind
        if kind > 0:
            pos += 1
        else:
            neg += 1
    hits = pos + neg
    if hits == 0:
        return 0.0, 0, 0
    return (pos - neg) / hits, pos, neg


def sentiment_label(score: float) -> tuple[str, str]:
    if score >= 0.2:
        return "позитивная", "positive"
    if score <= -0.2:
        return "негативная", "negative"
    return "нейтральная", "neutral"


@dataclass
class NewsItem:
    title: str
    source: str
    link: str = ""
    published: str = ""
    score: float = 0.0
    pos_hits: int = 0
    neg_hits: int = 0
    label: str = "нейтральная"
    label_key: str = "neutral"
    relevant: bool = True
    excerpt: str = ""
    _ts: float = field(default=0.0, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title, "source": self.source, "link": self.link, "published": self.published,
            "score": round(float(self.score), 3), "pos_hits": self.pos_hits, "neg_hits": self.neg_hits,
            "label": self.label, "label_key": self.label_key, "relevant": self.relevant,
            "excerpt": self.excerpt[:300],
        }


def _parse_date(raw: str) -> tuple[str, float]:
    raw = (raw or "").strip()
    if not raw:
        return "", 0.0
    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone().strftime("%d.%m.%Y %H:%M"), dt.timestamp()
    except Exception:
        pass
    for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S", "%d.%m.%Y %H:%M"):
        try:
            dt = datetime.strptime(raw.replace("Z", "+0000") if fmt.endswith("%z") else raw, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone().strftime("%d.%m.%Y %H:%M"), dt.timestamp()
        except Exception:
            continue
    return raw[:40], 0.0


def _xml_text(node: ET.Element, tag: str) -> str:
    child = node.find(tag)
    if child is None:
        return ""
    return html.unescape(_TAG_RE.sub(" ", "".join(child.itertext()))).strip()


def parse_rss(xml_text: str, source: str) -> list[dict[str, Any]]:
    """Разбирает RSS 2.0 (и простой Atom) в список словарей."""
    items: list[dict[str, Any]] = []
    if not xml_text or not xml_text.strip():
        return items
    text = xml_text.lstrip("\ufeff \t\r\n")
    root: ET.Element | None = None
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        # Мягкий фолбэк: вытаскиваем <item> регулярным выражением
        for m in re.finditer(r"<item\b.*?</item>", text, flags=re.S | re.I):
            chunk = m.group(0)

            def grab(tag: str) -> str:
                mm = re.search(rf"<{tag}\b[^>]*>(.*?)</{tag}>", chunk, flags=re.S | re.I)
                if not mm:
                    return ""
                val = mm.group(1).strip()
                cdata = re.match(r"^<!\[CDATA\[(.*?)\]\]>$", val, flags=re.S)
                return html.unescape(_TAG_RE.sub(" ", cdata.group(1) if cdata else val)).strip()

            items.append({
                "title": grab("title"), "link": grab("link") or grab("guid"),
                "description": grab("description"), "pub_date": grab("pubDate"),
                "source": source,
            })
        return items
    for node in root.findall(".//item"):
        items.append({
            "title": _xml_text(node, "title"),
            "link": _xml_text(node, "link") or _xml_text(node, "guid"),
            "description": _xml_text(node, "description"),
            "pub_date": _xml_text(node, "pubDate") or _xml_text(node, "date"),
            "source": source,
        })
    if not items:
        # Atom fallback
        for entry in root.findall(".//{http://www.w3.org/2005/Atom}entry"):
            title = entry.findtext("{http://www.w3.org/2005/Atom}title") or ""
            link_el = entry.find("{http://www.w3.org/2005/Atom}link")
            link = link_el.attrib.get("href", "") if link_el is not None else ""
            desc = entry.findtext("{http://www.w3.org/2005/Atom}summary") or ""
            pub = entry.findtext("{http://www.w3.org/2005/Atom}updated") or ""
            items.append({"title": title.strip(), "link": link, "description": desc.strip(), "pub_date": pub, "source": source})
    return items


def _is_russian_asset(instrument: Instrument) -> bool:
    return (
        instrument.category == CATEGORY_RU
        or instrument.source in ("moex", "cbr")
        or "RUB" in instrument.ticker.upper()
        or instrument.currency == "RUB"
    )


def _match_words(instrument: Instrument) -> list[str]:
    """Ключевые слова для фильтрации новостей.

    Используем только явно заданные основы (news_keywords), чтобы общие слова
    вроде «российский» или «индекс» не притягивали политику и нерелевантные статьи.
    Синтаксис: ``=слово`` — точное совпадение токена; ``основа`` (кириллица) —
    совпадение начала токена; ``часть1 часть2`` — все части должны встретиться
    в заголовке/описании (в любом порядке); латиница/цифры — точное совпадение.
    """
    words: list[str] = []
    for k in instrument.news_keywords:
        w = k.replace("ё", "е").lower().strip()
        if w.startswith("="):
            w = "=" + w[1:].strip()
        if len(w.replace("=", "")) >= 3 and w not in words:
            words.append(w)
    if not words:
        base = instrument.ticker.replace(".ME", "").replace("-USD", "").lower()
        if re.fullmatch(r"[a-z0-9^=.\-]{3,}", base):
            words.append(base.strip("^=.-"))
        for w in re.split(r"[^a-zA-Zа-яА-Я0-9]+", instrument.name.lower()):
            if len(w) >= 5 and w not in words and w not in ("индекс", "россия", "российский", "мировой"):
                words.append(w)
    return words


def _keyword_hits(text: str, words: list[str]) -> int:
    """Сколько ключевых слов сработало в тексте (токенизированное совпадение)."""
    tokens = _WORD_RE.findall(_norm_text(text))
    if not tokens:
        return 0
    hits = 0
    for kw in words:
        exact = kw.startswith("=")
        raw = kw[1:] if exact else kw
        parts = raw.split()
        if not parts:
            continue
        matched = True
        for part in parts:
            part_exact = exact or part.startswith("=")
            part = part.lstrip("=")
            if part_exact or len(part) < 3 or re.fullmatch(r"[a-z0-9^.\-]+", part):
                found = part in tokens
            else:
                found = any(tok.startswith(part) for tok in tokens)
            if not found:
                matched = False
                break
        if matched:
            hits += 1
    return hits


class NewsService:
    """Загружает и оценивает новости по инструменту; кэширует результат в памяти."""

    def __init__(self, http: Any | None = None, ttl: float = 900.0, max_items: int = 8) -> None:
        if http is None:
            from .data import HttpClient
            # Для RSS-лент важна скорость: без повторов и с короткими таймаутами.
            http = HttpClient(timeout=(4.0, 8.0), retries=0)
        self.http = http
        self.ttl = ttl
        self.max_items = max_items
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._lock = threading.RLock()

    def get_news(self, instrument: Instrument, *, force: bool = False) -> dict[str, Any]:
        key = instrument.ticker
        with self._lock:
            hit = self._cache.get(key)
            if hit and not force and time.monotonic() - hit[0] < self.ttl:
                return hit[1]
        result = self._load(instrument)
        with self._lock:
            self._cache[key] = (time.monotonic(), result)
        return result

    # ------------------------------------------------------------------ #
    def _fetch_feed(self, url: str, source: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        text = self.http.get_text(url, params=params, timeout=(5.0, 10.0))
        return parse_rss(text, source)

    def _load(self, instrument: Instrument) -> dict[str, Any]:
        ru_asset = _is_russian_asset(instrument)
        yahoo_symbol = instrument.yahoo_symbol or instrument.ticker
        errors: list[str] = []
        sources_ok: list[str] = []
        yahoo_items: list[dict[str, Any]] = []
        ru_items: list[dict[str, Any]] = []

        def fetch_yahoo() -> list[dict[str, Any]]:
            params = {"s": yahoo_symbol, "region": "US", "lang": "en-US"}
            return self._fetch_feed(YAHOO_RSS, "Yahoo Finance", params)

        def fetch_feed(url: str, name: str) -> list[dict[str, Any]]:
            return self._fetch_feed(url, name)

        with ThreadPoolExecutor(max_workers=6) as pool:
            # Для российских активов достаточно русскоязычных деловых лент: Yahoo RSS по .ME
            # часто возвращает нерелевантные материалы и отвечает медленно.
            fy = pool.submit(fetch_yahoo) if not ru_asset else None
            fru = [(nm, pool.submit(fetch_feed, url, nm)) for nm, url in RU_FEEDS] if ru_asset else []
            if fy is not None:
                try:
                    yahoo_items = fy.result(timeout=16)
                    if yahoo_items:
                        sources_ok.append("Yahoo Finance")
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"Yahoo Finance: {str(exc)[:90]}")
            for nm, fut in fru:
                try:
                    got = fut.result(timeout=18)
                    if got:
                        sources_ok.append(nm)
                        for it in got:
                            it["_ru_feed"] = True
                        ru_items.extend(got)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{nm}: {str(exc)[:90]}")

        words = _match_words(instrument)
        norm = lambda s: _norm_text(s)  # noqa: E731

        def keyword_hits(text: str) -> int:
            return _keyword_hits(text, words)

        relevant: list[NewsItem] = []
        seen: set[str] = set()

        def add_items(raw_items: list[dict[str, Any]], require_match: bool, from_ru_feed: bool = False) -> None:
            for raw in raw_items:
                title = (raw.get("title") or "").strip()
                if len(title) < 8:
                    continue
                desc = (raw.get("description") or "").strip()
                hits = keyword_hits(title + " " + desc[:240])
                if require_match and hits == 0:
                    continue
                key = re.sub(r"[^a-zа-я0-9]+", "", norm(title))[:90]
                if not key or key in seen:
                    continue
                seen.add(key)
                score, pos, neg = score_text(title + ". " + desc[:300])
                label, label_key = sentiment_label(score)
                pub, ts = _parse_date(raw.get("pub_date") or "")
                relevant.append(NewsItem(
                    title=title, source=str(raw.get("source") or ""), link=(raw.get("link") or "").strip(),
                    published=pub, score=score, pos_hits=pos, neg_hits=neg, label=label, label_key=label_key,
                    relevant=True, excerpt=desc[:300], _ts=ts,
                ))

        if ru_asset:
            # Русскоязычные ленты: сначала релевантные по словам, затем (если мало) — Yahoo по совпадению
            add_items(ru_items, require_match=True)
            add_items(yahoo_items, require_match=True)
        else:
            add_items(yahoo_items, require_match=False)

        general_fallback = False
        if not relevant:
            # Общий финансовый фон: только бизнес-новости, без политики и происшествий.
            fallback_raw = ru_items if ru_asset and ru_items else yahoo_items
            general_fallback = True
            for raw in fallback_raw[:120]:
                title = (raw.get("title") or "").strip()
                if len(title) < 8:
                    continue
                desc = (raw.get("description") or "").strip()
                if ru_asset:
                    probe = norm(title + " " + desc[:200])
                    if _keyword_hits(probe, list(_FINANCE_FALLBACK_STEMS)) == 0:
                        continue
                key = re.sub(r"[^a-zа-я0-9]+", "", norm(title))[:90]
                if not key or key in seen:
                    continue
                seen.add(key)
                score, pos, neg = score_text(title + ". " + desc[:300])
                label, label_key = sentiment_label(score)
                pub, ts = _parse_date(raw.get("pub_date") or "")
                relevant.append(NewsItem(
                    title=title, source=str(raw.get("source") or ""), link=(raw.get("link") or "").strip(),
                    published=pub, score=score, pos_hits=pos, neg_hits=neg, label=label, label_key=label_key,
                    relevant=False, excerpt=desc[:300], _ts=ts,
                ))
                if len(relevant) >= 3:
                    break
        relevant.sort(key=lambda it: it._ts, reverse=True)
        items = relevant[: self.max_items]

        if not items:
            return {
                "items": [], "score": 0.0, "label": "нет данных", "label_key": "unknown", "count": 0,
                "general_fallback": False, "sources": sources_ok, "errors": errors,
                "fetched_at": datetime.now().strftime("%d.%m.%Y %H:%M"), "heuristic": True,
            }

        total_hits = sum(it.pos_hits + it.neg_hits for it in items)
        if total_hits:
            weighted = sum(it.score * (it.pos_hits + it.neg_hits) for it in items) / total_hits
        else:
            weighted = 0.0
        weighted = float(max(-1.0, min(1.0, weighted)))
        pos_n = sum(1 for it in items if it.label_key == "positive")
        neg_n = sum(1 for it in items if it.label_key == "negative")
        if weighted >= 0.15:
            agg_label, agg_key = "позитивный", "positive"
        elif weighted <= -0.15:
            agg_label, agg_key = "негативный", "negative"
        else:
            if pos_n >= 2 and neg_n >= 2:
                agg_label, agg_key = "смешанный", "mixed"
            else:
                agg_label, agg_key = "нейтральный", "neutral"
        return {
            "items": [it.to_dict() for it in items],
            "score": round(weighted, 3),
            "label": agg_label,
            "label_key": agg_key,
            "count": len(items),
            "positive_count": pos_n,
            "negative_count": neg_n,
            "neutral_count": len(items) - pos_n - neg_n,
            "matched_hits": int(total_hits),
            "general_fallback": general_fallback,
            "sources": sources_ok,
            "errors": errors,
            "fetched_at": datetime.now().strftime("%d.%m.%Y %H:%M"),
            "heuristic": True,
        }
