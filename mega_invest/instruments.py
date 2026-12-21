# -*- coding: utf-8 -*-
"""База инструментов JB MegaInvest: Россия (MOEX ISS), мир (Yahoo Finance), ЦБ РФ."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Instrument:
    """Описание торгового инструмента.

    source:
        ``moex``  — Московская Биржа (ISS API), резервный источник Yahoo Finance;
        ``yahoo`` — Yahoo Finance (мировые рынки, крипто, сырьё, ETF);
        ``cbr``   — Банк России (XML-динамика курсов), резервный источник Yahoo Finance.
    """

    name: str
    ticker: str
    category: str
    source: str = "yahoo"
    yahoo_symbol: str | None = None
    moex_secid: str | None = None
    moex_board: str = "TQBR"
    moex_is_index: bool = False
    cbr_code: str | None = None
    currency: str = ""
    decimals: int = 2
    news_keywords: tuple[str, ...] = field(default_factory=tuple)

    @property
    def display_ticker(self) -> str:
        return self.ticker

    def keywords(self) -> tuple[str, ...]:
        """Ключевые слова для поиска новостей (имя + тикер + заданные слова)."""
        base = self.ticker.replace(".ME", "").replace("-USD", "").replace("=X", "")
        words = [self.name, base, *self.news_keywords]
        result: list[str] = []
        for w in words:
            w = w.strip()
            if len(w) >= 2 and w.lower() not in {x.lower() for x in result}:
                result.append(w)
        return tuple(result)


CATEGORY_RU = "Российские акции"
CATEGORY_WORLD = "Мировые индексы"
CATEGORY_FX = "Валюты и ставки"
CATEGORY_CRYPTO = "Криптовалюты"
CATEGORY_COMMODITY = "Сырьё и товары"
CATEGORY_ETF = "ETF-фонды"

CATEGORY_ORDER = [
    CATEGORY_RU,
    CATEGORY_WORLD,
    CATEGORY_FX,
    CATEGORY_CRYPTO,
    CATEGORY_COMMODITY,
    CATEGORY_ETF,
]


def _ru(
    ticker: str,
    name: str,
    *,
    is_index: bool = False,
    board: str = "TQBR",
    currency: str = "RUB",
    decimals: int = 2,
    keywords: tuple[str, ...] = (),
    yahoo_symbol: str | None = None,
) -> Instrument:
    return Instrument(
        name=name,
        ticker=ticker,
        category=CATEGORY_RU,
        source="moex",
        yahoo_symbol=yahoo_symbol if yahoo_symbol is not None else (f"{ticker}.ME" if not is_index else None),
        moex_secid=ticker,
        moex_board=board,
        moex_is_index=is_index,
        currency=currency,
        decimals=decimals,
        news_keywords=keywords,
    )


def _y(
    symbol: str,
    name: str,
    category: str,
    currency: str,
    *,
    decimals: int = 2,
    keywords: tuple[str, ...] = (),
) -> Instrument:
    return Instrument(
        name=name,
        ticker=symbol,
        category=category,
        source="yahoo",
        yahoo_symbol=symbol,
        currency=currency,
        decimals=decimals,
        news_keywords=keywords,
    )


_RU_STOCKS: list[Instrument] = [
    _ru(
        "IMOEX",
        "Индекс МосБиржи",
        is_index=True,
        board="SNDX",
        keywords=("мосбирж", "imoex", "рын акци", "фондов рын", "биржев"),
    ),
    _ru("SBER", "Сбербанк ао", keywords=("сбербанк", "=сбер", "=сбера", "=сберу", "=сбером", "sber")),
    _ru("SBERP", "Сбербанк ап", keywords=("сбербанк", "=сбер", "=сбера", "=сберу", "=сбером", "sberp")),
    _ru("GAZP", "Газпром", keywords=("газпром", "gazp")),
    _ru("ROSN", "Роснефть", keywords=("роснефт", "rosn")),
    _ru("LKOH", "Лукойл", keywords=("лукойл", "lkoh")),
    _ru("YDEX", "Яндекс", keywords=("яндекс", "yandex", "ydex")),
    _ru("PLZL", "Полюс Золото", keywords=("полюс", "золотодобыч", "plzl")),
    _ru("GMKN", "Норникель", keywords=("норникел", "=гмк", "gmkn")),
    _ru("MGNT", "Магнит", keywords=("магнит", "mgnt")),
    _ru("TATN", "Татнефть ао", keywords=("татнефт", "tatn")),
    _ru("VTBR", "ВТБ", keywords=("=втб", "vtbr")),
    _ru("CHMF", "Северсталь", keywords=("северстал", "chmf")),
    _ru("MTSS", "МТС", keywords=("=мтс", "mtss")),
    _ru("AFLT", "Аэрофлот", keywords=("аэрофлот", "aflt")),
    _ru("OZON", "Ozon", keywords=("ozon", "озон")),
    _ru("HEAD", "HeadHunter", keywords=("headhunter", "хедхантер", "head")),
    _ru("X5", "ИКС 5 (X5)", keywords=("x5", "икс 5", "пятерочк", "перекрест")),
    _ru("PHOR", "ФосАгро", keywords=("фосагро", "минеральн удобрен", "phor")),
    _ru("NLMK", "НЛМК", keywords=("нлмк", "nlmk")),
    _ru("RTKM", "Ростелеком", keywords=("ростелеком", "rtkm")),
    _ru("MAGN", "ММК", keywords=("=ммк", "magn")),
    _ru("SNGS", "Сургутнефтегаз ао", keywords=("сургутнефтегаз", "sngs")),
    _ru("IRAO", "Интер РАО", keywords=("интер рао", "irao")),
    _ru("MOEX", "Московская Биржа", keywords=("мосбирж", "moex", "московск бирж")),
    _ru("ALRS", "АЛРОСА", keywords=("алрос", "alrs")),
    _ru("BSPB", "Банк Санкт-Петербург", keywords=("банк санкт-петербург", "bspb")),
    _ru("T", "Т-Технологии (ТКС)", keywords=("т-технолог", "тинькофф", "tcs", "=ткс")),
    _ru("RUAL", "РУСАЛ", keywords=("русал", "rual")),
    _ru("POSI", "Positive Technologies", keywords=("positive technologies", "групп позитив", "posi")),
    _ru("RNFT", "РуссНефть", keywords=("русснефт", "rnft")),
]

_WORLD: list[Instrument] = [
    _y("^GSPC", "S&P 500", CATEGORY_WORLD, "USD", keywords=("S&P 500", "sp500")),
    _y("^IXIC", "NASDAQ Composite", CATEGORY_WORLD, "USD", keywords=("NASDAQ", "наздак")),
    _y("^DJI", "Dow Jones", CATEGORY_WORLD, "USD", keywords=("Dow Jones", "доу-джонс")),
    _y("^FTSE", "FTSE 100", CATEGORY_WORLD, "GBP", keywords=("FTSE 100", "футси")),
    _y("^GDAXI", "DAX", CATEGORY_WORLD, "EUR", keywords=("DAX", "дакс")),
    _y("^N225", "Nikkei 225", CATEGORY_WORLD, "JPY", keywords=("Nikkei", "никкей")),
    _y("^HSI", "Hang Seng", CATEGORY_WORLD, "HKD", keywords=("Hang Seng", "ханг сенг")),
    _y("^STOXX50E", "Euro Stoxx 50", CATEGORY_WORLD, "EUR", keywords=("Euro Stoxx", "европейские акции")),
    _y("URTH", "MSCI World ETF", CATEGORY_WORLD, "USD", keywords=("MSCI World", "мировые рынки")),
    _y("^GSPTSE", "S&P/TSX (Канада)", CATEGORY_WORLD, "CAD", keywords=("TSX", "Toronto")),
    _y("^AXJO", "ASX 200 (Австралия)", CATEGORY_WORLD, "AUD", keywords=("ASX 200", "Австралия")),
    _y("^BSESN", "BSE Sensex (Индия)", CATEGORY_WORLD, "INR", keywords=("Sensex", "Индия")),
]

_FX: list[Instrument] = [
    _y("RUB=X", "USD / RUB", CATEGORY_FX, "RUB", decimals=4, keywords=("доллар", "курс доллар", "курс рубл", "валютн", "фрс")),
    _y("EURUSD=X", "EUR / USD", CATEGORY_FX, "USD", decimals=4, keywords=("=евро", "=евра", "=евру", "еврозон", "доллар", "фрс")),
    _y("GBPUSD=X", "GBP / USD", CATEGORY_FX, "USD", decimals=4, keywords=("фунт", "стерлинг", "британск", "=бое")),
    _y("JPY=X", "USD / JPY", CATEGORY_FX, "JPY", decimals=3, keywords=("иен", "япон", "=боя")),
    _y("EURRUB=X", "EUR / RUB", CATEGORY_FX, "RUB", decimals=4, keywords=("=евро", "=евра", "=евру", "курс =евро", "курс рубл", "валютн")),
    Instrument(
        name="CNY / RUB (ЦБ РФ)",
        ticker="CNYRUB",
        category=CATEGORY_FX,
        source="cbr",
        yahoo_symbol="CNYRUB=X",
        cbr_code="R01375",
        currency="RUB",
        decimals=4,
        news_keywords=("юан", "курс юан", "курс рубл", "валютн"),
    ),
    _y("DX-Y.NYB", "Индекс доллара DXY", CATEGORY_FX, "USD", keywords=("индекс доллар", "dxy", "доллар", "фрс")),
    _y("^TNX", "US 10Y Yield", CATEGORY_FX, "%", keywords=("доходнос", "treasury", "гособлигац", "фрс", "ставок", "ставк")),
    _y("^TYX", "US 30Y Yield", CATEGORY_FX, "%", keywords=("доходнос", "treasury", "гособлигац", "фрс", "ставок", "ставк")),
]

_CRYPTO: list[Instrument] = [
    _y("BTC-USD", "Bitcoin", CATEGORY_CRYPTO, "USD", decimals=0, keywords=("bitcoin", "биткоин", "BTC")),
    _y("ETH-USD", "Ethereum", CATEGORY_CRYPTO, "USD", decimals=2, keywords=("ethereum", "эфириум", "ETH")),
    _y("BNB-USD", "BNB", CATEGORY_CRYPTO, "USD", decimals=2, keywords=("BNB", "binance")),
    _y("SOL-USD", "Solana", CATEGORY_CRYPTO, "USD", decimals=2, keywords=("Solana", "SOL")),
    _y("XRP-USD", "Ripple (XRP)", CATEGORY_CRYPTO, "USD", decimals=4, keywords=("Ripple", "XRP")),
    _y("DOGE-USD", "Dogecoin", CATEGORY_CRYPTO, "USD", decimals=5, keywords=("Dogecoin", "доджкоин")),
    _y("ADA-USD", "Cardano", CATEGORY_CRYPTO, "USD", decimals=4, keywords=("Cardano", "ADA")),
    _y("DOT-USD", "Polkadot", CATEGORY_CRYPTO, "USD", decimals=3, keywords=("Polkadot", "DOT")),
]

_COMMODITY: list[Instrument] = [
    _y("BZ=F", "Нефть Brent", CATEGORY_COMMODITY, "USD", keywords=("Brent", "нефть", "баррель")),
    _y("CL=F", "Нефть WTI", CATEGORY_COMMODITY, "USD", keywords=("WTI", "нефть", "баррель")),
    _y("GC=F", "Золото", CATEGORY_COMMODITY, "USD", keywords=("золото", "gold", "драгметалл")),
    _y("SI=F", "Серебро", CATEGORY_COMMODITY, "USD", decimals=3, keywords=("серебро", "silver")),
    _y("HG=F", "Медь", CATEGORY_COMMODITY, "USD", decimals=3, keywords=("медь", "copper")),
    _y("PL=F", "Платина", CATEGORY_COMMODITY, "USD", keywords=("платина", "platinum")),
    _y("PA=F", "Палладий", CATEGORY_COMMODITY, "USD", keywords=("палладий", "palladium")),
    _y("NG=F", "Природный газ", CATEGORY_COMMODITY, "USD", decimals=3, keywords=("природный газ", "natural gas", "газ")),
    _y("ZW=F", "Пшеница", CATEGORY_COMMODITY, "USD", decimals=2, keywords=("пшеница", "wheat", "зерно")),
    _y("URA", "Уран (ETF URA)", CATEGORY_COMMODITY, "USD", keywords=("уран", "uranium", "ядерное топливо")),
]

_ETF: list[Instrument] = [
    _y("SPY", "SPDR S&P 500 (SPY)", CATEGORY_ETF, "USD", keywords=("SPY", "S&P 500", "ETF")),
    _y("QQQ", "Invesco QQQ", CATEGORY_ETF, "USD", keywords=("QQQ", "NASDAQ", "ETF")),
    _y("VTI", "Vanguard Total Market", CATEGORY_ETF, "USD", keywords=("VTI", "Vanguard", "ETF")),
    _y("EEM", "iShares Emerging Markets", CATEGORY_ETF, "USD", keywords=("EEM", "развивающиеся рынки", "ETF")),
    _y("IAU", "iShares Gold Trust", CATEGORY_ETF, "USD", keywords=("IAU", "золото", "ETF")),
    _y("GLD", "SPDR Gold Shares (GLD)", CATEGORY_ETF, "USD", keywords=("GLD", "золото", "ETF")),
    _y("SLV", "iShares Silver Trust", CATEGORY_ETF, "USD", keywords=("SLV", "серебро", "ETF")),
    _y("TLT", "iShares 20+ Year Treasury", CATEGORY_ETF, "USD", keywords=("TLT", "Treasury", "облигации США")),
    _y("ARKK", "ARK Innovation", CATEGORY_ETF, "USD", keywords=("ARKK", "ARK", "инновации")),
    _y("VYM", "Vanguard High Dividend", CATEGORY_ETF, "USD", keywords=("VYM", "дивиденды", "Vanguard")),
]

CATEGORIES: dict[str, list[Instrument]] = {
    CATEGORY_RU: _RU_STOCKS,
    CATEGORY_WORLD: _WORLD,
    CATEGORY_FX: _FX,
    CATEGORY_CRYPTO: _CRYPTO,
    CATEGORY_COMMODITY: _COMMODITY,
    CATEGORY_ETF: _ETF,
}

ALL_INSTRUMENTS: list[Instrument] = [ins for cat in CATEGORY_ORDER for ins in CATEGORIES[cat]]
_BY_TICKER: dict[str, Instrument] = {ins.ticker: ins for ins in ALL_INSTRUMENTS}

DEFAULT_TICKER = "IMOEX"


def get_instrument(ticker: str) -> Instrument:
    """Найти инструмент по тикеру (без учёта регистра)."""
    key = ticker.strip()
    if key in _BY_TICKER:
        return _BY_TICKER[key]
    upper = key.upper()
    for ins in ALL_INSTRUMENTS:
        if ins.ticker.upper() == upper:
            return ins
    raise KeyError(f"Инструмент не найден: {ticker}")


def instruments_by_category() -> dict[str, list[Instrument]]:
    return {cat: list(items) for cat, items in CATEGORIES.items()}


def instrument_count() -> int:
    return len(ALL_INSTRUMENTS)


def search_instruments(query: str) -> list[Instrument]:
    """Поиск по названию, тикеру и ключевым словам."""
    q = query.strip().lower()
    if not q:
        return list(ALL_INSTRUMENTS)
    tokens = [t for t in q.replace(",", " ").split() if t]
    result: list[Instrument] = []
    for ins in ALL_INSTRUMENTS:
        hay = " ".join([ins.name, ins.ticker, ins.category, *ins.news_keywords]).lower()
        if all(tok in hay for tok in tokens):
            result.append(ins)
    return result
