# -*- coding: utf-8 -*-
import json

from mega_invest.instruments import (
    ALL_INSTRUMENTS,
    CATEGORIES,
    CATEGORY_ORDER,
    DEFAULT_TICKER,
    get_instrument,
    instrument_count,
    search_instruments,
)
from mega_invest.storage import Storage


def test_instrument_catalog_integrity():
    assert instrument_count() == len(ALL_INSTRUMENTS) == 80
    assert len(CATEGORY_ORDER) == 6
    assert sum(len(v) for v in CATEGORIES.values()) == 80
    tickers = [i.ticker for i in ALL_INSTRUMENTS]
    assert len(tickers) == len(set(tickers)), "тикеры не должны повторяться"
    for ins in ALL_INSTRUMENTS:
        assert ins.name and ins.ticker and ins.category in CATEGORIES
        assert ins.source in ("moex", "yahoo", "cbr")
        if ins.source == "moex":
            assert ins.moex_secid
        if ins.source == "cbr":
            assert ins.cbr_code
        if ins.source == "yahoo":
            assert ins.yahoo_symbol
    assert get_instrument(DEFAULT_TICKER).ticker == "IMOEX"
    assert get_instrument("sber").ticker == "SBER"
    assert get_instrument("X5").name.startswith("ИКС 5")


def test_search_instruments():
    res = search_instruments("сбер")
    assert {i.ticker for i in res} >= {"SBER", "SBERP"}
    res = search_instruments("btc")
    assert [i.ticker for i in res] == ["BTC-USD"]
    res = search_instruments("золото")
    assert any(i.ticker == "GC=F" for i in res)
    assert len(search_instruments("")) == 80
    # поиск по нескольким словам
    assert any(i.ticker == "IMOEX" for i in search_instruments("индекс мосбиржи"))


def test_storage_settings_and_history(storage):
    s = storage.load_settings()
    assert s["last_ticker"] == "IMOEX" and s["days"] == 30
    s2 = storage.save_settings({"last_ticker": "SBER", "days": 14, "unknown_key": 1})
    assert s2["last_ticker"] == "SBER" and s2["days"] == 14 and "unknown_key" not in s2
    assert storage.load_settings()["last_ticker"] == "SBER"
    assert storage.load_history() == []
    for i in range(Storage.HISTORY_LIMIT + 5):
        storage.append_history({"ts": f"2026-01-01 00:00:{i:02d}", "ticker": "SBER", "return_pct": float(i)})
    items = storage.load_history()
    assert len(items) == Storage.HISTORY_LIMIT
    assert items[-1]["return_pct"] == float(Storage.HISTORY_LIMIT + 4)
    storage.clear_history()
    assert storage.load_history() == []
    # повреждённый файл не ломает загрузку
    storage.history_path.write_text("{broken json", encoding="utf-8")
    assert storage.load_history() == []


def test_storage_cache_and_report(storage):
    assert storage.cache_get("missing") is None
    storage.cache_set("key:тест", {"payload": [1, 2, 3], "текст": "привет"})
    assert storage.cache_get("key:тест") == {"payload": [1, 2, 3], "текст": "привет"}
    path = storage.save_report("SBER", "# Отчёт\nТекст", extension="md")
    assert path.exists() and path.name.startswith("JB_MegaInvest_SBER_") and path.suffix == ".md"
    assert path.read_text(encoding="utf-8").startswith("# Отчёт")
    storage.clear_cache()
    assert storage.cache_get("key:тест") is None
    storage.save_settings({"last_ticker": "SBER"})
    raw = json.loads(storage.settings_path.read_text(encoding="utf-8"))
    assert raw["last_ticker"] == "SBER"
