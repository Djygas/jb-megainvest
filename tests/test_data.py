# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import pytest

from mega_invest.data import (
    DataError,
    DataService,
    MarketData,
    clean_ohlcv,
    parse_cbr_xml,
    parse_moex_candles,
    parse_moex_quote,
    parse_yahoo_chart,
)
from mega_invest.instruments import get_instrument
from tests.conftest import make_ohlcv


def _yahoo_payload():
    ts = [1766169000, 1766255400, 1766341800]  # 3 торговых дня
    return {
        "chart": {
            "result": [{
                "meta": {"currency": "USD", "symbol": "AAPL", "exchangeName": "NMS",
                         "regularMarketPrice": 190.5, "previousClose": 188.0, "regularMarketTime": ts[-1]},
                "timestamp": ts,
                "indicators": {"quote": [{
                    "open": [185.0, 188.5, 189.0],
                    "high": [187.0, 190.0, 191.5],
                    "low": [184.0, 187.5, 188.0],
                    "close": [186.0, 189.5, 190.5],
                    "volume": [1000, 1200, None],
                }]},
            }],
            "error": None,
        }
    }


def test_parse_yahoo_chart():
    df, info = parse_yahoo_chart(_yahoo_payload(), "AAPL")
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert isinstance(df.index, pd.DatetimeIndex)
    assert len(df) == 3
    assert df["Close"].iloc[-1] == 190.5
    assert df["Volume"].iloc[-1] == 0.0
    assert info["currency"] == "USD" and info["live_price"] == 190.5
    assert info["prev_close"] == 189.5
    # high/low согласованы
    assert (df["High"] >= df[["Open", "Close"]].max(axis=1) - 1e-12).all()
    assert (df["Low"] <= df[["Open", "Close"]].min(axis=1) + 1e-12).all()


def test_parse_yahoo_chart_errors():
    with pytest.raises(DataError):
        parse_yahoo_chart({"chart": {"result": None, "error": {"description": "Not Found"}}})
    with pytest.raises(DataError):
        parse_yahoo_chart({"chart": {"result": [], "error": None}})
    with pytest.raises(DataError):
        parse_yahoo_chart({"chart": {"result": [{"timestamp": [], "indicators": {"quote": []}}]}})


def test_parse_moex_candles_and_quote():
    payload = {"candles": {
        "columns": ["open", "close", "high", "low", "value", "volume", "begin", "end"],
        "data": [
            [100.0, 101.0, 102.0, 99.0, 1000.0, 10, "2025-01-02 00:00:00", "2025-01-02 23:59:59"],
            [101.0, 100.5, 101.5, 100.0, 900.0, 9, "2025-01-03 00:00:00", "2025-01-03 23:59:59"],
        ],
    }}
    df = parse_moex_candles(payload)
    cleaned = clean_ohlcv(df)
    assert len(cleaned) == 2
    assert cleaned["Close"].iloc[-1] == 100.5
    assert cleaned["Volume"].iloc[-1] == 9
    assert parse_moex_candles({"candles": {"columns": [], "data": []}}).empty

    quote_payload = {
        "securities": {"columns": ["SECID", "PREVPRICE", "SHORTNAME"], "data": [["SBER", 270.0, "Сбербанк"]]},
        "marketdata": {"columns": ["SECID", "LAST", "CLOSEPRICE"], "data": [["SBER", 271.5, 270.5]]},
    }
    q = parse_moex_quote(quote_payload)
    assert q["price"] == 271.5 and q["prev_close"] == 270.0
    index_payload = {
        "securities": {"columns": ["SECID", "PREVPRICE"], "data": [["IMOEX", 2135.0]]},
        "marketdata": {"columns": ["SECID", "CURRENTVALUE", "LASTVALUE"], "data": [["IMOEX", 2133.6, 2133.5]]},
    }
    q = parse_moex_quote(index_payload, is_index=True)
    assert q["price"] == 2133.6


def test_parse_cbr_xml():
    xml = ('<?xml version="1.0" encoding="windows-1251"?><ValCurs ID="R01375">'
           '<Record Date="01.01.2025" Id="R01375"><Nominal>1</Nominal><Value>12,3456</Value>'
           '<VunitRate>12,3456</VunitRate></Record>'
           '<Record Date="02.01.2025" Id="R01375"><Nominal>1</Nominal><Value>12,5</Value>'
           '<VunitRate>12,5</VunitRate></Record></ValCurs>')
    df = parse_cbr_xml(xml)
    assert len(df) == 2
    assert df["Close"].iloc[-1] == 12.5
    assert (df["High"] == df["Close"]).all()
    with pytest.raises(DataError):
        parse_cbr_xml("<bad")


def test_clean_ohlcv_drops_invalid_and_fixes_consistency():
    df = pd.DataFrame({
        "Open": [100, 100, -5, 100], "High": [99, 105, 100, 100], "Low": [95, 90, 90, 90],
        "Close": [101, 102, 101, 101], "Volume": [10, -5, None, 7],
    }, index=pd.to_datetime(["2025-01-02", "2025-01-02", "2025-01-04", "2025-01-03"]))
    out = clean_ohlcv(df)
    assert len(out) == 2  # дубликат даты и отрицательная цена удалены
    assert out.index.is_monotonic_increasing
    assert (out["High"] >= out[["Open", "Close"]].max(axis=1)).all()
    assert (out["Low"] <= out[["Open", "Close"]].min(axis=1)).all()
    assert (out["Volume"] >= 0).all()


def test_data_service_primary_and_cache_fallback(storage):
    ins = get_instrument("SBER")
    df = make_ohlcv(200, seed=3)
    good = MarketData(instrument=ins, df=df, source="MOEX ISS", live_price=float(df["Close"].iloc[-1]),
                      prev_close=float(df["Close"].iloc[-2]), currency="RUB")

    class Primary(DataService):
        def _fetch_moex(self, instrument):
            return good

    svc = Primary(storage=storage, http=object())
    md = svc.get(ins)
    assert md is good and not md.stale
    # сохранено в дисковый кэш
    assert storage.cache_get("market:SBER:moex") is not None

    class Failing(DataService):
        def _fetch_moex(self, instrument):
            raise DataError("MOEX недоступен")

        def _fetch_yahoo(self, symbol, instrument, period="5y"):
            raise DataError("Yahoo недоступен")

    svc2 = Failing(storage=storage, http=object())
    md2 = svc2.get(ins)
    assert md2.stale is True
    assert md2.source == "MOEX ISS"
    assert md2.warnings and "кэш" in md2.warnings[0].lower() or "сохранённые" in md2.warnings[0]
    assert len(md2.df) == len(df)

    # без кэша — понятная ошибка
    ins2 = get_instrument("GAZP")
    with pytest.raises(DataError) as excinfo:
        svc2.get(ins2)
    assert "Не удалось загрузить данные" in str(excinfo.value)


def test_data_service_falls_back_to_second_provider(storage):
    ins = get_instrument("SBER")
    df = make_ohlcv(200, seed=4)
    yahoo_md = MarketData(instrument=ins, df=df, source="Yahoo Finance", live_price=1.0, prev_close=1.0, currency="RUB")

    class Fallback(DataService):
        def _fetch_moex(self, instrument):
            raise DataError("MOEX недоступен")

        def _fetch_yahoo(self, symbol, instrument, period="5y"):
            return yahoo_md

    md = Fallback(storage=storage, http=object()).get(ins)
    assert md.source == "Yahoo Finance"
    assert not md.stale
