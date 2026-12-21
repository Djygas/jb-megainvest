# -*- coding: utf-8 -*-
import math

import pandas as pd
import pytest

from mega_invest.data import DataError, MarketData
from mega_invest.forecast import ForecastEngine, ForecastError, SIGNALS
from mega_invest.formatting import fmt_money, fmt_pct
from mega_invest.instruments import get_instrument
from mega_invest.report import build_markdown_report, export_report
from tests.conftest import make_ohlcv


class FakeDataService:
    def __init__(self, df: pd.DataFrame, currency: str = "RUB", fail: str | None = None):
        self.df = df
        self.currency = currency
        self.fail = fail
        self.calls = 0

    def get(self, instrument, *, force=False, progress=None):
        self.calls += 1
        if self.fail:
            raise DataError(self.fail)
        if progress:
            progress("Загрузка данных: тест…", 6)
        return MarketData(
            instrument=instrument, df=self.df.copy(), source="Test Source",
            live_price=float(self.df["Close"].iloc[-1]), prev_close=float(self.df["Close"].iloc[-2]),
            currency=self.currency,
        )


class FakeNewsService:
    def __init__(self, payload: dict | None = None, fail: bool = False):
        self.payload = payload
        self.fail = fail

    def get_news(self, instrument, *, force=False):
        if self.fail:
            raise RuntimeError("news unavailable")
        if self.payload is not None:
            return self.payload
        return {"items": [], "score": 0.0, "label": "нейтральный", "label_key": "neutral", "count": 0,
                "errors": [], "sources": [], "general_fallback": False, "heuristic": True}


def _engine(storage, df, *, currency="RUB", news=None, news_fail=False, news_service=None):
    return ForecastEngine(
        storage=storage,
        data_service=FakeDataService(df, currency=currency),
        news_service=news_service if news_service is not None else FakeNewsService(news, fail=news_fail),
        drift_shrink=1.0,
        mc_paths=400,
    )


def test_forecast_fast_mode_end_to_end(storage):
    df = make_ohlcv(700, seed=5)
    eng = _engine(storage, df)
    calls: list[tuple[int, str]] = []
    r = eng.forecast(get_instrument("SBER"), days=14, fast=True, include_backtest=False,
                     progress=lambda m, p: calls.append((p, m)))
    assert calls and calls[-1][0] == 100
    assert r.ticker == "SBER" and r.horizon == 14
    assert len(r.prices) == 14 == len(r.upper) == len(r.lower) == len(r.dates) == len(r.forecast_table)
    for lo, mid, hi in zip(r.lower, r.prices, r.upper):
        assert 0 < lo <= mid <= hi
    assert r.prices[0] > 0 and math.isclose(r.target_price, r.prices[-1])
    assert math.isclose(r.total_return_pct, (r.target_price / r.current_price - 1) * 100, rel_tol=1e-9)
    assert r.signal in [v[0] for v in SIGNALS.values()]
    assert 20.0 <= r.confidence <= 92.0
    assert set(r.confidence_parts) == {"agreement", "strength", "backtest", "mtf", "trend"}
    assert len(r.models) == 6 and all({"key", "label", "weight", "mae", "dir_accuracy", "ok"} <= set(m) for m in r.models)
    assert abs(sum(m["weight"] for m in r.models) - 1.0) < 1e-4
    assert r.feature_count >= 45 and r.train_samples > 500
    assert len(r.history) == 120
    assert r.tech_signals and r.tech_summary["verdict"]
    assert r.mtf["verdict"] and r.risk["risk_level"]
    assert r.levels["support"] > 0 and r.levels["atr"] > 0
    assert r.analysis and any("не является индивидуальной инвестиционной рекомендацией" in x.lower() for x in r.analysis)
    assert r.forecast_table[-1]["day"] == 14
    entry = r.history_entry()
    assert entry["ticker"] == "SBER" and entry["days"] == 14 and entry["signal"] == r.signal
    # fast-режим: без бэктеста и классификатора
    assert r.backtest is None
    assert r.trend_label == "Боковой"


def test_forecast_full_mode_with_backtest_and_news(storage):
    df = make_ohlcv(620, seed=9)
    news = {"items": [{"title": "Компания увеличила прибыль", "source": "Тест", "link": "", "published": "21.12.2026 10:00",
                       "score": 0.8, "pos_hits": 2, "neg_hits": 0, "label": "позитивная", "label_key": "positive"}],
            "score": 0.8, "label": "позитивный", "label_key": "positive", "count": 1, "positive_count": 1,
            "negative_count": 0, "neutral_count": 0, "general_fallback": False, "sources": ["Тест"], "errors": [],
            "fetched_at": "21.12.2026 10:05", "heuristic": True}
    eng = _engine(storage, df, news=news)
    r = eng.forecast(get_instrument("SBER"), days=14, fast=False, include_news=True, include_backtest=True)
    assert r.backtest is not None
    assert 0 <= r.backtest["direction_accuracy"] <= 100
    assert r.trend_label in ("Восходящий", "Нисходящий", "Боковой")
    assert any("Walk-forward бэктест" in x for x in r.analysis)
    assert any("Новостной фон: позитивный" in x for x in r.analysis)
    assert "positive" == r.news["label_key"]
    md = build_markdown_report(r)
    for section in ("# JB MegaInvest", "## 1. Резюме", "## 3. Прогноз по дням", "## 4. Технический анализ",
                    "## 5. Риски и ключевые уровни", "## 6. Новости и тональность", "## 7. ML-модели и бэктест",
                    "## 8. Важная информация", "SBER", "Не является индивидуальной инвестиционной рекомендацией"):
        assert section.lower() in md.lower() or section in md, section
    path = export_report(r, storage)
    assert path.exists() and path.suffix == ".md"
    text = path.read_text(encoding="utf-8")
    assert "Сбербанк" in text and "SBER" in text
    # официальный логотип копируется рядом с отчётом и подключается в Markdown
    assert (path.parent / "jb_invest_logo.png").exists()
    assert "jb_invest_logo.png" in text and "Официальный клиент JB INVEST" in text


def test_forecast_is_deterministic(storage):
    df = make_ohlcv(520, seed=13)
    ins = get_instrument("SBER")
    r1 = _engine(storage, df).forecast(ins, days=7, fast=True, include_backtest=False)
    r2 = _engine(storage, df).forecast(ins, days=7, fast=True, include_backtest=False)
    assert r1.prices == r2.prices
    assert r1.upper == r2.upper and r1.lower == r2.lower
    assert r1.confidence == r2.confidence


def test_forecast_drift_shrink_reduces_return(storage):
    df = make_ohlcv(520, seed=21)
    ins = get_instrument("SBER")
    full = _engine(storage, df).forecast(ins, days=14, fast=True, include_backtest=False)
    eng2 = _engine(storage, df)
    eng2.drift_shrink = 0.5
    half = eng2.forecast(ins, days=14, fast=True, include_backtest=False)
    assert abs(half.total_return_pct) <= abs(full.total_return_pct) + 1e-9
    assert half.target_price == pytest.approx(half.prices[-1])


def test_forecast_errors_are_user_friendly(storage):
    ins = get_instrument("SBER")
    # слишком короткая история
    short_engine = _engine(storage, make_ohlcv(60, seed=1))
    with pytest.raises(ForecastError) as e:
        short_engine.forecast(ins, days=14, fast=True)
    assert "Недостаточно истории" in str(e.value)
    # ошибка загрузки данных
    eng = ForecastEngine(storage=storage, data_service=FakeDataService(make_ohlcv(200), fail="Нет сети"),
                         news_service=FakeNewsService())
    with pytest.raises(ForecastError) as e:
        eng.forecast(ins, days=14, fast=True)
    assert "Нет сети" in str(e.value)
    # некорректный горизонт
    with pytest.raises(ForecastError):
        _engine(storage, make_ohlcv(300)).forecast(ins, days=0, fast=True)
    with pytest.raises(ForecastError):
        _engine(storage, make_ohlcv(300)).forecast(ins, days=365, fast=True)


def test_news_failure_does_not_break_forecast(storage):
    df = make_ohlcv(520, seed=17)
    r = _engine(storage, df, news_fail=True).forecast(get_instrument("SBER"), days=7, fast=True, include_backtest=False)
    assert r.news["items"] == []
    assert any("Новости временно недоступны" in x for x in r.analysis)


def test_currency_and_history_stub(storage):
    df = make_ohlcv(520, seed=19)
    r = _engine(storage, df, currency="USD").forecast(get_instrument("^GSPC"), days=7, fast=True, include_backtest=False)
    assert r.currency == "USD"
    assert r.history[0]["date"].count(".") == 2 and r.history[0]["close"] > 0
    assert fmt_money(1234.5, "USD") == "$1\u00a0234.50"
    assert fmt_pct(1.234) == "+1.23%"
    assert get_instrument("^GSPC").category == "Мировые индексы"
