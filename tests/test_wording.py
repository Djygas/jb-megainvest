# -*- coding: utf-8 -*-
"""Grep-тест запрещённых формулировок (ТЗ v2.0, П7) и вероятностных подписей."""
from __future__ import annotations

import re
from pathlib import Path

from mega_invest.data import MarketData
from mega_invest.forecast import ForecastEngine
from mega_invest.instruments import get_instrument
from mega_invest.report import build_markdown_report
from tests.conftest import make_ohlcv

ROOT = Path(__file__).resolve().parent.parent
FORBIDDEN = ("точно вырастет", "гарантированно", "надёжный сигнал на прибыль", "надежный сигнал на прибыль")


def _assert_clean(text: str, where: str) -> None:
    low = text.lower().replace("ё", "е")
    for phrase in FORBIDDEN:
        p = phrase.replace("ё", "е")
        assert p not in low, f"Запрещённая формулировка «{phrase}» найдена: {where}"


def test_no_forbidden_wording_in_runtime_code():
    files = sorted((ROOT / "mega_invest").rglob("*.py"))
    assert len(files) >= 15
    for f in files:
        _assert_clean(f.read_text(encoding="utf-8", errors="replace"), str(f.relative_to(ROOT)))


def test_no_forbidden_wording_in_generated_report_and_analysis(storage):
    class _Data:
        def get(self, ins, *, force=False, progress=None):
            df = make_ohlcv(520, seed=4)
            return MarketData(instrument=ins, df=df, source="Test", live_price=float(df["Close"].iloc[-1]),
                              prev_close=float(df["Close"].iloc[-2]), currency="RUB")

    class _News:
        def get_news(self, ins, *, force=False):
            return {"items": [{"title": "Компания увеличила прибыль", "source": "Тест", "published": "23.12.2026",
                               "score": 0.8, "label": "позитивная", "label_key": "positive", "excerpt": "Прибыль выросла"}],
                    "score": 0.8, "label": "позитивный", "label_key": "positive", "count": 1,
                    "sources": ["Тест"], "errors": [], "general_fallback": False, "fetched_at": "23.12.2026 10:00",
                    "heuristic": True}

    eng = ForecastEngine(storage=storage, data_service=_Data(), news_service=_News(), mc_paths=300)
    r = eng.forecast(get_instrument("SBER"), days=14, fast=True, include_backtest=False, include_news=True)
    md = build_markdown_report(r)
    _assert_clean(md, "markdown report")
    _assert_clean("\n".join(r.analysis), "analysis")
    joined = "\n".join(r.analysis) + "\n" + md
    # вероятностные утверждения оформлены как P(...) ≈ ..%
    assert re.search(r"P\(рост > \+10%\)\s*[≈~—:-]+\s*\d+", joined)
    assert re.search(r"P\(снижение > 10%\)\s*[≈~—:-]+\s*\d+", joined)
    # пояснение к диапазонам: 95% = p2.5–p97.5, 90% = p05–p95
    assert "p2.5–p97.5" in md and "p05–p95" in md
    # дисклеймер присутствует
    assert "не является индивидуальной инвестиционной рекомендацией" in joined.lower()
