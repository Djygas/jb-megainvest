# -*- coding: utf-8 -*-
from mega_invest.patterns import detect_patterns
from tests.conftest import make_bars


def _base_trend(n=25, start=100.0, step=0.2):
    rows = []
    px = start
    for _ in range(n):
        rows.append((px, px + 0.6, px - 0.4, px + step))
        px += step
    return rows


def test_bullish_and_bearish_engulfing():
    base = _base_trend()
    # предыдущая чёрная, последняя белая с полным перекрытием тела
    rows = base + [(100.0, 100.2, 98.0, 98.5), (98.2, 101.6, 98.0, 101.2)]
    names = {p.name for p in detect_patterns(make_bars(rows))}
    assert "Бычье поглощение" in names

    rows = base + [(100.0, 102.2, 99.8, 102.0), (102.2, 102.4, 98.6, 99.0)]
    names = {p.name for p in detect_patterns(make_bars(rows))}
    assert "Медвежье поглощение" in names


def test_hammer_and_shooting_star():
    base = _base_trend()
    rows = base + [(100.0, 100.3, 95.0, 100.2)]  # маленькое тело, длинная нижняя тень
    assert "Молот" in {p.name for p in detect_patterns(make_bars(rows))}
    rows = base + [(100.0, 105.5, 99.7, 100.1)]  # длинная верхняя тень
    assert "Падающая звезда" in {p.name for p in detect_patterns(make_bars(rows))}


def test_doji():
    base = _base_trend()
    rows = base + [(100.0, 101.0, 99.0, 100.01)]
    assert "Доджи" in {p.name for p in detect_patterns(make_bars(rows))}


def test_three_white_soldiers_and_three_black_crows():
    base = _base_trend()
    rows = base + [(100, 102.1, 99.8, 102.0), (102.0, 104.1, 101.8, 104.0), (104.0, 106.1, 103.8, 106.0)]
    assert "Три белых солдата" in {p.name for p in detect_patterns(make_bars(rows))}
    rows = base + [(100, 100.2, 97.9, 98.0), (98.0, 98.2, 95.9, 96.0), (96.0, 96.2, 93.9, 94.0)]
    assert "Три чёрных ворона" in {p.name for p in detect_patterns(make_bars(rows))}


def test_donchian_breakout():
    base = _base_trend(25, start=100.0, step=0.1)
    top = max(r[1] for r in base[-20:])
    rows = base + [(top, top + 2.5, top - 0.1, top + 2.0)]
    pats = detect_patterns(make_bars(rows))
    assert any("Пробой вверх" in p.name and p.direction == "bullish" for p in pats)
    bottom = min(r[2] for r in base[-20:])
    rows = base + [(bottom, bottom + 0.1, bottom - 2.5, bottom - 2.0)]
    pats = detect_patterns(make_bars(rows))
    assert any("Пробой вниз" in p.name and p.direction == "bearish" for p in pats)


def test_short_or_empty_dataframe():
    assert detect_patterns(None) == []
    assert detect_patterns(make_bars([(1, 1, 1, 1)])) == []
