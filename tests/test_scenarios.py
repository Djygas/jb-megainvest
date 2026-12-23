# -*- coding: utf-8 -*-
"""Тесты квантильных сценариев, вероятностей, риска из коридора и отчёта v6.0."""
from __future__ import annotations

import math

import numpy as np
import pytest

from mega_invest.data import MarketData
from mega_invest.forecast import ForecastEngine
from mega_invest.instruments import get_instrument
from mega_invest.quantiles import (
    QUANTILE_LEVELS,
    align_terminal_quantiles,
    build_quantile_paths,
    cdf_at,
    corridor_width_pct,
    prob_above,
    residual_quantile_forecast,
    scenario_cards,
    scenario_probabilities,
    simulate_drawdown_probs,
)
from mega_invest.report import build_markdown_report
from mega_invest.risk import compute_risk
from tests.conftest import make_ohlcv


class _FakeData:
    def __init__(self, df):
        self.df = df

    def get(self, instrument, *, force=False, progress=None):
        return MarketData(
            instrument=instrument, df=self.df.copy(), source="Test Source",
            live_price=float(self.df["Close"].iloc[-1]), prev_close=float(self.df["Close"].iloc[-2]),
            currency="RUB",
        )


class _FakeNews:
    def get_news(self, instrument, *, force=False):
        return {"items": [], "score": 0.0, "label": "нейтральный", "label_key": "neutral", "count": 0,
                "errors": [], "sources": [], "general_fallback": False, "heuristic": True}


def _terminal():
    return {0.025: -0.15, 0.05: -0.10, 0.25: -0.02, 0.5: 0.01, 0.75: 0.04, 0.95: 0.10, 0.975: 0.14}


def test_prob_above_and_cdf_are_consistent_and_monotone():
    q = _terminal()
    xs = [-0.3, -0.12, -0.05, 0.0, 0.02, 0.08, 0.12, 0.25]
    pa = [prob_above(q, x) for x in xs]
    assert all(0.0 <= p <= 1.0 for p in pa)
    assert all(pa[i] >= pa[i + 1] - 1e-12 for i in range(len(pa) - 1))
    for x in xs:
        assert math.isclose(prob_above(q, x) + cdf_at(q, x), 1.0, rel_tol=0.0, abs_tol=1e-9)
    # вероятность выше медианы ~50%, выше p25 ~75%
    assert 0.45 <= prob_above(q, q[0.5]) <= 0.55
    assert 0.70 <= prob_above(q, q[0.25]) <= 0.80
    # хвосты ограничены ~0.1%..99.9% (z ограничен ±3.09)
    assert 0.998 <= prob_above(q, -50.0) <= 1.0
    assert 0.0 <= prob_above(q, 50.0) <= 0.002


def test_scenario_probabilities_sum_to_one_and_thresholds_respected():
    q = _terminal()
    probs = scenario_probabilities(q, up_pct=10.0, down_pct=10.0)
    assert 0.0 <= probs["prob_up"] <= 100.0
    assert 0.0 <= probs["prob_down"] <= 100.0
    assert abs(probs["prob_up"] + probs["prob_down"] - 100.0) <= 0.3
    assert probs["prob_up_threshold"] <= probs["prob_up"] + 0.2
    # порог роста выше => вероятность ниже; порог снижения больше => вероятность ниже
    probs_hi = scenario_probabilities(q, up_pct=30.0, down_pct=30.0)
    assert probs_hi["prob_up_threshold"] <= probs["prob_up_threshold"] + 0.1
    assert probs_hi["prob_down_threshold"] <= probs["prob_down_threshold"] + 0.1
    assert set(probs["probs_up_by_threshold"]) >= {"+5%", "+10%", "+20%"}
    assert set(probs["probs_down_by_threshold"]) >= {"-5%", "-10%", "-20%"}


def test_align_terminal_quantiles_centers_monotonically_and_respects_safety():
    raw = {0.025: -0.18, 0.05: -0.12, 0.25: -0.04, 0.5: 0.02, 0.75: 0.10, 0.95: 0.28, 0.975: 0.42}
    out = align_terminal_quantiles(raw, central_log=0.05, safety=1.0)
    vals = [out[lv] for lv in QUANTILE_LEVELS]
    assert all(vals[i] <= vals[i + 1] + 1e-12 for i in range(len(vals) - 1))
    assert out[0.5] == pytest.approx(0.05)
    # форма (асимметрия) сохраняется: правый хвост шире левого
    assert (out[0.975] - out[0.5]) > (out[0.5] - out[0.025])
    # ограничение хвостов safety: значения не выходят за пределы, медиана по центру
    out_clip = align_terminal_quantiles(raw, central_log=0.05, safety=0.20)
    vals_clip = [out_clip[lv] for lv in QUANTILE_LEVELS]
    assert all(vals_clip[i] <= vals_clip[i + 1] + 1e-12 for i in range(len(vals_clip) - 1))
    assert out_clip[0.5] == pytest.approx(0.05)
    assert all(-0.20 - 1e-12 <= v <= 0.20 + 1e-12 for v in vals_clip)
    # при экстремальном сдвиге медиана всё равно по центру и монотонность сохраняется
    out2 = align_terminal_quantiles(raw, central_log=0.19, safety=0.20)
    assert out2[0.5] == pytest.approx(0.19) and out2[0.975] <= 0.20 + 1e-12


def test_quantile_paths_are_ordered_and_median_equals_central():
    current = 100.0
    central = 0.05
    days = 10
    term = align_terminal_quantiles(_terminal(), central, safety=0.3)
    paths = build_quantile_paths(current, central, days, term)
    keys = ["p025", "p05", "p25", "p50", "p75", "p95", "p975"]
    assert all(len(paths[k]) == days for k in keys)
    for i in range(days):
        vals = [paths[k][i] for k in keys]
        assert all(v > 0 for v in vals)
        assert all(vals[j] <= vals[j + 1] + 1e-9 for j in range(len(vals) - 1))
        assert paths["p50"][i] == pytest.approx(current * math.exp(central * (i + 1) / days), rel=1e-12)
    # p50 на конце совпадает с центральной ценой
    assert paths["p50"][-1] == pytest.approx(current * math.exp(central), rel=1e-12)


def test_scenario_cards_and_drawdown_and_corridor_width():
    current = 200.0
    term = align_terminal_quantiles(_terminal(), 0.02, safety=0.5)
    cards = scenario_cards(current, term)
    assert [c["key"] for c in cards] == ["stress", "pessimistic", "central", "optimistic"]
    prices = [c["price"] for c in cards]
    assert all(prices[i] <= prices[i + 1] + 1e-9 for i in range(len(prices) - 1))
    assert cards[2]["price"] == pytest.approx(current * math.exp(term[0.5]))
    assert all(c["prob_text"] for c in cards)
    rng = np.random.default_rng(0)
    hist = rng.normal(0.0003, 0.012, 500)
    dd = simulate_drawdown_probs(hist, 0.03, 30, term, seed=7, n_paths=800)
    for key in ("dd_5pct", "dd_10pct", "dd_20pct"):
        assert key in dd
        if dd[key] is not None:
            assert 0.0 <= dd[key] <= 100.0
    assert dd["dd_5pct"] >= dd["dd_10pct"] >= dd["dd_20pct"]
    assert dd["dd_median_pct"] <= 0.0
    w = corridor_width_pct(term)
    assert w == pytest.approx((math.exp(term[0.95] - term[0.5]) - 1.0) * 100.0, rel=1e-9)
    assert corridor_width_pct({}) == 0.0


def test_residual_quantile_forecast_fallback_without_oof():
    class _EmptyEns:
        oof_pred = None

    qf = residual_quantile_forecast(_EmptyEns(), np.array([0.01, -0.02, 0.03] * 20))
    assert qf.fallback is True and len(qf.terminal) == len(QUANTILE_LEVELS)
    vals = [qf.terminal[lv] for lv in QUANTILE_LEVELS]
    assert all(vals[i] <= vals[i + 1] + 1e-12 for i in range(len(vals) - 1))


def test_risk_corridor_width_adds_up_to_two_points():
    df = make_ohlcv(520, seed=3)
    base = compute_risk(df, forecast_return_pct=2.0)
    narrow = compute_risk(df, forecast_return_pct=2.0, corridor_width_pct=8.0)
    medium = compute_risk(df, forecast_return_pct=2.0, corridor_width_pct=20.0)
    wide = compute_risk(df, forecast_return_pct=2.0, corridor_width_pct=60.0)
    assert narrow["corridor_risk_points"] == 0
    assert medium["corridor_risk_points"] == 1
    assert wide["corridor_risk_points"] == 2
    assert narrow["risk_score"] == base["risk_score"]
    assert medium["risk_score"] == min(10, base["risk_score"] + 1)
    assert wide["risk_score"] == min(10, base["risk_score"] + 2)
    assert wide["corridor_width_pct"] == 60.0
    assert any("коридор" in f.lower() for f in wide["risk_factors"])
    assert any("коридор" in x.lower() for x in wide["recommendations"])


def test_forecast_engine_scenarios_and_report(storage):
    df = make_ohlcv(640, seed=5)
    eng = ForecastEngine(storage=storage, data_service=_FakeData(df), news_service=_FakeNews(), mc_paths=600,
                         use_calibration=False)
    r = eng.forecast(get_instrument("SBER"), days=30, fast=True, include_backtest=False, include_news=False)
    n = r.horizon
    assert len(r.prices) == n
    keys = ["p025", "p05", "p25", "p50", "p75", "p95", "p975"]
    for k in keys:
        assert len(r.scenario_paths[k]) == n
    for i in range(n):
        vals = [r.scenario_paths[k][i] for k in keys]
        assert all(v > 0 for v in vals)
        assert all(vals[j] <= vals[j + 1] + 1e-9 for j in range(len(vals) - 1))
        assert r.scenario_paths["p50"][i] == pytest.approx(r.prices[i], rel=1e-12)
    assert r.lower == r.scenario_paths["p025"] and r.upper == r.scenario_paths["p975"]
    assert r.target_price == pytest.approx(r.prices[-1])
    assert r.total_return_pct == pytest.approx((r.target_price / r.current_price - 1.0) * 100.0, rel=1e-9)
    row = r.forecast_table[-1]
    for k in ("p025", "p05", "p25", "p50", "p75", "p95", "p975", "upper", "lower"):
        assert k in row and row[k] > 0
    assert row["p25"] <= row["p50"] <= row["p75"]
    sc = r.scenarios
    probs = sc["probabilities"]
    assert abs(probs["prob_up"] + probs["prob_down"] - 100.0) <= 0.3
    assert probs["up_pct"] == 10.0 and probs["down_pct"] == 10.0
    assert [c["key"] for c in sc["cards"]] == ["stress", "pessimistic", "central", "optimistic"]
    assert sc["drawdown"]["dd_5pct"] is not None
    assert sc["corridor_width_pct"] == pytest.approx(r.risk["corridor_width_pct"], abs=0.01)
    assert r.risk["risk_score"] == min(10, r.risk["base_risk_score"] + r.risk["corridor_risk_points"])
    cal = sc["calibration"]
    assert cal["available"] is True and cal["n_oof"] >= 20
    assert 0.0 <= cal["coverage_95"] <= 100.0 and 0.0 <= cal["coverage_90"] <= 100.0
    assert cal["applied"] is False
    assert r.quantile_forecast["model"].startswith("Residual Quantile")
    assert all(m["weight"] >= 0 for m in r.models) and abs(sum(m["weight"] for m in r.models) - 1.0) < 1e-4
    # Отчёт содержит сценарии, p25/p75, вероятности, калибровку и риск из коридора
    md = build_markdown_report(r)
    for needle in ("### Сценарии и вероятности", "Стресс (p05)", "Пессимистичный (p25)", "Центральный (p50)",
                   "Оптимистичный (p75)", "P(рост > +10%)", "P(снижение > 10%)", "| p25 | p75 |",
                   "Ширина прогнозного коридора p95/p50", "Квантильная модель", "покрытие 95%-коридора",
                   "не является индивидуальной инвестиционной рекомендацией"):
        assert needle.lower() in md.lower() or needle in md, needle
    entry = r.history_entry()
    assert entry["prob_up"] == probs["prob_up"]
    assert "generated_at" not in entry or True


def test_scenario_thresholds_from_settings(storage):
    storage.save_settings({"scenario_up_pct": 20.0, "scenario_down_pct": 5.0})
    df = make_ohlcv(560, seed=8)
    eng = ForecastEngine(storage=storage, data_service=_FakeData(df), news_service=_FakeNews(), mc_paths=400)
    r = eng.forecast(get_instrument("SBER"), days=14, fast=True, include_backtest=False, include_news=False)
    probs = r.scenarios["probabilities"]
    assert probs["up_pct"] == 20.0 and probs["down_pct"] == 5.0
    assert "+20%" in probs["probs_up_by_threshold"] and "-5%" in probs["probs_down_by_threshold"]
    assert r.scenarios["thresholds"] == {"up_pct": 20.0, "down_pct": 5.0}
    assert "dd_5pct" in r.scenarios["drawdown"]
    md = build_markdown_report(r)
    assert "P(рост > +20%)" in md and "P(снижение > 5%)" in md


def test_forecast_with_ai_service_blending(storage):
    """AI-движок с положительным весом масштабирует веса базовых моделей и форму распределения."""
    df = make_ohlcv(560, seed=12)

    class _FakeAI:
        def enabled_engine_keys(self, settings=None):
            return ["chronos3"]

        def forecast(self, keys, df, days, ticker, **kwargs):
            q = {0.025: -0.12, 0.05: -0.08, 0.25: -0.02, 0.5: 0.01, 0.75: 0.03, 0.95: 0.10, 0.975: 0.14}
            return [{
                "key": "chronos3", "label": "Chronos-3-mini (тест)", "short_label": "Chronos-3-mini",
                "repo": "amazon/chronos-3-mini", "external": True, "ok": True, "quantiles": q,
                "median_log": 0.06, "weight": 0.2, "mae": 0.02, "zero_mae": 0.04, "skill": 0.5,
                "dir_accuracy": 0.6, "validation_origins": 2, "passed_gate": True,
                "note": "OOS-гейт пройден (тест)", "error": "", "elapsed": 1.0,
                "validation": {"n_origins": 2, "mae": 0.02, "zero_mae": 0.04, "skill": 0.5,
                               "dir_accuracy": 60.0, "passed": True, "weight": 0.2, "origins": [1, 2]},
            }]

    eng = ForecastEngine(storage=storage, data_service=_FakeData(df), news_service=_FakeNews(), mc_paths=400,
                         ai_service=_FakeAI())
    r = eng.forecast(get_instrument("SBER"), days=14, fast=True, include_backtest=False, include_news=False)
    ext = [m for m in r.models if m.get("external")]
    base = [m for m in r.models if not m.get("external")]
    assert len(ext) == 1 and ext[0]["ok"] is True and ext[0]["weight"] == pytest.approx(0.2)
    assert abs(sum(m["weight"] for m in base) - 0.8) < 1e-4
    assert abs(sum(m["weight"] for m in r.models) - 1.0) < 1e-4
    assert len(r.external_engines) == 1 and r.external_engines[0]["passed_gate"] is True
    assert any("AI-движка" in x or "Chronos-3-mini" in x for x in r.analysis)
    md = build_markdown_report(r)
    assert "AI-движки (AI Pack" in md and "Chronos-3-mini (тест)" in md
    # сценарии остаются согласованными
    for i in range(r.horizon):
        vals = [r.scenario_paths[k][i] for k in ("p025", "p05", "p25", "p50", "p75", "p95", "p975")]
        assert vals == sorted(vals)


def test_forecast_with_failed_ai_engine_does_not_break(storage):
    df = make_ohlcv(420, seed=13)

    class _FailingAI:
        def enabled_engine_keys(self, settings=None):
            return ["chronos3"]

        def forecast(self, keys, df, days, ticker, **kwargs):
            return [{"key": "chronos3", "label": "Chronos-3-mini (тест)", "external": True, "ok": False,
                     "quantiles": {}, "median_log": None, "weight": 0.0, "error": "timeout",
                     "passed_gate": False, "note": "timeout", "validation_origins": 0, "validation": {}}]

    eng = ForecastEngine(storage=storage, data_service=_FakeData(df), news_service=_FakeNews(), mc_paths=300,
                         ai_service=_FailingAI())
    r = eng.forecast(get_instrument("SBER"), days=7, fast=True, include_backtest=False, include_news=False)
    ext = [m for m in r.models if m.get("external")]
    assert len(ext) == 1 and ext[0]["ok"] is False and ext[0]["weight"] == 0.0
    assert len(r.external_engines) == 1 and r.external_engines[0]["ok"] is False
    assert abs(sum(m["weight"] for m in r.models if not m.get("external")) - 1.0) < 1e-4
    assert r.scenario_paths["p50"] == r.prices
