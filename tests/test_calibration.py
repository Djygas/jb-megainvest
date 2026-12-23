# -*- coding: utf-8 -*-
"""Тесты изотонической калибровки вероятностей v6.0."""
from __future__ import annotations

import json

from pathlib import Path

import numpy as np
import pytest

from mega_invest.calibration import (
    apply_isotonic,
    apply_scenario_calibration,
    fit_isotonic_map,
    load_calibration,
    load_calibration_file,
    reliability_table,
    save_calibration,
)


def test_fit_isotonic_map_is_monotone_and_improves_gaps():
    rng = np.random.default_rng(0)
    n = 2000
    # назначенные вероятности в среднем завышены: x ~ 40..95, факт = x - 20
    x = rng.uniform(40, 95, n)
    true_p = np.clip((x - 18.0) / 100.0, 0.02, 0.98)
    y = (rng.uniform(0, 1, n) < true_p).astype(int)
    mp = fit_isotonic_map(x, y)
    assert mp is not None and mp["n"] == n and len(mp["x"]) == len(mp["y"]) >= 2
    ys = mp["y"]
    assert all(ys[i] <= ys[i + 1] + 1e-9 for i in range(len(ys) - 1))
    assert apply_isotonic(90.0, mp) < 90.0  # завышенная вероятность скорректирована вниз
    assert apply_isotonic(10.0, mp) <= apply_isotonic(50.0, mp) <= apply_isotonic(90.0, mp)
    assert 0.5 <= apply_isotonic(50.0, mp) <= 99.5
    # без карты вероятность не меняется
    assert apply_isotonic(73.4, None) == 73.4
    assert apply_isotonic(73.4, {"x": [], "y": []}) == 73.4


def test_fit_isotonic_map_requires_data_and_both_classes():
    assert fit_isotonic_map([10, 20, 30], [0, 1, 1]) is None
    assert fit_isotonic_map(list(range(100)), [1] * 100) is None


def test_scenario_calibration_applies_only_known_keys_without_mutation():
    # карта «занижает» вероятности: y = 0.8*x (prob_up) и y = 0.7*x (порог +10%)
    mp = {"x": [0, 100], "y": [0, 80]}
    mp_up_only = {"x": [0, 100], "y": [0, 70]}
    mapping = {"prob_up": mp, "up:+10%": mp_up_only}
    probs = {
        "prob_up": 90.0, "prob_down": 10.0, "up_pct": 10.0, "down_pct": 10.0,
        "prob_up_threshold": 70.0, "prob_down_threshold": 12.0,
        "probs_up_by_threshold": {"+5%": 80.0, "+10%": 70.0},
        "probs_down_by_threshold": {"-5%": 20.0},
    }
    out = apply_scenario_calibration(probs, mapping)
    assert out["prob_up"] == 72.0 and out["prob_down"] == 28.0  # P(снижение) = 100 − P(рост)
    assert out["prob_up_threshold"] == 49.0  # синхронизировано с откалиброванным порогом +10%
    assert out["probs_up_by_threshold"]["+10%"] == 49.0
    assert out["probs_up_by_threshold"]["+5%"] == 72.0  # карты для +5% нет; значение ограничено P(рост)=72%
    assert out["probs_down_by_threshold"]["-5%"] == 20.0
    assert out["prob_down_threshold"] == 12.0
    assert probs["prob_up"] == 90.0 and probs["prob_up_threshold"] == 70.0  # исходный словарь не изменён
    assert probs["probs_up_by_threshold"]["+10%"] == 70.0
    assert apply_scenario_calibration(probs, None) == probs
    # при другом пороге X карта для +10% не применяется; пороги не превышают вероятность стороны
    probs2 = {
        "prob_up": 80.0, "prob_down": 20.0, "up_pct": 20.0, "down_pct": 5.0,
        "prob_up_threshold": 30.0, "prob_down_threshold": 25.0,
        "probs_up_by_threshold": {"+10%": 60.0, "+20%": 30.0},
        "probs_down_by_threshold": {"-5%": 25.0},
    }
    out2 = apply_scenario_calibration(probs2, mapping)
    assert out2["prob_up"] == 64.0 and out2["prob_down"] == 36.0
    assert out2["prob_up_threshold"] == 30.0  # +20% не откалиброван
    assert out2["probs_up_by_threshold"]["+10%"] == 42.0 and out2["probs_up_by_threshold"]["+20%"] == 30.0
    assert out2["prob_down_threshold"] == 25.0  # ≤ prob_down (36)


def test_shipped_calibration_asset_is_valid_if_present():
    """Встроенная карта (если собрана tools/calibrate.py --asset) относится к h=30 и не содержит мусора."""
    asset = Path(__file__).resolve().parent.parent / "assets" / "calibration_isotonic.json"
    if not asset.exists():
        pytest.skip("встроенная карта калибровки не собрана (необязательный шаг сборки)")
    data = load_calibration_file(asset)
    assert data is not None and int(data["horizon"]) == 30
    maps = data["maps"]
    assert "prob_up" in maps and "up:+10%" in maps
    assert "down:-10%" not in maps  # карта снижения отклонена на holdout
    for key, mp in maps.items():
        xs, ys = mp["x"], mp["y"]
        assert len(xs) == len(ys) >= 2 and xs == sorted(xs)
        assert all(0.0 <= y <= 100.0 for y in ys)
        assert all(ys[i] <= ys[i + 1] + 1e-9 for i in range(len(ys) - 1))


def test_forecast_engine_applies_storage_calibration_for_matching_horizon(storage):
    from mega_invest.data import MarketData
    from mega_invest.forecast import ForecastEngine
    from mega_invest.instruments import get_instrument
    from mega_invest.report import build_markdown_report
    from tests.conftest import make_ohlcv

    class _Data:
        def get(self, ins, *, force=False, progress=None):
            df = make_ohlcv(520, seed=2)
            return MarketData(instrument=ins, df=df, source="Test", live_price=float(df["Close"].iloc[-1]),
                              prev_close=float(df["Close"].iloc[-2]), currency="RUB")

    class _News:
        def get_news(self, ins, *, force=False):
            return {"items": [], "score": 0.0, "label": "нейтральный", "label_key": "neutral", "count": 0,
                    "errors": [], "sources": [], "general_fallback": False, "heuristic": True}

    # Карта только для горизонта 30: y = 0.5*x
    save_calibration(storage.calibration_dir, {
        "version": "test-cal-30", "horizon": 30,
        "maps": {"prob_up": {"x": [0, 100], "y": [0, 50]}, "up:+10%": {"x": [0, 100], "y": [0, 40]}},
    })
    eng = ForecastEngine(storage=storage, data_service=_Data(), news_service=_News(), mc_paths=300)
    r30 = eng.forecast(get_instrument("SBER"), days=30, fast=True, include_backtest=False, include_news=False)
    sc = r30.scenarios
    assert sc["calibration"]["applied"] is True and sc["calibration"]["version"] == "test-cal-30"
    probs = sc["probabilities"]
    raw = sc["raw_probabilities"]
    assert probs["prob_up"] == pytest.approx(raw["prob_up"] * 0.5, abs=0.2)
    assert abs(probs["prob_up"] + probs["prob_down"] - 100.0) <= 0.3
    assert probs["prob_up_threshold"] <= probs["prob_up"] + 1e-9
    assert probs["probs_up_by_threshold"]["+10%"] <= probs["prob_up"] + 1e-9
    assert "applied (версия test-cal-30)" in build_markdown_report(r30) or "применена" in build_markdown_report(r30)
    # Для другого горизонта карта 30 дней не применяется
    r14 = eng.forecast(get_instrument("SBER"), days=14, fast=True, include_backtest=False, include_news=False)
    assert r14.scenarios["calibration"]["applied"] is False


def test_reliability_table_and_save_load_roundtrip(tmp_path):
    rng = np.random.default_rng(1)
    x = rng.uniform(30, 95, 1000)
    y = (rng.uniform(0, 1, 1000) < x / 100.0).astype(int)
    rows = reliability_table(x, y)
    assert rows and sum(r["n"] for r in rows) == 1000
    assert all({"bin", "n", "mean_predicted_pct", "actual_frequency_pct", "gap_pp"} <= set(r) for r in rows)
    cal_dir = tmp_path / "calibration"
    assert load_calibration(cal_dir) is None
    data = {"version": "6.0.0-test", "created_at": "2026-12-23", "maps": {"prob_up": fit_isotonic_map(x, y)}}
    path = save_calibration(cal_dir, data)
    assert path.exists()
    loaded = load_calibration(cal_dir)
    assert loaded is not None and loaded["version"] == "6.0.0-test"
    assert "prob_up" in loaded["maps"]
    # повреждённый файл не ломает загрузку
    (cal_dir / "isotonic.json").write_text("{broken", encoding="utf-8")
    assert load_calibration(cal_dir) is None
    (cal_dir / "isotonic.json").write_text(json.dumps({"maps": {}}), encoding="utf-8")
    assert load_calibration(cal_dir) is None
