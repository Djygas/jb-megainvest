# -*- coding: utf-8 -*-
"""Встроенная самопроверка (``JB MegaInvest.exe --self-test``).

Проверяет целостность сборки без выхода в интернет: импорт ML-библиотек, генерацию
синтетических данных, обучение ансамбля из 6 моделей, квантильную модель OOF-остатков,
сценарии и вероятности, риск из ширины коридора, технический анализ, отчёт и наличие
ресурсов, а также конфигурацию AI Pack и LLM (без сетевых запросов к LLM). Результат
пишется в logs/selfcheck.log и в app.log; код возврата 0 — успех, 1 — ошибка.
"""
from __future__ import annotations

import io
import math
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .data import DataError, MarketData
from .forecast import ForecastEngine
from .instruments import get_instrument, instrument_count
from .report import build_markdown_report
from .resources import asset_path
from .storage import Storage


def _synthetic_ohlcv(n: int = 420, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    rets = 0.0003 + 0.004 * np.sin(np.arange(n) / 30.0) + rng.normal(0.0, 0.012, n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.r_[close[0], close[:-1]] * (1.0 + rng.normal(0.0, 0.002, n))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.006, n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.006, n)))
    volume = rng.integers(100_000, 500_000, n).astype(float)
    df = pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume}, index=dates)
    df.index.name = "Date"
    return df


class _SelfData:
    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df

    def get(self, instrument, *, force=False, progress=None):
        if progress:
            progress("Самопроверка: синтетические данные…", 6)
        return MarketData(
            instrument=instrument, df=self.df.copy(), source="Self-test (синтетика)",
            live_price=float(self.df["Close"].iloc[-1]), prev_close=float(self.df["Close"].iloc[-2]),
            currency="RUB",
        )


class _SelfNews:
    def get_news(self, instrument, *, force=False):
        return {"items": [], "score": 0.0, "label": "нейтральный", "label_key": "neutral", "count": 0,
                "errors": [], "sources": [], "general_fallback": False, "heuristic": True}


def run_self_test(storage: Storage | None = None) -> tuple[bool, list[str]]:
    logs: list[str] = [f"JB MegaInvest {__version__} — self-test", f"Время: {time.strftime('%d.%m.%Y %H:%M:%S')}"]
    notes: list[str] = []
    ok = True
    t0 = time.time()
    user_storage = storage if storage is not None else Storage()

    def check(name: str, condition: bool, detail: str = "") -> None:
        nonlocal ok
        status = "OK" if condition else "FAIL"
        logs.append(f"[{status}] {name}" + (f" — {detail}" if detail else ""))
        if not condition:
            ok = False

    try:
        check("Инструментов в каталоге", instrument_count() == 80, str(instrument_count()))
        for asset in ("mega.ico", "mega_logo_64.png", "mega_logo.png", "jb_invest_logo.png",
                      "jb_invest_logo_512.png", "jb_invest_logo_dark.png", "jb_invest_logo_glow.png"):
            p = asset_path(asset)
            check(f"Ресурс {asset}", p.exists() and p.stat().st_size > 0, str(p))
        df = _synthetic_ohlcv()
        with tempfile.TemporaryDirectory(prefix="jbmega_selftest_") as tmp:
            st = Storage(Path(tmp))
            eng = ForecastEngine(storage=st, data_service=_SelfData(df), news_service=_SelfNews(), mc_paths=250)
            r = eng.forecast(get_instrument("SBER"), days=14, fast=True, include_backtest=False, include_news=False)
            check("Прогноз построен", True, f"{r.signal}, {r.total_return_pct:+.2f}%, уверенность {r.confidence:.0f}%")
            check("Длина траектории", len(r.prices) == 14 and len(r.upper) == 14 and len(r.lower) == 14)
            check("Диапазон 95% корректен", all(0 < lo <= mid <= hi for lo, mid, hi in zip(r.lower, r.prices, r.upper)))
            # v6.0: квантильные сценарии и вероятности
            q_keys = ("p025", "p05", "p25", "p50", "p75", "p95", "p975")
            sp = r.scenario_paths or {}
            paths_ok = all(len(sp.get(k, [])) == 14 for k in q_keys) and all(
                sp["p025"][i] <= sp["p05"][i] <= sp["p25"][i] <= sp["p50"][i] <= sp["p75"][i] <= sp["p95"][i] <= sp["p975"][i]
                for i in range(14)
            ) and sp.get("p50") == r.prices
            check("Квантильные траектории p2.5…p97.5 упорядочены", paths_ok)
            probs = (r.scenarios or {}).get("probabilities") or {}
            check("Вероятности сценариев", bool(probs) and abs(float(probs.get("prob_up", 0)) + float(probs.get("prob_down", 0)) - 100.0) <= 0.3,
                  f"P(рост)={probs.get('prob_up')}%, P(рост>+10%)={probs.get('prob_up_threshold')}%")
            cal = (r.scenarios or {}).get("calibration") or {}
            check("OOF-калибровка квантилей", bool(cal.get("available")) and 0 <= float(cal.get("coverage_95", -1)) <= 100,
                  f"покрытие 95%: {cal.get('coverage_95')}% (n={cal.get('n_oof')})")
            check("Сценарные плашки", len((r.scenarios or {}).get("cards") or []) == 4)
            check("Просадка (бутстрэп)", (r.scenarios or {}).get("drawdown", {}).get("dd_5pct") is not None)
            ok_models = [m["key"] for m in r.models if m.get("ok")]
            check("Моделей обучено", len(ok_models) >= 4, ", ".join(ok_models))
            check("Признаков ≥ 45", r.feature_count >= 45, str(r.feature_count))
            check("Технический анализ", bool(r.tech_signals) and bool(r.tech_summary.get("verdict")))
            check("Риск-метрики", "risk_level" in r.risk and math.isfinite(r.risk["var_95"]))
            check("Риск из ширины коридора", r.risk.get("corridor_width_pct") is not None and "corridor_risk_points" in r.risk,
                  f"ширина p95/p50 = +{r.risk.get('corridor_width_pct')}%, вклад {r.risk.get('corridor_risk_points')} балл.")
            check("Multi-timeframe", bool(r.mtf.get("verdict")))
            md = build_markdown_report(r)
            check("Markdown-отчёт", "# JB MegaInvest" in md and "SBER" in md and len(md) > 2000, f"{len(md)} символов")
            check("Отчёт: сценарии и p25/p75", "### Сценарии и вероятности" in md and "| p25 | p75 |" in md
                  and "P(рост > +10%)" in md and "Ширина прогнозного коридора" in md)
            low_md = md.lower().replace("ё", "е")
            # Части строк собраны конкатенацией, чтобы сам grep-тест не находил их в коде.
            forbidden = ("точно " + "вырастет", "гаранти" + "рованно", "надежный сигнал " + "на прибыль")
            check("Формулировки без запрещённых гарантий", all(p not in low_md for p in forbidden))
            path = st.save_report(r.ticker, md)
            check("Сохранение отчёта", path.exists() and path.stat().st_size > 1000, str(path.name))
            h = st.append_history(r.history_entry())
            check("История", len(h) == 1)
            # AI Pack и LLM: проверка конфигурации без обязательной сети/ключей
            from .ai_engines import AIPackManager, AIEngineService
            from .llm_bridge import LLMBridge

            mgr = AIPackManager(user_storage)
            pack_status = mgr.status()
            check("AI Pack: статус доступен", isinstance(pack_status, dict) and "installed" in pack_status,
                  f"установлен={pack_status.get('installed')}, модели готовы={pack_status.get('models_ready')}")
            if pack_status.get("installed"):
                try:
                    ping = AIEngineService(user_storage, pack=mgr, timeout=25.0)._run_worker({"action": "ping"}, timeout=25.0)
                    check("AI Pack: worker отвечает", bool(ping.get("ok")), f"версия {mgr.manifest().get('version', '—')}")
                except Exception as exc:  # noqa: BLE001
                    check("AI Pack: worker отвечает", False, str(exc)[:160])
            else:
                notes.append("[SKIP] AI Pack не установлен — AI-движки опциональны, базовый прогноз работает.")
            llm_status = LLMBridge(user_storage).status()
            check("LLM: статус доступен (без сети)", isinstance(llm_status, dict) and "configured" in llm_status,
                  f"включён={llm_status.get('enabled')}, ключ в Credential Manager={llm_status.get('has_key')}")
            try:
                from .calibration import load_calibration_file
                cal_asset = asset_path("calibration_isotonic.json")
                if cal_asset.exists():
                    cal_info = load_calibration_file(cal_asset)
                    maps_txt = ", ".join(sorted((cal_info or {}).get("maps", {}).keys()))
                    check("Встроенная калибровка вероятностей", bool(cal_info and cal_info.get("maps")),
                          f"горизонт {cal_info.get('horizon') if cal_info else '—'}, версия {cal_info.get('version') if cal_info else '—'}, карты: {maps_txt}")
                else:
                    notes.append("[SKIP] Встроенная карта калибровки отсутствует — вероятности без изотонической коррекции.")
            except Exception as exc:  # noqa: BLE001
                check("Встроенная калибровка вероятностей", False, str(exc)[:160])
            # Сценарии при выключенном AI Pack не зависят от него; проверка отчёта LLM-фолбэка
            from .llm_bridge import fallback_explanation
            fb = fallback_explanation(r)
            check("LLM: расчётное объяснение без LLM", "P(рост > +10%)" in fb and "не является индивидуальной инвестиционной рекомендацией" in fb)
            # проверка обработки ошибок данных
            class _FailData:
                def get(self, *a, **k):
                    raise DataError("тестовая ошибка")
            try:
                ForecastEngine(storage=st, data_service=_FailData(), news_service=_SelfNews()).forecast(
                    get_instrument("SBER"), days=7, fast=True)
                check("Обработка ошибок данных", False)
            except Exception as exc:  # noqa: BLE001
                check("Обработка ошибок данных", "тестовая ошибка" in str(exc), type(exc).__name__)
    except Exception:  # noqa: BLE001
        ok = False
        logs.append("[FAIL] Необработанное исключение самопроверки:")
        logs.append(traceback.format_exc())

    if notes:
        logs.extend(notes)
    logs.append(f"Итог: {'SELF-TEST OK' if ok else 'SELF-TEST FAILED'} за {time.time() - t0:.1f} с")
    return ok, logs


def write_selfcheck_log(storage: Storage, lines: list[str]) -> Path:
    try:
        storage.logs_dir.mkdir(parents=True, exist_ok=True)
        path = storage.logs_dir / "selfcheck.log"
        buf = io.StringIO()
        buf.write("\n".join(lines) + "\n")
        path.write_text(buf.getvalue(), encoding="utf-8")
        return path
    except Exception:
        return storage.logs_dir / "selfcheck.log"
