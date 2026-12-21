# -*- coding: utf-8 -*-
"""Встроенная самопроверка (``JB MegaInvest.exe --self-test``).

Проверяет целостность сборки без выхода в интернет: импорт ML-библиотек, генерацию
синтетических данных, обучение ансамбля из 6 моделей, прямой прогноз, диапазон,
технический анализ, риск, отчёт и наличие ресурсов. Результат пишется в logs/selfcheck.log
и в app.log; код возврата процесса 0 — успех, 1 — ошибка.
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
    ok = True
    t0 = time.time()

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
            ok_models = [m["key"] for m in r.models if m.get("ok")]
            check("Моделей обучено", len(ok_models) >= 4, ", ".join(ok_models))
            check("Признаков ≥ 45", r.feature_count >= 45, str(r.feature_count))
            check("Технический анализ", bool(r.tech_signals) and bool(r.tech_summary.get("verdict")))
            check("Риск-метрики", "risk_level" in r.risk and math.isfinite(r.risk["var_95"]))
            check("Multi-timeframe", bool(r.mtf.get("verdict")))
            md = build_markdown_report(r)
            check("Markdown-отчёт", "# JB MegaInvest" in md and "SBER" in md and len(md) > 2000, f"{len(md)} символов")
            path = st.save_report(r.ticker, md)
            check("Сохранение отчёта", path.exists() and path.stat().st_size > 1000, str(path.name))
            h = st.append_history(r.history_entry())
            check("История", len(h) == 1)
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
