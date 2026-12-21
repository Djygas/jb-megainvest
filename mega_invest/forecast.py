# -*- coding: utf-8 -*-
"""Главный движок JB MegaInvest v5.0 MEGA: от данных до сигнала, риска и отчёта."""
from __future__ import annotations

import logging
import math
import time
import zlib
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

from .analysis import (
    mtf_alignment,
    multi_timeframe_analysis,
    technical_summary,
)
from .backtest import run_backtest
from .data import DataError, DataService, MarketData
from .ensemble import train_direction_model, train_ensemble
from .formatting import fmt_money, fmt_pct
from .indicators import build_feature_dataset, compute_indicators
from .instruments import CATEGORY_CRYPTO, Instrument
from .news import NewsService
from .patterns import Pattern, detect_patterns
from .risk import compute_risk
from .storage import Storage

log = logging.getLogger(__name__)

SIGNALS: dict[str, tuple[str, str]] = {
    "strong_buy": ("СИЛЬНО ПОКУПАТЬ", "green"),
    "buy": ("ПОКУПАТЬ", "green"),
    "hold": ("ДЕРЖАТЬ", "orange"),
    "sell": ("ПРОДАВАТЬ", "red"),
    "strong_sell": ("СИЛЬНО ПРОДАВАТЬ", "red"),
}


class ForecastError(RuntimeError):
    """Понятная пользователю ошибка построения прогноза."""


@dataclass
class ForecastResult:
    instrument: Instrument
    generated_at: str
    horizon: int
    current_price: float
    prev_close: float
    change_pct: float
    currency: str
    source: str
    data_date: str
    stale: bool
    warnings: list[str]
    prices: list[float]
    upper: list[float]
    lower: list[float]
    dates: list[str]
    dates_iso: list[str]
    daily_returns: list[float]
    model_total_returns: dict[str, float]
    total_return_pct: float
    target_price: float
    expected_move_pct: float
    z_score: float
    signal: str
    signal_key: str
    signal_color: str
    confidence: float
    confidence_parts: dict[str, float]
    trend_label: str
    trend_up_prob: float
    trend_holdout_acc: float | None
    models: list[dict[str, Any]]
    feature_count: int
    train_samples: int
    drift_shrink: float
    backtest: dict[str, Any] | None
    mtf: dict[str, Any]
    patterns: list[dict[str, Any]]
    tech_signals: list[dict[str, str]]
    tech_summary: dict[str, Any]
    risk: dict[str, Any]
    news: dict[str, Any]
    levels: dict[str, float | None]
    analysis: list[str]
    forecast_table: list[dict[str, Any]]
    history: list[dict[str, Any]]
    indicators_df: pd.DataFrame = field(repr=False)
    elapsed_sec: float = 0.0

    @property
    def ticker(self) -> str:
        return self.instrument.ticker

    @property
    def name(self) -> str:
        return self.instrument.name

    def history_entry(self) -> dict[str, Any]:
        bt = self.backtest or {}
        return {
            "ts": self.generated_at,
            "ticker": self.ticker,
            "name": self.name,
            "category": self.instrument.category,
            "price": round(float(self.current_price), 6),
            "currency": self.currency,
            "days": int(self.horizon),
            "signal": self.signal,
            "signal_key": self.signal_key,
            "return_pct": round(float(self.total_return_pct), 3),
            "confidence": round(float(self.confidence), 1),
            "trend": self.trend_label,
            "target": round(float(self.target_price), 6),
            "backtest_accuracy": bt.get("direction_accuracy"),
            "source": self.source,
        }


def _p(progress: Callable[[str, int], None] | None, message: str, pct: int) -> None:
    if progress:
        try:
            progress(message, int(max(0, min(100, pct))))
        except Exception:  # noqa: BLE001 — прогресс не должен ломать расчёт
            pass


def _truthy(value: Any) -> bool:
    return value is not None and not (isinstance(value, float) and not math.isfinite(value))


def _signal_from_z(z: float) -> str:
    if z >= 0.80:
        return "strong_buy"
    if z >= 0.30:
        return "buy"
    if z > -0.30:
        return "hold"
    if z > -0.80:
        return "sell"
    return "strong_sell"


def _future_dates(last_date: pd.Timestamp, days: int, *, calendar_days: bool) -> pd.DatetimeIndex:
    start = pd.Timestamp(last_date) + pd.Timedelta(days=1)
    if calendar_days:
        return pd.date_range(start=start, periods=days, freq="D")
    return pd.bdate_range(start=start, periods=days)


def _simulate_bands(current: float, prices: list[float], daily_returns: list[float], hist_log: np.ndarray,
                    *, days: int, seed: int, n_paths: int = 2000, block: int = 5) -> tuple[list[float], list[float]]:
    """95%-диапазон: блочный бутстрэп исторических доходностей вокруг траектории прогноза."""
    if len(hist_log) < 20 or days <= 0 or not prices:
        return [p * 0.95 for p in prices], [p * 1.05 for p in prices]
    centered = hist_log - float(np.mean(hist_log))
    n_hist = len(centered)
    block = max(2, min(block, n_hist // 4 if n_hist >= 8 else 2))
    n_hist = len(centered)
    n_blocks = int(math.ceil(days / block))
    rng = np.random.default_rng(seed & 0xFFFFFFFF)
    max_start = max(1, n_hist - block + 1)
    starts = rng.integers(0, max_start, size=(n_paths, n_blocks))
    idx = starts[:, :, None] + np.arange(block)[None, None, :]
    sampled = centered[idx]  # (paths, blocks, block)
    sampled = sampled.reshape(n_paths, n_blocks * block)[:, :days]
    cum_noise = np.cumsum(sampled, axis=1)
    q_lo = np.percentile(cum_noise, 2.5, axis=0)
    q_hi = np.percentile(cum_noise, 97.5, axis=0)
    upper: list[float] = []
    lower: list[float] = []
    for i, p in enumerate(prices):
        lo = float(p * math.exp(float(q_lo[i])))
        hi = float(p * math.exp(float(q_hi[i])))
        lower.append(max(lo, 1e-12))
        upper.append(max(hi, lo, p))
    return lower, upper


class ForecastEngine:
    """Оркестратор: данные → индикаторы → ансамбль → прогноз → риски → аналитика."""

    def __init__(
        self,
        storage: Storage | None = None,
        data_service: DataService | None = None,
        news_service: NewsService | None = None,
        *,
        drift_shrink: float = 1.0,
        mc_paths: int = 2000,
    ) -> None:
        self.storage = storage or Storage()
        self.data_service = data_service or DataService(storage=self.storage)
        self.news_service = news_service or NewsService()
        self.drift_shrink = float(drift_shrink)
        self.mc_paths = int(mc_paths)

    def forecast(
        self,
        instrument: Instrument,
        days: int = 30,
        *,
        fast: bool = False,
        include_news: bool = True,
        include_backtest: bool = True,
        force_refresh: bool = False,
        progress: Callable[[str, int], None] | None = None,
    ) -> ForecastResult:
        t0 = time.time()
        days = int(days)
        if days < 1 or days > 180:
            raise ForecastError("Горизонт прогноза должен быть от 1 до 180 торговых дней")
        try:
            return self._forecast(instrument, days, fast=fast, include_news=include_news,
                                  include_backtest=include_backtest, force_refresh=force_refresh,
                                  progress=progress, t0=t0)
        except ForecastError:
            raise
        except DataError as exc:
            raise ForecastError(str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            log.exception("Ошибка прогноза для %s", instrument.ticker)
            raise ForecastError(f"Внутренняя ошибка расчёта: {str(exc)[:200]}") from exc

    # ------------------------------------------------------------------ #
    def _forecast(self, instrument: Instrument, days: int, *, fast: bool, include_news: bool,
                  include_backtest: bool, force_refresh: bool,
                  progress: Callable[[str, int], None] | None, t0: float) -> ForecastResult:
        _p(progress, "Получение рыночных данных…", 3)
        md: MarketData = self.data_service.get(instrument, force=force_refresh, progress=progress)
        warnings = list(md.warnings)

        df_raw = md.df.copy()
        if len(df_raw) < 120:
            raise ForecastError(
                f"Недостаточно истории по инструменту: {len(df_raw)} баров, требуется минимум 120."
            )
        # Приводим последний бар к актуальной рыночной цене (real-time коррекция).
        last_close = float(df_raw["Close"].iloc[-1])
        live = float(md.live_price) if _truthy(md.live_price) else last_close
        if live > 0 and abs(live / last_close - 1.0) <= 0.25 and abs(live - last_close) > 1e-12:
            idx = df_raw.index[-1]
            df_raw.loc[idx, "Close"] = live
            df_raw.loc[idx, "High"] = max(float(df_raw["High"].iloc[-1]), live)
            df_raw.loc[idx, "Low"] = min(float(df_raw["Low"].iloc[-1]), live)
            current_price = float(live)
        else:
            current_price = last_close
        prev_close = float(md.prev_close) if _truthy(md.prev_close) and md.prev_close > 0 else float(df_raw["Close"].iloc[-2])
        if abs(prev_close - current_price) < 1e-12 and len(df_raw) >= 2:
            prev_close = float(df_raw["Close"].iloc[-2])
        change_pct = (current_price / prev_close - 1.0) * 100.0 if prev_close else 0.0
        last_date = pd.Timestamp(df_raw.index[-1])

        _p(progress, "Расчёт 50+ технических индикаторов…", 11)
        df_ind = compute_indicators(df_raw)
        calendar_days = instrument.category == CATEGORY_CRYPTO
        future_dates = _future_dates(last_date, days, calendar_days=calendar_days)

        # Волатильность за горизонт (нужна для масштаба сигнала и защитных ограничений)
        hist_log = np.log(df_raw["Close"].astype(float)).diff().dropna().tail(504).to_numpy(dtype=float)
        hist_log = hist_log[np.isfinite(hist_log)]
        daily_vol = float(np.std(hist_log[-120:])) if len(hist_log) >= 20 else (float(np.std(hist_log)) if len(hist_log) else 0.015)
        if not math.isfinite(daily_vol) or daily_vol <= 0:
            daily_vol = 0.015
        sigma_h = daily_vol * math.sqrt(days)
        expected_move_pct = sigma_h * 100.0

        # ---- Прямой прогноз на горизонт h (direct multi-horizon) --------------
        # Цель обучения: y_h = log(Close[t+h] / Close[t]); эмбарго h баров в CV.
        try:
            X_h, y_h, feature_cols = build_feature_dataset(df_ind, horizon=days)
        except ValueError as exc:
            raise ForecastError(f"Недостаточно данных для обучения модели: {exc}") from exc
        if len(X_h) < 45:
            raise ForecastError(
                f"Недостаточно истории для обучения горизонту {days} дн.: доступно {len(X_h)} наблюдений (нужно ≥ 45)."
            )

        _p(progress, "Walk-forward валидация 6 ML-моделей…", 20)
        ens = train_ensemble(X_h, y_h, fast=fast, embargo=days, horizon=days, progress=progress)

        # Классификатор направления на горизонт (с эмбарго и честным holdout).
        # В облегчённом режиме сравнения классификатор пропускается для скорости.
        clf = None
        prob_up, holdout_acc = 0.5, float("nan")
        if not fast:
            log_all = np.log(df_ind["Close"].astype(float))
            fwd_h = log_all.shift(-days) - log_all
            up_h = (fwd_h > 0).astype(float).reindex(X_h.index)
            mask_up = up_h.notna()
            X_up = X_h.loc[mask_up]
            up = up_h[mask_up].astype(int)
            clf, prob_up, holdout_acc = train_direction_model(X_up, up, embargo=days, progress=progress)
        trend_label = "Восходящий" if prob_up >= 0.57 else ("Нисходящий" if prob_up <= 0.43 else "Боковой")
        trend_acc = holdout_acc if (holdout_acc is not None and math.isfinite(holdout_acc)) else None

        # Прогноз ансамбля на последнем доступном баре
        _p(progress, f"Прямой прогноз на {days} торговых дней…", 54)
        last_row = df_ind[ens.feature_cols].iloc[-1]
        pred_log, per_model_log = ens.predict_row(last_row)
        if not math.isfinite(pred_log):
            raise ForecastError("Модель вернула некорректный прогноз")
        safety = 2.5 * max(sigma_h, 1e-6)
        total_log = float(np.clip(float(pred_log) * self.drift_shrink, -safety, safety))
        model_total_returns: dict[str, float] = {}
        for key, val in per_model_log.items():
            v = float(val) * self.drift_shrink
            v = max(-1.5 * max(safety, 0.05), min(1.5 * max(safety, 0.05), v))
            model_total_returns[key] = (math.exp(v) - 1.0) * 100.0

        target = float(current_price * math.exp(total_log))
        total_return_pct = (math.exp(total_log) - 1.0) * 100.0
        daily_step = total_log / days
        prices: list[float] = [float(current_price * math.exp(daily_step * (i + 1))) for i in range(days)]
        daily_returns: list[float] = [float(daily_step)] * days

        # 95%-диапазон: блочный бутстрэп исторических доходностей вокруг траектории прогноза
        _p(progress, "Оценка доверительного диапазона…", 62)
        z = total_log / max(sigma_h, 1e-9)
        seed = (zlib.crc32(instrument.ticker.encode("utf-8")) & 0xFFFFFFFF) ^ (days * 1000003) ^ (int(abs(current_price) * 100) & 0x7FFFFFFF)
        lower, upper = _simulate_bands(current_price, prices, daily_returns, hist_log, days=days, seed=seed,
                                       n_paths=self.mc_paths)

        # Multi-timeframe
        _p(progress, "Multi-timeframe анализ (день/неделя/месяц)…", 67)
        mtf = multi_timeframe_analysis(df_raw, df_ind_daily=df_ind)
        alignment = mtf_alignment(mtf, 1 if total_log >= 0 else -1)

        # Бэктест
        backtest: dict[str, Any] | None = None
        if include_backtest:
            try:
                backtest = run_backtest(df_raw, horizon_days=90, step=30, fast=fast, progress=progress)
            except Exception as exc:  # noqa: BLE001
                log.warning("Бэктест не выполнен: %s", exc)
                warnings.append("Бэктест не выполнен из-за нехватки данных или ошибки расчёта.")

        # Технический анализ и паттерны
        _p(progress, "Технический анализ и поиск паттернов…", 82)
        tech_signals, tech_summary = technical_summary(df_ind)
        patterns: list[Pattern] = detect_patterns(df_ind)

        # Сигнал и уверенность
        signal_key = _signal_from_z(z)
        signal_note = ""
        overall_mtf = float(mtf.get("overall_score", 0.0))
        if signal_key == "strong_buy" and overall_mtf < -0.30:
            signal_key = "hold"
            signal_note = "Сильный сигнал покупки смягчён до «ДЕРЖАТЬ»: старшие таймфреймы медвежьи."
        elif signal_key == "strong_sell" and overall_mtf > 0.30:
            signal_key = "hold"
            signal_note = "Сильный сигнал продажи смягчён до «ДЕРЖАТЬ»: старшие таймфреймы бычьи."
        signal_label, signal_color = SIGNALS[signal_key]

        f_sign = 1 if total_log >= 0 else -1
        agreement_num = 0.0
        agreement_den = 0.0
        for key, w in ens.weights.items():
            if key not in model_total_returns:
                continue
            mr = model_total_returns[key]
            sign_match = 1.0 if (mr > 0 and f_sign > 0) or (mr < 0 and f_sign < 0) else 0.0
            if abs(mr) < 0.05:
                sign_match = 0.5
            agreement_num += w * sign_match
            agreement_den += w
        agreement = agreement_num / agreement_den if agreement_den > 0 else 0.5

        strength = min(1.0, abs(z) / 1.0)
        has_bt = bool(backtest and backtest.get("direction_accuracy") is not None)
        if has_bt and backtest is not None:
            acc = float(backtest["direction_accuracy"])
            bt_part = float(np.clip(0.35 + (acc - 50.0) / 40.0, 0.15, 0.95))
        else:
            bt_part = 0.5
        mtf_part = float(np.clip(alignment, 0.0, 1.0))
        prob_for_dir = prob_up if f_sign > 0 else (1.0 - prob_up)
        trend_part = float(np.clip(0.35 + (prob_for_dir - 0.5) * 1.4, 0.25, 0.90))
        # Если часть компонентов недоступна (режим сравнения / без бэктеста), веса пересчитываются.
        weighted_parts: list[tuple[float, float]] = [(0.28, agreement), (0.12, strength), (0.20, mtf_part)]
        if has_bt:
            weighted_parts.append((0.25, bt_part))
        if not fast and clf is not None:
            weighted_parts.append((0.15, trend_part))
        w_total = sum(w for w, _ in weighted_parts) or 1.0
        composite = sum(w * v for w, v in weighted_parts) / w_total
        confidence = float(np.clip(20.0 + 72.0 * composite, 20.0, 92.0))
        confidence_parts = {
            "agreement": round(agreement * 100.0, 1),
            "strength": round(strength * 100.0, 1),
            "backtest": round(bt_part * 100.0, 1),
            "mtf": round(mtf_part * 100.0, 1),
            "trend": round(trend_part * 100.0, 1),
        }

        # Риски и ключевые уровни
        _p(progress, "Расчёт рисков и ключевых уровней…", 86)
        try:
            risk = compute_risk(df_raw, forecast_return_pct=total_return_pct)
        except ValueError as exc:
            raise ForecastError(f"Не удалось рассчитать риски: {exc}") from exc
        levels = self._build_levels(df_raw, df_ind, current_price, target)
        levels["upper_95"] = float(upper[-1])
        levels["lower_95"] = float(lower[-1])

        # Новости и тональность
        news: dict[str, Any]
        if include_news and self.news_service is not None:
            _p(progress, "Загрузка новостей и оценка тональности…", 90)
            try:
                news = self.news_service.get_news(instrument)
            except Exception as exc:  # noqa: BLE001
                log.warning("Новости не загружены для %s: %s", instrument.ticker, exc)
                news = {"items": [], "score": 0.0, "label": "нет данных", "label_key": "unknown", "count": 0,
                        "errors": [str(exc)[:120]], "general_fallback": False, "sources": [], "heuristic": True}
        else:
            news = {"items": [], "score": 0.0, "label": "не загружались", "label_key": "unknown", "count": 0,
                    "errors": [], "general_fallback": False, "sources": [], "heuristic": True}

        # Даты и таблица прогноза
        dates_disp = [d.strftime("%d.%m.%Y") for d in future_dates]
        dates_iso = [d.strftime("%Y-%m-%d") for d in future_dates]
        forecast_table: list[dict[str, Any]] = []
        prev_p = current_price
        for i in range(days):
            daily_chg = (prices[i] / prev_p - 1.0) * 100.0 if prev_p else 0.0
            forecast_table.append({
                "day": i + 1,
                "date": dates_disp[i],
                "date_iso": dates_iso[i],
                "price": float(prices[i]),
                "upper": float(upper[i]),
                "lower": float(lower[i]),
                "change_pct": float((prices[i] / current_price - 1.0) * 100.0),
                "daily_change_pct": float(daily_chg),
                "arrow": "▲" if daily_returns[i] > 0.00005 else ("▼" if daily_returns[i] < -0.00005 else "•"),
            })
            prev_p = prices[i]
        history = [
            {"date": idx.strftime("%d.%m.%Y"), "close": float(val)}
            for idx, val in df_raw["Close"].tail(120).items()
        ]
        patterns_dict = [
            {"name": p.name, "strength": p.strength, "direction": p.direction, "direction_ru": p.direction_ru,
             "description": p.description}
            for p in patterns
        ]

        result = ForecastResult(
            instrument=instrument,
            generated_at=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            horizon=days,
            current_price=float(current_price),
            prev_close=float(prev_close),
            change_pct=float(change_pct),
            currency=md.currency or instrument.currency,
            source=md.source,
            data_date=last_date.strftime("%d.%m.%Y"),
            stale=bool(md.stale),
            warnings=warnings,
            prices=prices,
            upper=upper,
            lower=lower,
            dates=dates_disp,
            dates_iso=dates_iso,
            daily_returns=daily_returns,
            model_total_returns=model_total_returns,
            total_return_pct=float(total_return_pct),
            target_price=float(target),
            expected_move_pct=float(expected_move_pct),
            z_score=float(z),
            signal=signal_label,
            signal_key=signal_key,
            signal_color=signal_color,
            confidence=float(round(confidence, 1)),
            confidence_parts=confidence_parts,
            trend_label=trend_label,
            trend_up_prob=float(prob_up),
            trend_holdout_acc=None if trend_acc is None else float(round(trend_acc, 4)),
            models=[ms.to_dict() for ms in ens.scores],
            feature_count=len(feature_cols),
            train_samples=len(X_h),
            drift_shrink=float(self.drift_shrink),
            backtest=backtest,
            mtf=mtf,
            patterns=patterns_dict,
            tech_signals=[s.to_dict() for s in tech_signals],
            tech_summary=tech_summary,
            risk=risk,
            news=news,
            levels=levels,
            analysis=[],
            forecast_table=forecast_table,
            history=history,
            indicators_df=df_ind,
            elapsed_sec=float(time.time() - t0),
        )
        result.analysis = self._build_analysis(result, signal_note=signal_note)
        result.elapsed_sec = float(time.time() - t0)
        _p(progress, "Готово", 100)
        return result

    # ------------------------------------------------------------------ #
    @staticmethod
    def _build_levels(df_raw: pd.DataFrame, df_ind: pd.DataFrame, current: float, target: float) -> dict[str, float | None]:
        last = df_ind.iloc[-1]
        atr = float(last.get("ATR", current * 0.02)) if _truthy(last.get("ATR", np.nan)) else current * 0.02
        atr = max(atr, current * 0.001)
        low20 = float(df_raw["Low"].tail(20).min())
        high20 = float(df_raw["High"].tail(20).max())
        stop_long = max(current - 1.5 * atr, 1e-12)
        stop_short = current + 1.5 * atr
        chandelier_long = float(last.get("Chandelier_Long", np.nan)) if _truthy(last.get("Chandelier_Long", np.nan)) else None
        chandelier_short = float(last.get("Chandelier_Short", np.nan)) if _truthy(last.get("Chandelier_Short", np.nan)) else None
        rr_long = ((target - current) / (current - stop_long)) if target > current and current > stop_long else None
        rr_short = ((current - target) / (stop_short - current)) if target < current and stop_short > current else None
        return {
            "support": low20,
            "resistance": high20,
            "atr": float(atr),
            "stop_long": float(stop_long),
            "stop_short": float(stop_short),
            "chandelier_long": chandelier_long,
            "chandelier_short": chandelier_short,
            "target": float(target),
            "upper_95": None,
            "lower_95": None,
            "rr_long": None if rr_long is None else float(rr_long),
            "rr_short": None if rr_short is None else float(rr_short),
        }

    @staticmethod
    def _build_analysis(r: ForecastResult, *, signal_note: str = "") -> list[str]:
        cur = r.currency
        lines: list[str] = []
        src_note = " (данные из кэша)" if r.stale else ""
        lines.append(
            f"Актив «{r.name}» ({r.ticker}) торгуется на уровне {fmt_money(r.current_price, cur)} "
            f"(изменение за день {fmt_pct(r.change_pct)}). Источник: {r.source}, данные на {r.data_date}{src_note}."
        )
        direction = "рост" if r.total_return_pct >= 0 else "снижение"
        lines.append(
            f"Ансамбль из {sum(1 for m in r.models if m.get('ok'))} ML-моделей прогнозирует {direction} на "
            f"{fmt_pct(r.total_return_pct)} за {r.horizon} торговых дней (прямой прогноз на горизонт, walk-forward "
            f"валидация с эмбарго {r.horizon} баров). Целевой уровень: {fmt_money(r.target_price, cur)}; "
            f"95%-диапазон: {fmt_money(r.lower[-1], cur)} — {fmt_money(r.upper[-1], cur)}."
        )
        lines.append(
            f"Сигнал: {r.signal}. Уверенность модели: {r.confidence:.0f}% (согласие моделей "
            f"{r.confidence_parts['agreement']:.0f}%, бэктест {r.confidence_parts['backtest']:.0f}%, "
            f"MTF {r.confidence_parts['mtf']:.0f}%, сила сигнала {r.confidence_parts['strength']:.0f}%). "
            f"Ожидаемый случайный размах за горизонт: ±{r.expected_move_pct:.2f}%."
        )
        if signal_note:
            lines.append(signal_note)
        ts = r.tech_summary
        lines.append(
            f"Техническая картина: {ts.get('verdict', '—')} (покупка: {ts.get('buy', 0)}, продажа: {ts.get('sell', 0)}, "
            f"нейтрально: {ts.get('neutral', 0)}). Multi-timeframe: {r.mtf.get('verdict', '—')} "
            f"(интегральная оценка {r.mtf.get('overall_score', 0.0):+.2f} из [-1; +1])."
        )
        if r.patterns:
            pat = "; ".join(f"{p['name']} ({p['direction_ru']})" for p in r.patterns[:5])
            lines.append(f"Обнаруженные паттерны: {pat}.")
        else:
            lines.append("Выраженных свечных или графических паттернов на последнем баре не обнаружено.")
        rk = r.risk
        lines.append(
            f"Риск: {rk['risk_level']} ({rk['risk_score']}/10). Дневной VaR 95%: {fmt_pct(rk['var_95'])}; "
            f"годовая волатильность: {rk['annual_volatility']:.1f}%; максимальная просадка за 2 года: {rk['max_drawdown']:.1f}%."
        )
        bt = r.backtest
        if bt:
            lines.append(
                f"Walk-forward бэктест ({bt['test_days']} торг. дней): точность направления {bt['direction_accuracy']:.1f}%, "
                f"стратегия {fmt_pct(bt['strategy_return'])} против buy & hold {fmt_pct(bt['buy_hold_return'])} "
                f"(издержки {bt['cost_per_side_pct']:.2f}% за сделку, сделок: {bt['trades']})."
            )
        else:
            lines.append("Бэктест на истории не рассчитан (недостаточно данных).")
        nw = r.news
        if nw.get("items"):
            fb = " Показан общий новостной фон (по активу совпадений мало)." if nw.get("general_fallback") else ""
            lines.append(
                f"Новостной фон: {nw.get('label', '—')} (оценка {nw.get('score', 0.0):+.2f} по {nw.get('count', 0)} заголовкам; "
                f"словарная эвристика).{fb}"
            )
        elif nw.get("errors"):
            lines.append("Новости временно недоступны — прогноз построен без новостного фактора.")
        lines.append(
            "Важно: рынок стохастичен, а прошлые закономерности не гарантируют будущую доходность. "
            "Прогноз и уверенность — расчётные оценки модели; материал не является индивидуальной инвестиционной рекомендацией."
        )
        return lines
