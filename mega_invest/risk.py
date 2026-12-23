# -*- coding: utf-8 -*-
"""Метрики риска и стресс-оценка актива."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def _finite(value: float, default: float = 0.0) -> float:
    try:
        v = float(value)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def compute_risk(df: pd.DataFrame, forecast_return_pct: float | None = None, window: int = 504,
                 corridor_width_pct: float | None = None) -> dict:
    """Считает VaR/CVaR, Sharpe, Sortino, просадку, CAGR и интегральную оценку риска (0–10).

    Используется окно последних ~2 лет торговых дней (504 бара), чтобы метрики
    отражали текущий режим волатильности, а не только давнюю историю.

    ``corridor_width_pct`` (v6.0) — нормированная ширина прогнозного коридора
    (p95/p50 − 1)·100% на конце горизонта; добавляет к оценке риска до 2 баллов
    (широкий коридор = выше неопределённость прогноза). Если параметр не задан,
    поведение и оценка полностью совпадают с v5.0.1.
    """
    if df is None or len(df) < 3 or "Close" not in df.columns:
        raise ValueError("Недостаточно данных для расчёта риска")
    close = pd.to_numeric(df["Close"], errors="coerce").dropna().astype(float)
    close = close[close > 0]
    if len(close) < 3:
        raise ValueError("Недостаточно данных для расчёта риска")
    close_w = close.tail(window + 1)
    ret = close_w.pct_change().dropna()
    ret = ret[np.isfinite(ret)]
    if len(ret) < 2:
        raise ValueError("Недостаточно данных для расчёта риска")
    log_ret = np.log(close_w).diff().dropna()

    var_95 = float(np.percentile(ret, 5) * 100.0)
    var_99 = float(np.percentile(ret, 1) * 100.0)
    tail = ret[ret <= np.percentile(ret, 5)]
    cvar_95 = float(tail.mean() * 100.0) if len(tail) else var_95

    std = float(ret.std(ddof=0))
    mean = float(ret.mean())
    annual_vol = std * math.sqrt(252.0) * 100.0
    sharpe = (mean / std * math.sqrt(252.0)) if std > 0 else 0.0
    downside = ret[ret < 0]
    downside_dev = float(np.sqrt(np.mean(np.square(np.minimum(ret, 0.0))))) if len(ret) else 0.0
    sortino = (mean * 252.0 / (downside_dev * math.sqrt(252.0))) if downside_dev > 0 else 0.0

    equity = close_w / close_w.iloc[0]
    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    max_dd = float(drawdown.min() * 100.0)

    n_days = len(close_w) - 1
    years = max(n_days / 252.0, 1e-6)
    growth = float(close_w.iloc[-1] / close_w.iloc[0])
    cagr = (growth ** (1.0 / years) - 1.0) * 100.0 if growth > 0 else -100.0
    calmar = (cagr / abs(max_dd)) if max_dd < -1e-9 else 0.0
    skew = float(log_ret.skew()) if len(log_ret) > 2 else 0.0
    worst_day = float(ret.min() * 100.0)
    best_day = float(ret.max() * 100.0)

    # --- Интегральная оценка риска 0–10 ---------------------------------------
    score = 0
    factors: list[str] = []

    def add(points: int, reason: str) -> None:
        nonlocal score
        score += points
        if reason:
            factors.append(reason)

    if annual_vol > 45:
        add(3, f"Очень высокая волатильность ({annual_vol:.1f}% годовых)")
    elif annual_vol > 25:
        add(2, f"Повышенная волатильность ({annual_vol:.1f}% годовых)")
    elif annual_vol > 15:
        add(1, f"Умеренная волатильность ({annual_vol:.1f}% годовых)")

    if max_dd < -40:
        add(3, f"Глубокая историческая просадка ({max_dd:.1f}%)")
    elif max_dd < -25:
        add(2, f"Существенная просадка ({max_dd:.1f}%)")
    elif max_dd < -12:
        add(1, f"Умеренная просадка ({max_dd:.1f}%)")

    if var_95 < -4.0:
        add(2, f"Высокий дневной VaR 95% ({var_95:.2f}%)")
    elif var_95 < -2.5:
        add(1, f"Повышенный дневной VaR 95% ({var_95:.2f}%)")

    if sharpe < 0:
        add(2, f"Отрицательный Sharpe Ratio ({sharpe:.2f})")
    elif sharpe < 0.5:
        add(1, f"Низкий Sharpe Ratio ({sharpe:.2f})")

    if sortino < 0:
        add(1, f"Отрицательный Sortino Ratio ({sortino:.2f})")

    base_score = int(min(10, max(0, score)))
    corridor_points = 0
    width_val: float | None = None
    if corridor_width_pct is not None:
        try:
            w = float(corridor_width_pct)
            if math.isfinite(w) and w >= 0:
                width_val = w
        except (TypeError, ValueError):
            width_val = None
    if width_val is not None:
        if width_val >= 35.0:
            corridor_points = 2
        elif width_val >= 15.0:
            corridor_points = 1
        if corridor_points:
            add(corridor_points, f"Широкий прогнозный коридор: p95/p50 = +{width_val:.1f}%")
    score = int(min(10, max(0, base_score + corridor_points)))
    if score >= 7:
        level, key = "ВЫСОКИЙ РИСК", "high"
    elif score >= 4:
        level, key = "УМЕРЕННЫЙ РИСК", "medium"
    elif score >= 2:
        level, key = "НИЗКИЙ РИСК", "low"
    else:
        level, key = "МИНИМАЛЬНЫЙ РИСК", "minimal"

    recommendations: list[str] = []
    if annual_vol > 30:
        recommendations.append("Высокая волатильность: ограничьте долю актива в портфеле и используйте стоп-лосс.")
    if max_dd < -20:
        recommendations.append("Историческая просадка велика: убедитесь, что готовы к колебаниям такого масштаба.")
    if sharpe < 0.5:
        recommendations.append("Доходность на единицу риска невысока: сравните актив с альтернативами (ETF, облигации).")
    if var_95 < -2.5:
        recommendations.append("Существенный дневной риск: диверсифицируйте портфель по классам активов.")
    if forecast_return_pct is not None and forecast_return_pct > 5:
        recommendations.append("Прогноз модели позитивный, но это оценка, а не гарантия — соблюдайте правила риска.")
    if forecast_return_pct is not None and forecast_return_pct < -5:
        recommendations.append("Прогноз модели негативный: рассмотрите сокращение позиции или хеджирование.")
    if corridor_points >= 1:
        recommendations.append("Прогнозный коридор широкий: фактическая цена может отклониться сильнее точечного прогноза — учитывайте это в размере позиции.")
    if not recommendations:
        recommendations.append("Риск-профиль относительно умеренный: соблюдайте лимит на один инструмент (например, до 10–15% портфеля).")
    recommendations.append("Решение принимайте самостоятельно; материал не является инвестиционной рекомендацией.")

    return {
        "window_days": int(n_days),
        "var_95": _finite(var_95),
        "var_99": _finite(var_99),
        "cvar_95": _finite(cvar_95),
        "annual_volatility": _finite(annual_vol),
        "sharpe": _finite(sharpe),
        "sortino": _finite(sortino),
        "max_drawdown": _finite(max_dd),
        "annual_return": _finite(cagr),
        "calmar": _finite(calmar),
        "skew": _finite(skew),
        "worst_day": _finite(worst_day),
        "best_day": _finite(best_day),
        "risk_score": score,
        "base_risk_score": base_score,
        "risk_level": level,
        "risk_key": key,
        "risk_factors": factors,
        "corridor_width_pct": None if width_val is None else round(float(width_val), 2),
        "corridor_risk_points": int(corridor_points),
        "recommendations": recommendations,
    }
