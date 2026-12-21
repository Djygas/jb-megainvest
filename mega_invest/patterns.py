# -*- coding: utf-8 -*-
"""Обнаружение свечных и графических паттернов (12+ паттернов)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Pattern:
    name: str
    strength: float          # 0..1 — эвристическая выраженность
    direction: str           # "bullish" | "bearish" | "neutral"
    description: str = ""

    @property
    def direction_ru(self) -> str:
        return {"bullish": "бычий", "bearish": "медвежий", "neutral": "нейтральный"}.get(self.direction, self.direction)


def detect_patterns(df: pd.DataFrame) -> list[Pattern]:
    """Анализирует последние свечи и возвращает список найденных паттернов.

    Ожидает колонки Open/High/Low/Close (Volume — опционально).
    """
    if df is None or len(df) < 2:
        return []
    d = df.dropna(subset=["Open", "High", "Low", "Close"])
    if len(d) < 2:
        return []
    close = d["Close"].astype(float)
    high = d["High"].astype(float)
    low = d["Low"].astype(float)
    open_ = d["Open"].astype(float)
    volume = d["Volume"].astype(float) if "Volume" in d.columns else pd.Series(0.0, index=d.index)

    last = d.iloc[-1]
    prev = d.iloc[-2]
    found: list[Pattern] = []

    def body(row: pd.Series) -> float:
        return abs(float(row["Close"]) - float(row["Open"]))

    last_body = body(last)
    prev_body = body(prev)
    last_bull = float(last["Close"]) > float(last["Open"])
    last_bear = float(last["Close"]) < float(last["Open"])
    prev_bull = float(prev["Close"]) > float(prev["Open"])
    prev_bear = float(prev["Close"]) < float(prev["Open"])
    lower_shadow = min(float(last["Close"]), float(last["Open"])) - float(last["Low"])
    upper_shadow = float(last["High"]) - max(float(last["Close"]), float(last["Open"]))

    # 1-2. Поглощение
    if (last_bull and prev_bear and prev_body > 0
            and float(last["Open"]) <= float(prev["Close"]) + 1e-12
            and float(last["Close"]) >= float(prev["Open"]) - 1e-12
            and last_body > prev_body):
        found.append(Pattern("Бычье поглощение", 0.78, "bullish", "Текущая белая свеча полностью перекрывает предыдущую чёрную."))
    if (last_bear and prev_bull and prev_body > 0
            and float(last["Open"]) >= float(prev["Close"]) - 1e-12
            and float(last["Close"]) <= float(prev["Open"]) + 1e-12
            and last_body > prev_body):
        found.append(Pattern("Медвежье поглощение", 0.78, "bearish", "Текущая чёрная свеча полностью перекрывает предыдущую белую."))

    # 3-4. Молот / Падающая звезда
    if last_body > 0 and lower_shadow >= 2.0 * last_body and upper_shadow <= 0.35 * lower_shadow:
        found.append(Pattern("Молот", 0.66, "bullish", "Длинная нижняя тень при небольшом теле — давление продавцов выкуплено."))
    if last_body > 0 and upper_shadow >= 2.0 * last_body and lower_shadow <= 0.35 * upper_shadow:
        found.append(Pattern("Падающая звезда", 0.66, "bearish", "Длинная верхняя тень — рост встретил сопротивление продавцов."))

    # 5. Доджи
    last_close = float(last["Close"])
    if last_close > 0 and last_body / last_close <= 0.001:
        found.append(Pattern("Доджи", 0.40, "neutral", "Открытие и закрытие почти совпали — неопределённость на рынке."))

    # 6-7. Три солдата / три ворона
    if len(d) >= 3:
        d3 = d.iloc[-3:]
        o3, c3 = d3["Open"].astype(float), d3["Close"].astype(float)
        if bool((c3 > o3).all()) and c3.iloc[0] < c3.iloc[1] < c3.iloc[2] and o3.iloc[1] >= o3.iloc[0] and o3.iloc[2] >= o3.iloc[1]:
            found.append(Pattern("Три белых солдата", 0.82, "bullish", "Три последовательные растущие белые свечи."))
        if bool((c3 < o3).all()) and c3.iloc[0] > c3.iloc[1] > c3.iloc[2] and o3.iloc[1] <= o3.iloc[0] and o3.iloc[2] <= o3.iloc[1]:
            found.append(Pattern("Три чёрных ворона", 0.82, "bearish", "Три последовательные падающие чёрные свечи."))

    # 8-9. Пробой канала Дончиана (сравнение с максимумом/минимумом предыдущих 20 баров)
    if len(d) >= 21:
        prev_high20 = float(high.iloc[-21:-1].max())
        prev_low20 = float(low.iloc[-21:-1].min())
        if last_close > prev_high20:
            found.append(Pattern("Пробой вверх (Donchian 20)", 0.74, "bullish", f"Цена закрылась выше 20-дневного максимума {prev_high20:,.2f}."))
        elif last_close < prev_low20:
            found.append(Pattern("Пробой вниз (Donchian 20)", 0.74, "bearish", f"Цена закрылась ниже 20-дневного минимума {prev_low20:,.2f}."))

    # 10. Сжатие волатильности
    if len(d) >= 80:
        sma20 = close.rolling(20).mean()
        std20 = close.rolling(20).std(ddof=0)
        width = (4.0 * std20 / sma20.replace(0.0, np.nan)).dropna()
        if len(width) >= 60 and width.iloc[-1] < 0.62 * float(width.iloc[-61:-1].mean()):
            found.append(Pattern("Сжатие волатильности", 0.56, "neutral", "Ширина полос Боллинджера заметно ниже средней — рынок готовится к импульсу."))

    # 11. Золотой / мёртвый крест SMA50/SMA200
    if len(d) >= 201:
        sma50 = close.rolling(50).mean()
        sma200 = close.rolling(200).mean()
        a_prev, a_now = float(sma50.iloc[-2]), float(sma50.iloc[-1])
        b_prev, b_now = float(sma200.iloc[-2]), float(sma200.iloc[-1])
        if all(np.isfinite([a_prev, a_now, b_prev, b_now])):
            if a_prev <= b_prev and a_now > b_now:
                found.append(Pattern("Золотой крест (SMA50/SMA200)", 0.72, "bullish", "SMA 50 пересекла SMA 200 снизу вверх."))
            elif a_prev >= b_prev and a_now < b_now:
                found.append(Pattern("Мёртвый крест (SMA50/SMA200)", 0.72, "bearish", "SMA 50 пересекла SMA 200 сверху вниз."))

    # 12. Импульс объёма
    if len(d) >= 21:
        avg_vol = float(volume.iloc[-21:-1].mean())
        prev_c = float(prev["Close"])
        chg = (last_close / prev_c - 1.0) if prev_c else 0.0
        if avg_vol > 0 and float(last["Volume"]) > 2.0 * avg_vol and abs(chg) >= 0.01:
            direction = "bullish" if chg > 0 else "bearish"
            found.append(Pattern("Импульс объёма", 0.58, direction,
                                 f"Объём выше среднего в {float(last['Volume']) / avg_vol:.1f} раза при движении {chg * 100:+.1f}%."))

    # 13. Экстремумы RSI (если индикаторы уже посчитаны)
    if "RSI_14" in d.columns:
        rsi_val = float(pd.to_numeric(d["RSI_14"], errors="coerce").iloc[-1])
        if np.isfinite(rsi_val):
            if rsi_val < 25:
                found.append(Pattern("Экстремальная перепроданность (RSI < 25)", 0.52, "bullish", f"RSI(14) = {rsi_val:.1f}."))
            elif rsi_val > 75:
                found.append(Pattern("Экстремальная перекупленность (RSI > 75)", 0.52, "bearish", f"RSI(14) = {rsi_val:.1f}."))

    # Удаляем возможные дубликаты по имени
    unique: list[Pattern] = []
    seen: set[str] = set()
    for p in found:
        if p.name not in seen:
            unique.append(p)
            seen.add(p.name)
    return unique
