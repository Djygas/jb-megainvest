# -*- coding: utf-8 -*-
"""Технический анализ, multi-timeframe оценка и вспомогательные сигналы."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .indicators import compute_indicators


@dataclass(frozen=True)
class TechSignal:
    name: str
    value: str
    signal: str
    stance: str          # "buy" | "sell" | "neutral"
    comment: str = ""

    def to_dict(self) -> dict[str, str]:
        return {"name": self.name, "value": self.value, "signal": self.signal, "stance": self.stance, "comment": self.comment}


def _f(row: pd.Series, key: str, default: float = float("nan")) -> float:
    try:
        v = float(row.get(key, default))
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _fmt_price(v: float) -> str:
    if not math.isfinite(v):
        return "—"
    a = abs(v)
    if a >= 1000:
        return f"{v:,.2f}".replace(",", " ")
    if a >= 10:
        return f"{v:.2f}"
    if a >= 1:
        return f"{v:.3f}"
    return f"{v:.4f}"


def technical_summary(df_ind: pd.DataFrame) -> tuple[list[TechSignal], dict[str, Any]]:
    """Сводка технических сигналов по последнему бару."""
    if df_ind is None or len(df_ind) == 0:
        return [], {"verdict": "НЕТ ДАННЫХ", "key": "neutral", "color_key": "orange",
                    "buy": 0, "sell": 0, "neutral": 0, "score": 0.0}
    valid = df_ind.dropna(subset=["Close"])
    if len(valid) == 0:
        return [], {"verdict": "НЕТ ДАННЫХ", "key": "neutral", "color_key": "orange",
                    "buy": 0, "sell": 0, "neutral": 0, "score": 0.0}
    last = valid.iloc[-1]
    close = _f(last, "Close")
    signals: list[TechSignal] = []

    def add(name: str, value: str, signal: str, stance: str, comment: str = "") -> None:
        signals.append(TechSignal(name, value, signal, stance, comment))

    rsi = _f(last, "RSI_14")
    if math.isfinite(rsi):
        if rsi < 30:
            add("RSI (14)", f"{rsi:.1f}", "Покупать", "buy", "Зона перепроданности (< 30)")
        elif rsi > 70:
            add("RSI (14)", f"{rsi:.1f}", "Продавать", "sell", "Зона перекупленности (> 70)")
        else:
            add("RSI (14)", f"{rsi:.1f}", "Нейтрально", "neutral", "Рабочий диапазон 30–70")

    macd, macd_sig = _f(last, "MACD"), _f(last, "MACD_Signal")
    if math.isfinite(macd) and math.isfinite(macd_sig):
        if macd > macd_sig:
            add("MACD", f"{macd:.4f} > {macd_sig:.4f}", "Бычий", "buy", "MACD выше сигнальной линии")
        else:
            add("MACD", f"{macd:.4f} ≤ {macd_sig:.4f}", "Медвежий", "sell", "MACD ниже сигнальной линии")

    sk = _f(last, "Stoch_K")
    if math.isfinite(sk):
        if sk < 20:
            add("Стохастик %K", f"{sk:.1f}", "Покупать", "buy", "Перепроданность (< 20)")
        elif sk > 80:
            add("Стохастик %K", f"{sk:.1f}", "Продавать", "sell", "Перекупленность (> 80)")
        else:
            add("Стохастик %K", f"{sk:.1f}", "Нейтрально", "neutral", "Середина диапазона")

    adx, pdi, mdi = _f(last, "ADX"), _f(last, "Plus_DI"), _f(last, "Minus_DI")
    if math.isfinite(adx) and math.isfinite(pdi) and math.isfinite(mdi):
        if adx > 25 and pdi > mdi:
            add("ADX (14)", f"{adx:.1f}", "Сильный тренд ↑", "buy", "ADX > 25, +DI выше −DI")
        elif adx > 25 and mdi > pdi:
            add("ADX (14)", f"{adx:.1f}", "Сильный тренд ↓", "sell", "ADX > 25, −DI выше +DI")
        else:
            add("ADX (14)", f"{adx:.1f}", "Слабый тренд", "neutral", "ADX ≤ 25 — выраженного тренда нет")

    bb = _f(last, "BB_Position")
    if math.isfinite(bb):
        if bb < 0.2:
            add("Полосы Боллинджера", f"позиция {bb:.2f}", "Покупать", "buy", "Цена у нижней границы")
        elif bb > 0.8:
            add("Полосы Боллинджера", f"позиция {bb:.2f}", "Продавать", "sell", "Цена у верхней границы")
        else:
            add("Полосы Боллинджера", f"позиция {bb:.2f}", "Нейтрально", "neutral", "Внутри полос")

    wr = _f(last, "Williams_R")
    if math.isfinite(wr):
        if wr < -80:
            add("Williams %R", f"{wr:.1f}", "Покупать", "buy", "Перепроданность (< −80)")
        elif wr > -20:
            add("Williams %R", f"{wr:.1f}", "Продавать", "sell", "Перекупленность (> −20)")
        else:
            add("Williams %R", f"{wr:.1f}", "Нейтрально", "neutral", "Рабочий диапазон")

    cci = _f(last, "CCI")
    if math.isfinite(cci):
        if cci < -100:
            add("CCI (20)", f"{cci:.1f}", "Покупать", "buy", "Ниже −100")
        elif cci > 100:
            add("CCI (20)", f"{cci:.1f}", "Продавать", "sell", "Выше +100")
        else:
            add("CCI (20)", f"{cci:.1f}", "Нейтрально", "neutral", "Диапазон −100…+100")

    sma20, sma50, sma200 = _f(last, "SMA_20"), _f(last, "SMA_50"), _f(last, "SMA_200")
    if math.isfinite(close) and math.isfinite(sma20) and math.isfinite(sma50):
        if close > sma50 and sma20 > sma50:
            add("Скользящие SMA", f"SMA20 {_fmt_price(sma20)}", "Бычий тренд", "buy", "Цена и SMA20 выше SMA50")
        elif close < sma50 and sma20 < sma50:
            add("Скользящие SMA", f"SMA20 {_fmt_price(sma20)}", "Медвежий тренд", "sell", "Цена и SMA20 ниже SMA50")
        else:
            add("Скользящие SMA", f"SMA20 {_fmt_price(sma20)}", "Нейтрально", "neutral", "Смешанная картина")
    if math.isfinite(close) and math.isfinite(sma200):
        if close > sma200:
            add("Цена vs SMA 200", f"{_fmt_price(sma200)}", "Выше SMA200", "buy", "Долгосрочный тренд восходящий")
        else:
            add("Цена vs SMA 200", f"{_fmt_price(sma200)}", "Ниже SMA200", "sell", "Долгосрочный тренд нисходящий")

    kc = _f(last, "KC_Position")
    if math.isfinite(kc):
        if kc < 0.2:
            add("Канал Keltner", f"позиция {kc:.2f}", "Покупать", "buy", "У нижней границы канала")
        elif kc > 0.8:
            add("Канал Keltner", f"позиция {kc:.2f}", "Продавать", "sell", "У верхней границы канала")
        else:
            add("Канал Keltner", f"позиция {kc:.2f}", "Нейтрально", "neutral", "Внутри канала")

    above = _f(last, "Above_Cloud")
    if math.isfinite(above):
        if above >= 0.5:
            add("Ichimoku", "выше облака", "Бычий", "buy", "Цена выше облака Ichimoku")
        else:
            add("Ichimoku", "ниже облака", "Медвежий", "sell", "Цена ниже облака Ichimoku")

    ao = _f(last, "AO")
    if math.isfinite(ao):
        if ao > 0:
            add("Awesome Oscillator", f"{ao:.4f}", "Бычий", "buy", "AO выше нуля")
        else:
            add("Awesome Oscillator", f"{ao:.4f}", "Медвежий", "sell", "AO ниже нуля")

    uo = _f(last, "UO")
    if math.isfinite(uo):
        if uo < 30:
            add("Ultimate Oscillator", f"{uo:.1f}", "Покупать", "buy", "Перепроданность (< 30)")
        elif uo > 70:
            add("Ultimate Oscillator", f"{uo:.1f}", "Продавать", "sell", "Перекупленность (> 70)")
        else:
            add("Ultimate Oscillator", f"{uo:.1f}", "Нейтрально", "neutral", "Рабочий диапазон")

    mfi = _f(last, "MFI")
    if math.isfinite(mfi):
        if mfi < 20:
            add("MFI (14)", f"{mfi:.1f}", "Покупать", "buy", "Отток средств, перепроданность")
        elif mfi > 80:
            add("MFI (14)", f"{mfi:.1f}", "Продавать", "sell", "Приток средств, перекупленность")
        else:
            add("MFI (14)", f"{mfi:.1f}", "Нейтрально", "neutral", "Сбалансированный поток")

    obv, obv_ema = _f(last, "OBV"), _f(last, "OBV_EMA")
    vol_ratio = _f(last, "Volume_Ratio", 1.0)
    has_volume = abs(obv) > 1e-9 or abs(_f(last, "Volume", 0.0)) > 1e-9
    if has_volume and math.isfinite(obv) and math.isfinite(obv_ema):
        if obv > obv_ema:
            add("OBV", "выше EMA", "Накопление", "buy", "Объёмный поток поддерживает рост")
        elif obv < obv_ema:
            add("OBV", "ниже EMA", "Распределение", "sell", "Объёмный поток давит на цену")
    if math.isfinite(vol_ratio):
        if vol_ratio > 1.5:
            add("Объём", f"×{vol_ratio:.2f}", "Повышенный", "neutral", "Объём выше среднего в 1,5+ раза")
        elif vol_ratio < 0.5:
            add("Объём", f"×{vol_ratio:.2f}", "Пониженный", "neutral", "Объём ниже среднего")

    buy = sum(1 for s in signals if s.stance == "buy")
    sell = sum(1 for s in signals if s.stance == "sell")
    neutral = len(signals) - buy - sell
    directional = buy + sell
    ratio = (buy - sell) / directional if directional else 0.0
    if ratio >= 0.5:
        verdict, key, color = "СИЛЬНАЯ ПОКУПКА", "strong_buy", "green"
    elif ratio >= 0.15:
        verdict, key, color = "ПОКУПКА", "buy", "green"
    elif ratio > -0.15:
        verdict, key, color = "НЕЙТРАЛЬНО", "neutral", "orange"
    elif ratio > -0.5:
        verdict, key, color = "ПРОДАЖА", "sell", "red"
    else:
        verdict, key, color = "СИЛЬНАЯ ПРОДАЖА", "strong_sell", "red"
    summary = {
        "verdict": verdict, "key": key, "color_key": color,
        "buy": buy, "sell": sell, "neutral": neutral,
        "score": float(ratio), "directional": directional,
    }
    return signals, summary


# --------------------------------------------------------------------------- #
# Multi-timeframe
# --------------------------------------------------------------------------- #
_TF_VERDICTS = [
    (0.45, "БЫЧИЙ", "bullish", "green"),
    (0.15, "Умеренно бычий", "moderately_bullish", "teal"),
    (-0.15, "НЕЙТРАЛЬНЫЙ", "neutral", "orange"),
    (-0.45, "Умеренно медвежий", "moderately_bearish", "orange"),
    (-2.0, "МЕДВЕЖИЙ", "bearish", "red"),
]


def _tf_verdict(score: float) -> tuple[str, str, str]:
    for threshold, label, key, color in _TF_VERDICTS:
        if score >= threshold:
            return label, key, color
    return "МЕДВЕЖИЙ", "bearish", "red"


def timeframe_score(df_ind: pd.DataFrame) -> dict[str, Any] | None:
    """Оценка таймфрейма от −1 (медвежий) до +1 (бычий) по взвешенным компонентам."""
    if df_ind is None or len(df_ind) < 20 or "Close" not in df_ind.columns:
        return None
    valid = df_ind.dropna(subset=["Close"])
    if len(valid) < 20:
        return None
    last = valid.iloc[-1]
    close = _f(last, "Close")
    comps: list[tuple[float, float]] = []  # (weight, sign)

    def push(weight: float, cond_up: bool, available: bool) -> None:
        if available:
            comps.append((weight, 1.0 if cond_up else -1.0))

    ema20, ema50 = _f(last, "EMA_20"), _f(last, "EMA_50")
    push(1.0, close > ema20, math.isfinite(close) and math.isfinite(ema20))
    push(1.25, ema20 > ema50, math.isfinite(ema20) and math.isfinite(ema50))
    macd, macd_sig = _f(last, "MACD"), _f(last, "MACD_Signal")
    push(1.0, macd > macd_sig, math.isfinite(macd) and math.isfinite(macd_sig))
    rsi = _f(last, "RSI_14")
    if math.isfinite(rsi):
        comps.append((0.75, 1.0 if rsi > 55 else (-1.0 if rsi < 45 else 0.0)))
    adx, pdi, mdi = _f(last, "ADX"), _f(last, "Plus_DI"), _f(last, "Minus_DI")
    if math.isfinite(adx) and math.isfinite(pdi) and math.isfinite(mdi):
        comps.append((1.0, (1.0 if pdi > mdi else -1.0) if adx > 20 else 0.0))
    sk = _f(last, "Stoch_K")
    if math.isfinite(sk):
        comps.append((0.5, 1.0 if sk < 20 else (-1.0 if sk > 80 else 0.0)))
    above = _f(last, "Above_Cloud")
    if math.isfinite(above):
        comps.append((0.75, 1.0 if above >= 0.5 else -1.0))
    if not comps:
        return None
    total_w = sum(w for w, _ in comps)
    score = sum(w * s for w, s in comps) / total_w if total_w else 0.0
    score = float(max(-1.0, min(1.0, score)))
    label, key, color = _tf_verdict(score)
    return {
        "score": round(score, 3),
        "verdict": label,
        "key": key,
        "color_key": color,
        "ema20": ema20, "ema50": ema50, "rsi": rsi, "adx": adx,
        "components": int(len(comps)),
    }


def _resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    out = df.resample(rule).agg(agg).dropna(subset=["Close"])
    return out[out["Close"] > 0]


def multi_timeframe_analysis(df_raw: pd.DataFrame, df_ind_daily: pd.DataFrame | None = None) -> dict[str, Any]:
    """Анализ на дневном, недельном и месячном таймфреймах + итоговый вердикт."""
    result: dict[str, Any] = {"timeframes": {}, "overall_score": 0.0, "verdict": "НЕДОСТАТОЧНО ДАННЫХ",
                              "verdict_key": "neutral", "color_key": "orange", "alignment_weights": {}}
    if df_raw is None or len(df_raw) < 20:
        return result
    daily_ind = df_ind_daily if df_ind_daily is not None and len(df_ind_daily) else compute_indicators(df_raw)
    daily = timeframe_score(daily_ind)
    if daily:
        result["timeframes"]["daily"] = {"label": "Дневной", **daily}
    try:
        weekly_raw = _resample_ohlcv(df_raw, "W-FRI")
        if len(weekly_raw) >= 25:
            weekly = timeframe_score(compute_indicators(weekly_raw))
            if weekly:
                result["timeframes"]["weekly"] = {"label": "Недельный", **weekly}
    except Exception:
        pass
    try:
        monthly_raw = _resample_ohlcv(df_raw, "ME")
        if len(monthly_raw) >= 12:
            monthly = timeframe_score(compute_indicators(monthly_raw))
            if monthly:
                result["timeframes"]["monthly"] = {"label": "Месячный", **monthly}
    except Exception:
        pass
    base_weights = {"daily": 0.45, "weekly": 0.35, "monthly": 0.20}
    present = {k: base_weights[k] for k in base_weights if k in result["timeframes"]}
    if not present:
        return result
    wsum = sum(present.values())
    weights = {k: v / wsum for k, v in present.items()}
    overall = sum(result["timeframes"][k]["score"] * w for k, w in weights.items())
    overall = float(max(-1.0, min(1.0, overall)))
    label, key, color = _tf_verdict(overall)
    result["overall_score"] = round(overall, 3)
    result["verdict"] = label
    result["verdict_key"] = key
    result["color_key"] = color
    result["alignment_weights"] = weights
    return result


def mtf_alignment(mtf: dict[str, Any], forecast_sign: int) -> float:
    """0..1 — насколько таймфреймы согласуются с направлением прогноза (0.5 = нейтрально)."""
    if not mtf or not mtf.get("alignment_weights"):
        return 0.5
    s = 1.0 if forecast_sign >= 0 else -1.0
    total = 0.0
    wsum = 0.0
    for key, w in mtf["alignment_weights"].items():
        tf = mtf["timeframes"].get(key)
        if not tf:
            continue
        total += w * (0.5 + 0.5 * float(np.clip(s * tf["score"], -1.0, 1.0)))
        wsum += w
    return float(total / wsum) if wsum else 0.5
