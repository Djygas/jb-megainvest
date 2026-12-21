# -*- coding: utf-8 -*-
"""Технические индикаторы (50+ показателей) для JB MegaInvest.

Все расчёты векторизованы (pandas/numpy). Для RSI, ATR, ADX используется
сглаживание Уайлдера (Wilder). Функция :func:`compute_indicators` не выбрасывает
строки — прогревные NaN остаются, а отбор признаков делает :func:`feature_frame`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-12


def _wilder(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def _rsi(close: pd.Series, period: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = _wilder(gain, period)
    avg_loss = _wilder(loss, period)
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    both_zero = (avg_gain == 0) & (avg_loss == 0)
    rsi = rsi.where(avg_loss != 0, 100.0)
    rsi = rsi.where(~both_zero, 50.0)
    rsi = rsi.where(avg_gain.notna() & avg_loss.notna())
    return rsi.clip(0.0, 100.0)


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Рассчитывает 50+ технических индикаторов и возвращает расширенный DataFrame."""
    if df is None or len(df) == 0:
        return pd.DataFrame()
    r = df.copy()
    for col in ("Open", "High", "Low", "Close", "Volume"):
        if col not in r.columns:
            r[col] = 0.0 if col == "Volume" else np.nan
        r[col] = pd.to_numeric(r[col], errors="coerce")
    close = r["Close"].astype(float)
    high = r["High"].astype(float)
    low = r["Low"].astype(float)
    volume = r["Volume"].fillna(0.0).clip(lower=0.0).astype(float)
    r["Volume"] = volume
    prev_close = close.shift(1)

    # --- 1. Скользящие средние -------------------------------------------------
    for p in (5, 10, 20, 50, 100, 200):
        r[f"SMA_{p}"] = close.rolling(p, min_periods=p).mean()
        r[f"EMA_{p}"] = close.ewm(span=p, adjust=False, min_periods=p).mean()
    for p in (5, 10, 20, 50):
        r[f"Price_SMA_{p}"] = close / r[f"SMA_{p}"].replace(0.0, np.nan)
        r[f"Price_EMA_{p}"] = close / r[f"EMA_{p}"].replace(0.0, np.nan)

    # --- 2. MACD ---------------------------------------------------------------
    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    r["MACD"] = ema12 - ema26
    r["MACD_Signal"] = r["MACD"].ewm(span=9, adjust=False, min_periods=9).mean()
    r["MACD_Hist"] = r["MACD"] - r["MACD_Signal"]
    denom = close.replace(0.0, np.nan)
    r["MACD_Pct"] = r["MACD"] / denom * 100.0
    r["MACD_Signal_Pct"] = r["MACD_Signal"] / denom * 100.0
    r["MACD_Hist_Pct"] = r["MACD_Hist"] / denom * 100.0

    # --- 3. RSI (7/14/21) ------------------------------------------------------
    for p in (7, 14, 21):
        r[f"RSI_{p}"] = _rsi(close, p)

    # --- 4. Полосы Боллинджера -------------------------------------------------
    sma20 = close.rolling(20, min_periods=20).mean()
    std20 = close.rolling(20, min_periods=20).std(ddof=0)
    r["BB_Upper"] = sma20 + 2.0 * std20
    r["BB_Lower"] = sma20 - 2.0 * std20
    bb_range = (r["BB_Upper"] - r["BB_Lower"]).replace(0.0, np.nan)
    r["BB_Width"] = (r["BB_Upper"] - r["BB_Lower"]) / sma20.replace(0.0, np.nan)
    r["BB_Position"] = ((close - r["BB_Lower"]) / bb_range).clip(-0.5, 1.5)

    # --- 5. Стохастик ----------------------------------------------------------
    low14 = low.rolling(14, min_periods=14).min()
    high14 = high.rolling(14, min_periods=14).max()
    stoch_range = (high14 - low14).replace(0.0, np.nan)
    r["Stoch_K"] = (100.0 * (close - low14) / stoch_range).clip(0.0, 100.0)
    r["Stoch_D"] = r["Stoch_K"].rolling(3, min_periods=3).mean()

    # --- 6. ATR ----------------------------------------------------------------
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    # Первая свеча: previous close отсутствует — используем high-low
    first_valid = tr.notna() & (tr > 0)
    r["TR"] = tr.where(first_valid)
    r["ATR"] = _wilder(r["TR"], 14)
    r["ATR_20"] = r["TR"].rolling(20, min_periods=20).mean()
    r["ATR_Pct"] = r["ATR"] / denom * 100.0

    # --- 7. ADX / DI -----------------------------------------------------------
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=r.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=r.index)
    plus_dm = plus_dm.where(up_move.notna())
    minus_dm = minus_dm.where(up_move.notna())
    atr_safe = r["ATR"].replace(0.0, np.nan)
    r["Plus_DI"] = 100.0 * _wilder(plus_dm, 14) / atr_safe
    r["Minus_DI"] = 100.0 * _wilder(minus_dm, 14) / atr_safe
    di_sum = (r["Plus_DI"] + r["Minus_DI"]).replace(0.0, np.nan)
    dx = 100.0 * (r["Plus_DI"] - r["Minus_DI"]).abs() / di_sum
    r["ADX"] = _wilder(dx, 14)

    # --- 8. Williams %R, CCI ---------------------------------------------------
    r["Williams_R"] = (-100.0 * (high14 - close) / stoch_range).clip(-100.0, 0.0)
    tp = (high + low + close) / 3.0
    tp_sma = tp.rolling(20, min_periods=20).mean()
    tp_mad = (tp - tp_sma).abs().rolling(20, min_periods=20).mean()
    r["CCI"] = (tp - tp_sma) / (0.015 * tp_mad.replace(0.0, np.nan))

    # --- 9. ROC, волатильность ------------------------------------------------
    log_ret = np.log(close.where(close > 0)).diff()
    r["ROC_10"] = close.pct_change(10, fill_method=None) * 100.0
    r["ROC_20"] = close.pct_change(20, fill_method=None) * 100.0
    r["Volatility_10"] = log_ret.rolling(10, min_periods=10).std(ddof=0)
    r["Volatility_20"] = log_ret.rolling(20, min_periods=20).std(ddof=0)
    r["Volatility_60"] = log_ret.rolling(60, min_periods=60).std(ddof=0)

    # --- 10. Объём: отношение, OBV, MFI, CMF -----------------------------------
    vol_sma20 = volume.rolling(20, min_periods=20).mean()
    r["Volume_SMA_20"] = vol_sma20
    r["Volume_Ratio"] = (volume / vol_sma20.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    direction = np.sign(close.diff()).fillna(0.0)
    r["OBV"] = (direction * volume).cumsum()
    r["OBV_EMA"] = r["OBV"].ewm(span=20, adjust=False, min_periods=20).mean()
    obv_std = r["OBV"].rolling(20, min_periods=20).std(ddof=0).replace(0.0, np.nan)
    r["OBV_Ratio"] = ((r["OBV"] - r["OBV_EMA"]) / obv_std).replace([np.inf, -np.inf], np.nan)
    r["OBV_Ratio"] = r["OBV_Ratio"].fillna(0.0).clip(-10.0, 10.0)

    # --- 11. Keltner, VWAP -----------------------------------------------------
    ema20 = close.ewm(span=20, adjust=False, min_periods=20).mean()
    atr20 = r["ATR_20"]
    r["KC_Upper"] = ema20 + 2.0 * atr20
    r["KC_Lower"] = ema20 - 2.0 * atr20
    kc_range = (r["KC_Upper"] - r["KC_Lower"]).replace(0.0, np.nan)
    r["KC_Position"] = ((close - r["KC_Lower"]) / kc_range).clip(-0.5, 1.5)
    r["VWAP"] = (tp * volume).rolling(20, min_periods=20).sum() / volume.rolling(20, min_periods=20).sum().replace(0.0, np.nan)
    r["VWAP"] = r["VWAP"].fillna(tp.rolling(20, min_periods=20).mean())
    r["Price_VWAP"] = close / r["VWAP"].replace(0.0, np.nan)

    # --- 12. Ichimoku ----------------------------------------------------------
    high9 = high.rolling(9, min_periods=9).max()
    low9 = low.rolling(9, min_periods=9).min()
    high26 = high.rolling(26, min_periods=26).max()
    low26 = low.rolling(26, min_periods=26).min()
    tenkan = (high9 + low9) / 2.0
    kijun = (high26 + low26) / 2.0
    senkou_a = ((tenkan + kijun) / 2.0).shift(26)
    high52 = high.rolling(52, min_periods=52).max()
    low52 = low.rolling(52, min_periods=52).min()
    senkou_b = ((high52 + low52) / 2.0).shift(26)
    r["Ichimoku_Tenkan"] = tenkan
    r["Ichimoku_Kijun"] = kijun
    r["Ichimoku_Senkou_A"] = senkou_a
    r["Ichimoku_Senkou_B"] = senkou_b
    r["Ichimoku_Cloud"] = (senkou_a + senkou_b) / 2.0
    cloud = r["Ichimoku_Cloud"]
    r["Above_Cloud"] = np.where(cloud.notna(), (close > cloud).astype(float), np.nan)
    r["Ichimoku_Dist"] = (close - cloud) / r["ATR"].replace(0.0, np.nan)
    r["Tenkan_Kijun_Ratio"] = tenkan / kijun.replace(0.0, np.nan)

    # --- 13. Chandelier Exit ---------------------------------------------------
    r["Chandelier_Long"] = high.rolling(22, min_periods=22).max() - 3.0 * atr20
    r["Chandelier_Short"] = low.rolling(22, min_periods=22).min() + 3.0 * atr20
    atr_safe2 = r["ATR"].replace(0.0, np.nan)
    r["Chandelier_Long_Dist"] = (close - r["Chandelier_Long"]) / atr_safe2
    r["Chandelier_Short_Dist"] = (r["Chandelier_Short"] - close) / atr_safe2

    # --- 14. Awesome Oscillator, Ultimate Oscillator ---------------------------
    midpoint = (high + low) / 2.0
    r["AO"] = midpoint.rolling(5, min_periods=5).mean() - midpoint.rolling(34, min_periods=34).mean()
    r["AO_Pct"] = r["AO"] / denom * 100.0
    bp = close - pd.concat([low, prev_close], axis=1).min(axis=1)
    tr_uo = pd.concat([high, prev_close], axis=1).max(axis=1) - pd.concat([low, prev_close], axis=1).min(axis=1)
    avg7 = bp.rolling(7, min_periods=7).sum() / tr_uo.rolling(7, min_periods=7).sum().replace(0.0, np.nan)
    avg14 = bp.rolling(14, min_periods=14).sum() / tr_uo.rolling(14, min_periods=14).sum().replace(0.0, np.nan)
    avg28 = bp.rolling(28, min_periods=28).sum() / tr_uo.rolling(28, min_periods=28).sum().replace(0.0, np.nan)
    r["UO"] = 100.0 * (4.0 * avg7 + 2.0 * avg14 + avg28) / 7.0

    # --- 15. Donchian, моментум ------------------------------------------------
    r["Donchian_Upper"] = high.rolling(20, min_periods=20).max()
    r["Donchian_Lower"] = low.rolling(20, min_periods=20).min()
    dc_range = (r["Donchian_Upper"] - r["Donchian_Lower"]).replace(0.0, np.nan)
    r["Donchian_Position"] = ((close - r["Donchian_Lower"]) / dc_range).clip(-0.5, 1.5)
    r["Momentum_10"] = close / close.shift(10).replace(0.0, np.nan) - 1.0
    r["Momentum_20"] = close / close.shift(20).replace(0.0, np.nan) - 1.0

    # --- 16. A/D, MFI, StochRSI, CMF -------------------------------------------
    clv = ((close - low) - (high - close)) / (high - low).replace(0.0, np.nan)
    clv = clv.fillna(0.0)
    r["AD_Line"] = (clv * volume).cumsum()
    r["AD_EMA"] = r["AD_Line"].ewm(span=20, adjust=False, min_periods=20).mean()
    ad_std = r["AD_Line"].rolling(20, min_periods=20).std(ddof=0).replace(0.0, np.nan)
    r["AD_Ratio"] = ((r["AD_Line"] - r["AD_EMA"]) / ad_std).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-10.0, 10.0)

    tp_diff = tp.diff()
    raw_mf = tp * volume
    pos_mf = raw_mf.where(tp_diff > 0, 0.0).rolling(14, min_periods=14).sum()
    neg_mf = raw_mf.where(tp_diff < 0, 0.0).rolling(14, min_periods=14).sum()
    mfi_ratio = pos_mf / neg_mf.replace(0.0, np.nan)
    mfi = 100.0 - 100.0 / (1.0 + mfi_ratio)
    mfi = mfi.where(neg_mf != 0, 100.0)
    both_zero_mf = (pos_mf == 0) & (neg_mf == 0)
    r["MFI"] = mfi.where(~both_zero_mf, 50.0).where(pos_mf.notna() & neg_mf.notna())
    r["MFI"] = r["MFI"].clip(0.0, 100.0)

    rsi14 = r["RSI_14"]
    rsi_min = rsi14.rolling(14, min_periods=14).min()
    rsi_max = rsi14.rolling(14, min_periods=14).max()
    r["StochRSI"] = ((rsi14 - rsi_min) / (rsi_max - rsi_min).replace(0.0, np.nan)).fillna(0.5).clip(0.0, 1.0)

    vol_sum20 = volume.rolling(20, min_periods=20).sum()
    r["CMF"] = (clv * volume).rolling(20, min_periods=20).sum() / vol_sum20.replace(0.0, np.nan)
    r["CMF"] = r["CMF"].fillna(0.0)

    # --- 17. Свечные признаки, лаги, календарь ---------------------------------
    r["HL_Range"] = (high - low) / denom
    r["OC_Range"] = (close - r["Open"]) / r["Open"].replace(0.0, np.nan)
    r["Close_Position"] = ((close - low) / (high - low).replace(0.0, np.nan)).fillna(0.5).clip(0.0, 1.0)
    for lag in (1, 2, 3, 5, 10):
        r[f"Return_Lag_{lag}"] = close.pct_change(lag, fill_method=None)
    idx = pd.DatetimeIndex(r.index)
    r["DayOfWeek"] = idx.day_of_week.astype(float)
    r["Month"] = idx.month.astype(float)

    r.replace([np.inf, -np.inf], np.nan, inplace=True)
    return r


# Признаки для ML: только стационарные/относительные величины, без абсолютных уровней цены.
FEATURE_COLUMNS: list[str] = [
    # тренд и средние
    "Price_SMA_5", "Price_SMA_10", "Price_SMA_20", "Price_SMA_50",
    "Price_EMA_5", "Price_EMA_10", "Price_EMA_20", "Price_EMA_50",
    "MACD_Pct", "MACD_Signal_Pct", "MACD_Hist_Pct",
    # осцилляторы
    "RSI_7", "RSI_14", "RSI_21",
    "Stoch_K", "Stoch_D", "StochRSI", "Williams_R", "CCI",
    # тренд/волатильность
    "ADX", "Plus_DI", "Minus_DI", "ATR_Pct",
    "BB_Width", "BB_Position", "KC_Position",
    # доходность/риск
    "ROC_10", "ROC_20",
    "Volatility_10", "Volatility_20", "Volatility_60",
    "Momentum_10", "Momentum_20",
    # объём
    "Volume_Ratio", "OBV_Ratio", "AD_Ratio", "MFI", "CMF",
    # каналы/облако
    "Price_VWAP", "Above_Cloud", "Ichimoku_Dist", "Tenkan_Kijun_Ratio",
    "Chandelier_Long_Dist", "Chandelier_Short_Dist",
    "Donchian_Position", "AO_Pct", "UO",
    # лаги и сезонность
    "HL_Range", "OC_Range", "Close_Position",
    "Return_Lag_1", "Return_Lag_2", "Return_Lag_3", "Return_Lag_5", "Return_Lag_10",
    "DayOfWeek", "Month",
]


def select_feature_columns(df: pd.DataFrame) -> list[str]:
    """Отбирает признаки, пригодные для обучения на данном наборе данных.

    Колонки, у которых в последних строках есть NaN (недостаточно истории для
    SMA200/Ichimoku и т.п.) или нулевая дисперсия, исключаются.
    """
    cols: list[str] = []
    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if s.notna().sum() < 30:
            continue
        if not s.tail(5).notna().all():
            continue
        if float(s.std(skipna=True) or 0.0) < 1e-12:
            continue
        cols.append(col)
    return cols


def build_feature_dataset(df_ind: pd.DataFrame, horizon: int = 1) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Формирует X (признаки), y (лог-доходность через ``horizon`` баров) и список колонок.

    Строки с NaN отбрасываются; последняя строка X соответствует последнему бару,
    для которого уже известна будущая доходность y.
    """
    if df_ind is None or len(df_ind) == 0:
        raise ValueError("Пустой DataFrame")
    cols = select_feature_columns(df_ind)
    if not cols:
        raise ValueError("Не удалось построить признаки: недостаточно истории")
    close = df_ind["Close"].astype(float)
    fwd_log = (np.log(close.shift(-horizon)) - np.log(close)).replace([np.inf, -np.inf], np.nan)
    data = df_ind[cols].replace([np.inf, -np.inf], np.nan).copy()
    data["__y__"] = fwd_log
    data = data.dropna(subset=cols + ["__y__"]).copy()
    y = data.pop("__y__").astype(float)
    X = data.astype(float)
    return X, y, cols


# Группы индикаторов для вкладки «Теханализ»: (заголовок, [(подпись, колонка, формат)])
INDICATOR_GROUPS: list[tuple[str, list[tuple[str, str, str]]]] = [
    ("Скользящие средние", [
        ("SMA 5", "SMA_5", "price"), ("SMA 20", "SMA_20", "price"), ("SMA 50", "SMA_50", "price"),
        ("SMA 200", "SMA_200", "price"), ("EMA 20", "EMA_20", "price"), ("EMA 50", "EMA_50", "price"),
        ("Цена / SMA 20", "Price_SMA_20", "ratio"), ("Цена / EMA 50", "Price_EMA_50", "ratio"),
    ]),
    ("MACD и осцилляторы", [
        ("MACD", "MACD", "num4"), ("Сигнальная линия", "MACD_Signal", "num4"), ("Гистограмма", "MACD_Hist", "num4"),
        ("RSI (7)", "RSI_7", "num1"), ("RSI (14)", "RSI_14", "num1"), ("RSI (21)", "RSI_21", "num1"),
        ("Stochastic %K", "Stoch_K", "num1"), ("Stochastic %D", "Stoch_D", "num1"),
        ("Stochastic RSI", "StochRSI", "num3"), ("Williams %R", "Williams_R", "num1"), ("CCI (20)", "CCI", "num1"),
        ("Awesome Oscillator", "AO", "num3"), ("Ultimate Oscillator", "UO", "num1"),
    ]),
    ("Тренд и волатильность", [
        ("ADX (14)", "ADX", "num1"), ("+DI", "Plus_DI", "num1"), ("−DI", "Minus_DI", "num1"),
        ("ATR (14)", "ATR", "num3"), ("ATR, % от цены", "ATR_Pct", "pct"), ("ATR (20) для каналов", "ATR_20", "num3"),
        ("Ширина полос Боллинджера", "BB_Width", "num4"), ("Позиция в Bollinger", "BB_Position", "num2"),
        ("Позиция в Keltner", "KC_Position", "num2"), ("ROC 10", "ROC_10", "pct"), ("ROC 20", "ROC_20", "pct"),
        ("Волатильность 10 (дн.)", "Volatility_10", "pct2"), ("Волатильность 20 (дн.)", "Volatility_20", "pct2"),
        ("Волатильность 60 (дн.)", "Volatility_60", "pct2"), ("Momentum 10", "Momentum_10", "pct"),
        ("Momentum 20", "Momentum_20", "pct"),
    ]),
    ("Объём и потоки", [
        ("Объём / средний (20)", "Volume_Ratio", "ratio2"), ("OBV", "OBV", "big"),
        ("OBV / EMA (z-score)", "OBV_Ratio", "num2"), ("A/D линия", "AD_Line", "big"),
        ("A/D z-score", "AD_Ratio", "num2"), ("CMF (20)", "CMF", "num3"), ("MFI (14)", "MFI", "num1"),
        ("VWAP (20)", "VWAP", "price"), ("Цена / VWAP", "Price_VWAP", "ratio"),
    ]),
    ("Каналы и Ichimoku", [
        ("Ichimoku Tenkan (9)", "Ichimoku_Tenkan", "price"), ("Ichimoku Kijun (26)", "Ichimoku_Kijun", "price"),
        ("Senkou A", "Ichimoku_Senkou_A", "price"), ("Senkou B", "Ichimoku_Senkou_B", "price"),
        ("Облако Ichimoku", "Ichimoku_Cloud", "price"), ("Выше облака (1=да)", "Above_Cloud", "num0"),
        ("Chandelier Long", "Chandelier_Long", "price"), ("Chandelier Short", "Chandelier_Short", "price"),
        ("Donchian верх (20)", "Donchian_Upper", "price"), ("Donchian низ (20)", "Donchian_Lower", "price"),
        ("Позиция в Donchian", "Donchian_Position", "num2"),
        ("Bollinger верх", "BB_Upper", "price"), ("Bollinger низ", "BB_Lower", "price"),
    ]),
]


def count_display_indicators() -> int:
    return sum(len(items) for _, items in INDICATOR_GROUPS)
