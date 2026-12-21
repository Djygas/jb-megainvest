# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd

from mega_invest.indicators import (
    FEATURE_COLUMNS,
    INDICATOR_GROUPS,
    build_feature_dataset,
    compute_indicators,
    count_display_indicators,
    select_feature_columns,
)
from tests.conftest import make_ohlcv, make_bars


def test_indicator_count_and_groups():
    assert count_display_indicators() >= 45
    cols = [c for _, items in INDICATOR_GROUPS for _, c, _ in items]
    assert len(cols) == len(set(cols))


def test_compute_indicators_columns_and_ranges(ohlcv):
    ind = compute_indicators(ohlcv)
    assert len(ind) == len(ohlcv)
    for col in ("SMA_200", "EMA_50", "MACD", "RSI_14", "ATR", "ADX", "BB_Position", "Stoch_K",
                "Ichimoku_Cloud", "VWAP", "Chandelier_Long", "Donchian_Upper", "MFI", "CMF",
                "StochRSI", "AO", "UO", "AD_Line"):
        assert col in ind.columns, col
    last = ind.iloc[-1]
    assert 0 <= last["RSI_14"] <= 100
    assert -100 <= last["Williams_R"] <= 0
    assert 0 <= last["Stoch_K"] <= 100
    assert last["ATR"] > 0
    assert last["ADX"] >= 0
    assert 0 <= last["MFI"] <= 100
    assert 0 <= last["StochRSI"] <= 1
    # не должно быть бесконечностей
    num = ind.select_dtypes(include=[np.number])
    assert not np.isinf(num.to_numpy(dtype=float)).any()


def test_rsi_extremes_and_flat_series():
    up = make_bars([(100 + i, 101 + i, 99 + i, 100 + i) for i in range(60)])
    down = make_bars([(200 - i, 201 - i, 199 - i, 200 - i) for i in range(60)])
    flat = make_bars([(100, 100, 100, 100) for _ in range(60)])
    rsi_up = compute_indicators(up)["RSI_14"].iloc[-1]
    rsi_down = compute_indicators(down)["RSI_14"].iloc[-1]
    rsi_flat = compute_indicators(flat)["RSI_14"].iloc[-1]
    assert rsi_up > 99
    assert rsi_down < 1
    assert rsi_flat == 50


def test_zero_volume_assets_are_safe():
    df = make_ohlcv(600, seed=3)
    df["Volume"] = 0.0
    ind = compute_indicators(df)
    last = ind.iloc[-1]
    assert last["Volume_Ratio"] == 1.0
    assert last["MFI"] == 50
    assert last["CMF"] == 0
    assert np.isfinite(last["Price_VWAP"])
    assert np.isfinite(last["OBV_Ratio"])


def test_feature_dataset_alignment_and_no_nan(ohlcv):
    ind = compute_indicators(ohlcv)
    X, y, cols = build_feature_dataset(ind, horizon=1)
    assert len(X) == len(y) > 500
    assert not X.isna().any().any()
    assert np.isfinite(y.to_numpy()).all()
    assert set(cols) <= set(FEATURE_COLUMNS)
    # последняя строка X — предпоследний бар (для него уже известна следующая доходность)
    assert X.index[-1] == ind.index[-2]
    assert X.index[0] >= ind.index[0]


def test_direct_horizon_dataset(ohlcv):
    ind = compute_indicators(ohlcv)
    X1, y1, _ = build_feature_dataset(ind, horizon=1)
    X30, y30, _ = build_feature_dataset(ind, horizon=30)
    assert len(X30) == len(X1) - 29
    expected = np.log(ind["Close"].iloc[-1] / ind["Close"].iloc[-31])
    assert abs(float(y30.iloc[-1]) - expected) < 1e-12


def test_short_history_drops_columns_without_nan_rows():
    df = make_ohlcv(70, seed=5)
    ind = compute_indicators(df)
    cols = select_feature_columns(ind)
    assert 10 <= len(cols) < len(FEATURE_COLUMNS)
    assert "Above_Cloud" not in cols  # для облака Ichimoku нужно ≥ 78 баров
    X, y, _ = build_feature_dataset(ind, horizon=1)
    assert len(X) == len(y) >= 5 and not X.isna().any().any()


def test_empty_and_small_inputs_do_not_crash():
    assert compute_indicators(pd.DataFrame()).empty
    small = make_ohlcv(5, seed=1)
    ind = compute_indicators(small)
    assert len(ind) == 5
