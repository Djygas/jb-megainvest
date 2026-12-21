# -*- coding: utf-8 -*-
import pandas as pd

from mega_invest.analysis import mtf_alignment, multi_timeframe_analysis, technical_summary, timeframe_score
from mega_invest.indicators import compute_indicators


def _ind_row(**overrides):
    base = {
        "Close": 100.0, "RSI_14": 50.0, "MACD": 0.2, "MACD_Signal": 0.1, "Stoch_K": 50.0,
        "ADX": 15.0, "Plus_DI": 20.0, "Minus_DI": 20.0, "BB_Position": 0.5, "Williams_R": -50.0,
        "CCI": 0.0, "SMA_20": 99.0, "SMA_50": 98.0, "SMA_200": 95.0, "KC_Position": 0.5,
        "Above_Cloud": 1.0, "AO": 0.5, "UO": 50.0, "MFI": 50.0, "OBV": 1000.0, "OBV_EMA": 900.0,
        "Volume_Ratio": 1.0, "Volume": 1000.0,
    }
    base.update(overrides)
    return pd.DataFrame([base], index=pd.to_datetime(["2025-01-02"]))


def test_williams_r_stance_is_not_inverted():
    oversold = technical_summary(_ind_row(Williams_R=-90.0))[0]
    overbought = technical_summary(_ind_row(Williams_R=-10.0))[0]
    wr_over = next(s for s in oversold if s.name == "Williams %R")
    wr_overb = next(s for s in overbought if s.name == "Williams %R")
    assert wr_over.stance == "buy"
    assert wr_overb.stance == "sell"


def test_technical_summary_overall_verdict():
    signals, summary = technical_summary(_ind_row(
        RSI_14=20, MACD=1.0, MACD_Signal=0.5, Stoch_K=10, ADX=35, Plus_DI=35, Minus_DI=10,
        BB_Position=0.1, Williams_R=-90, CCI=-150, KC_Position=0.1, Above_Cloud=1.0, AO=1.0,
        UO=20, MFI=15,
    ))
    assert len(signals) >= 12
    assert summary["buy"] > summary["sell"]
    assert summary["verdict"] in ("ПОКУПКА", "СИЛЬНАЯ ПОКУПКА")
    _, summary_sell = technical_summary(_ind_row(
        RSI_14=85, MACD=-1.0, MACD_Signal=-0.5, Stoch_K=95, ADX=35, Plus_DI=10, Minus_DI=35,
        BB_Position=0.95, Williams_R=-5, CCI=180, KC_Position=0.95, Above_Cloud=0.0, AO=-1.0,
        UO=85, MFI=90, Close=80.0,
    ))
    assert summary_sell["sell"] > summary_sell["buy"]
    assert summary_sell["verdict"] in ("ПРОДАЖА", "СИЛЬНАЯ ПРОДАЖА")


def test_technical_summary_empty_and_no_volume():
    assert technical_summary(pd.DataFrame())[1]["verdict"] == "НЕТ ДАННЫХ"
    # без объёма OBV не должен давать сигнал накопления/распределения
    signals, _ = technical_summary(_ind_row(Volume=0.0, OBV=0.0, OBV_EMA=0.0, Volume_Ratio=1.0,
                                           RSI_14=50, Stoch_K=50, BB_Position=0.5, Williams_R=-50,
                                           CCI=0, ADX=15, MACD=0.2, MACD_Signal=0.1, UO=50, MFI=50,
                                           Above_Cloud=float("nan"), AO=0.0, KC_Position=0.5))
    names = {s.name for s in signals}
    assert "OBV" not in names


def test_multi_timeframe_on_history(ohlcv):
    ind = compute_indicators(ohlcv)
    mtf = multi_timeframe_analysis(ohlcv, ind)
    assert mtf["verdict_key"] in ("bullish", "moderately_bullish", "neutral", "moderately_bearish", "bearish")
    assert -1.0 <= mtf["overall_score"] <= 1.0
    assert "daily" in mtf["timeframes"]
    for tf in mtf["timeframes"].values():
        assert -1.0 <= tf["score"] <= 1.0
        assert tf["verdict"]
    assert abs(sum(mtf["alignment_weights"].values()) - 1.0) < 1e-9
    pos = mtf_alignment(mtf, 1)
    neg = mtf_alignment(mtf, -1)
    assert 0.0 <= pos <= 1.0 and 0.0 <= neg <= 1.0
    assert abs(pos + neg - 1.0) < 1e-9


def test_timeframe_score_short_input():
    assert timeframe_score(pd.DataFrame()) is None
    assert timeframe_score(pd.DataFrame({"Close": [1.0, 2.0]})) is None
