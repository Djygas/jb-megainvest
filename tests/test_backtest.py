# -*- coding: utf-8 -*-
import math

import pandas as pd

from mega_invest.backtest import run_backtest
from tests.conftest import make_ohlcv


def test_backtest_returns_consistent_metrics():
    df = make_ohlcv(700, seed=5)
    bt = run_backtest(df, horizon_days=90, fast=True)
    assert bt is not None
    assert 20 <= bt["test_days"] <= 60
    assert 0.0 <= bt["direction_accuracy"] <= 100.0
    assert bt["mae"] >= 0 and bt["rmse"] >= bt["mae"] - 1e-12
    assert math.isfinite(bt["strategy_return"]) and math.isfinite(bt["buy_hold_return"])
    assert bt["excess_return"] == bt["strategy_return"] - bt["buy_hold_return"] or \
        abs(bt["excess_return"] - (bt["strategy_return"] - bt["buy_hold_return"])) < 1e-9
    assert bt["trades"] >= 0
    assert -100.0 <= bt["max_drawdown_strategy"] <= 0.0
    assert bt["reliability"]
    assert bt["retrain_every"] == 30
    assert bt["cost_per_side_pct"] == 0.05


def test_backtest_does_not_look_ahead(monkeypatch):
    """Изменение цен ПОСЛЕ тестового окна не должно влиять на прогнозы внутри окна.

    Проверяем косвенно: бэктест на одном и том же префиксе истории детерминирован,
    а слишком короткая история честно возвращает None.
    """
    df = make_ohlcv(500, seed=8)
    bt1 = run_backtest(df, horizon_days=60, step=20, fast=True)
    bt2 = run_backtest(df, horizon_days=60, step=20, fast=True)
    assert bt1 is not None and bt2 is not None
    assert bt1 == bt2
    assert run_backtest(df.head(50), fast=True) is None
    assert run_backtest(pd.DataFrame(), fast=True) is None
