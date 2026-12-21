# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import pytest

from mega_invest.risk import compute_risk
from tests.conftest import make_ohlcv


def test_risk_metrics_keys_and_bounds(ohlcv):
    r = compute_risk(ohlcv, forecast_return_pct=3.0)
    for key in ("var_95", "var_99", "cvar_95", "annual_volatility", "sharpe", "sortino",
                "max_drawdown", "annual_return", "calmar", "risk_score", "risk_level",
                "risk_factors", "recommendations"):
        assert key in r
    assert -100 < r["var_95"] < 0
    assert r["var_99"] <= r["var_95"]
    assert r["cvar_95"] <= r["var_95"] + 1e-9
    assert r["max_drawdown"] <= 0
    assert 0 <= r["risk_score"] <= 10
    assert r["risk_level"] in ("ВЫСОКИЙ РИСК", "УМЕРЕННЫЙ РИСК", "НИЗКИЙ РИСК", "МИНИМАЛЬНЫЙ РИСК")
    assert r["recommendations"]


def test_calm_asset_has_lower_risk_than_volatile():
    n = 520
    dates = pd.bdate_range("2024-01-01", periods=n)
    rng = np.random.default_rng(1)
    calm = pd.DataFrame({"Close": 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.003, n)))}, index=dates)
    wild = pd.DataFrame({"Close": 100 * np.exp(np.cumsum(rng.normal(-0.002, 0.045, n)))}, index=dates)
    rc = compute_risk(calm)
    rw = compute_risk(wild)
    assert rc["annual_volatility"] < rw["annual_volatility"]
    assert rc["risk_score"] < rw["risk_score"]
    assert rw["risk_level"] == "ВЫСОКИЙ РИСК"


def test_insufficient_data_raises():
    with pytest.raises(ValueError):
        compute_risk(pd.DataFrame({"Close": [1.0, 2.0]}))
