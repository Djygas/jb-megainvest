# -*- coding: utf-8 -*-
"""Общие фикстуры тестов JB MegaInvest."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def make_ohlcv(n: int = 700, seed: int = 7, drift: float = 0.0004, vol: float = 0.012,
               start: str = "2023-01-02") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n)
    rets = drift + 0.006 * np.sin(np.arange(n) / 35.0) + rng.normal(0.0, vol, n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.r_[close[0], close[:-1]] * (1.0 + rng.normal(0.0, 0.002, n))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.006, n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.006, n)))
    volume = rng.integers(100_000, 600_000, n).astype(float)
    df = pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume}, index=dates)
    df.index.name = "Date"
    return df


@pytest.fixture(scope="session")
def ohlcv() -> pd.DataFrame:
    return make_ohlcv(1300, seed=11)


@pytest.fixture()
def storage(tmp_path):
    from mega_invest.storage import Storage
    return Storage(tmp_path / "data")


def make_bars(rows: list[tuple[float, float, float, float]], volumes: list[float] | None = None,
              start: str = "2024-01-01") -> pd.DataFrame:
    """rows: (open, high, low, close)"""
    idx = pd.bdate_range(start, periods=len(rows))
    df = pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"], index=idx)
    df["Volume"] = volumes if volumes is not None else [1_000_000.0] * len(rows)
    df.index.name = "Date"
    return df
