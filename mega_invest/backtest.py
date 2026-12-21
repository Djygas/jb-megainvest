# -*- coding: utf-8 -*-
"""Walk-forward бэктест прогнозной модели (без заглядывания в будущее)."""
from __future__ import annotations

import logging
import math
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .ensemble import recency_weights
from .indicators import build_feature_dataset, compute_indicators

log = logging.getLogger(__name__)


def run_backtest(
    df: pd.DataFrame,
    *,
    horizon_days: int = 90,
    step: int = 30,
    fast: bool = False,
    cost_per_side: float = 0.0005,
    progress: Callable[[str, int], None] | None = None,
) -> dict | None:
    """Честный walk-forward тест на последних ``horizon_days`` торговых днях.

    Ансамбль бэктеста (Ridge + HistGradientBoosting) переобучается каждые ``step``
    торговых дней только на данных, доступных до соответствующего блока. Сделки
    совершаются по прогнозу на следующий день: лонг при прогнозе > 0, иначе кэш.
    Учитывается комиссия ``cost_per_side`` за каждое изменение позиции.
    """
    if df is None or len(df) < 80:
        return None
    try:
        ind = compute_indicators(df)
        X, y, _cols = build_feature_dataset(ind, horizon=1)
    except Exception as exc:  # noqa: BLE001
        log.info("Бэктест: не удалось подготовить данные: %s", exc)
        return None
    n = len(X)
    if n < 80:
        return None
    test_n = min(int(horizon_days), n - 60)
    if test_n < 20:
        return None
    # Для режима сравнения немного сокращаем окно, чтобы не тормозить интерфейс
    if fast:
        test_n = min(test_n, 60)
    start = n - test_n
    y_all = y.to_numpy(dtype=float)
    preds = np.full(test_n, np.nan)
    max_iter = 30 if fast else 45
    blocks = list(range(start, n, max(1, step)))
    if progress:
        progress("Walk-forward бэктест (проверка на истории)…", 72)

    for bi, block_start in enumerate(blocks):
        block_end = min(n, block_start + step)
        X_tr = X.iloc[:block_start]
        raw_tr = y_all[:block_start]
        if len(X_tr) < 30:
            continue
        lo, hi = np.quantile(raw_tr, [0.005, 0.995])
        y_tr = np.clip(raw_tr, float(lo), float(hi))
        try:
            sw = recency_weights(len(X_tr), half_life=180.0)
            scaler = StandardScaler()
            Xs = scaler.fit_transform(X_tr)
            ridge = Ridge(alpha=10.0)
            ridge.fit(Xs, y_tr, sample_weight=sw)
            hgb = HistGradientBoostingRegressor(
                max_iter=max_iter, learning_rate=0.06, max_depth=3,
                min_samples_leaf=20, l2_regularization=1.0,
                early_stopping=False, random_state=42,
            )
            hgb.fit(X_tr, y_tr, sample_weight=sw)
            X_te = X.iloc[block_start:block_end]
            p_ridge = ridge.predict(scaler.transform(X_te))
            p_hgb = hgb.predict(X_te)
            preds[block_start - start:block_end - start] = 0.4 * p_ridge + 0.6 * p_hgb
        except Exception as exc:  # noqa: BLE001
            log.warning("Бэктест: блок %d не обучен: %s", bi, exc)
            continue
        if progress:
            progress("Walk-forward бэктест (проверка на истории)…", 72 + int(8 * (bi + 1) / max(1, len(blocks))))

    mask = np.isfinite(preds)
    if mask.sum() < 15:
        return None
    p = preds[mask]
    actual = y_all[start:start + test_n][mask]
    err = p - actual
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(np.square(err))))
    dir_acc = float(np.mean((p > 0) == (actual > 0)) * 100.0)

    # Торговая стратегия: лонг при положительном прогнозе, иначе вне рынка.
    pos = (p > 0).astype(int)
    prev = np.concatenate([[0], pos[:-1]])
    changes = pos != prev
    trades = int(changes.sum())
    # Издержки: при входе/выходе из позиции; на последнем баре выход не нужен.
    strat = pos * actual - changes.astype(float) * cost_per_side
    buy_hold_log = float(np.sum(actual))
    strat_log = float(np.sum(strat))
    strategy_return = (math.exp(strat_log) - 1.0) * 100.0
    buy_hold_return = (math.exp(buy_hold_log) - 1.0) * 100.0

    strat_equity = np.exp(np.cumsum(strat))
    peak = np.maximum.accumulate(np.concatenate([[1.0], strat_equity]))[1:]
    strat_dd = float(np.min(strat_equity / peak - 1.0) * 100.0) if len(strat_equity) else 0.0
    bh_equity = np.exp(np.cumsum(actual))
    bh_peak = np.maximum.accumulate(np.concatenate([[1.0], bh_equity]))[1:]
    bh_dd = float(np.min(bh_equity / bh_peak - 1.0) * 100.0) if len(bh_equity) else 0.0

    long_days = actual[pos == 1]
    win_rate = float(np.mean(long_days > 0) * 100.0) if len(long_days) else float("nan")
    try:
        ic = float(pd.Series(p).corr(pd.Series(actual), method="spearman"))
        if not math.isfinite(ic):
            ic = 0.0
    except Exception:
        ic = 0.0

    if dir_acc >= 60:
        reliability = "Точность выше случайной на тестовом окне"
    elif dir_acc >= 52:
        reliability = "Слабое преимущество над случайным угадыванием"
    elif dir_acc >= 45:
        reliability = "Точность на уровне случайной"
    else:
        reliability = "Точность ниже случайной на тестовом окне"

    return {
        "model": "Walk-forward ансамбль Ridge + HistGradientBoosting",
        "test_days": int(mask.sum()),
        "requested_days": int(test_n),
        "train_samples": int(start),
        "retrain_every": int(step),
        "direction_accuracy": float(dir_acc),
        "mae": float(mae),
        "rmse": float(rmse),
        "mae_pct": float(mae * 100.0),
        "rmse_pct": float(rmse * 100.0),
        "strategy_return": float(strategy_return),
        "buy_hold_return": float(buy_hold_return),
        "excess_return": float(strategy_return - buy_hold_return),
        "trades": int(trades),
        "win_rate": None if not math.isfinite(win_rate) else float(win_rate),
        "max_drawdown_strategy": float(strat_dd),
        "max_drawdown_buy_hold": float(bh_dd),
        "ic": float(ic),
        "cost_per_side_pct": float(cost_per_side * 100.0),
        "reliability": reliability,
    }
