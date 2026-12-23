# -*- coding: utf-8 -*-
"""Квантильные модели и вероятностные сценарии JB MegaInvest v6.0 MEGA.

Модуль добавляет к точечному ансамблю из 6 ML-моделей квантильную модель
(по умолчанию LightGBM с функцией потерь ``quantile``; резерв — sklearn
HistGradientBoostingRegressor / GradientBoostingRegressor, затем эмпирические
квантили). Модель напрямую прогнозирует уровни логарифмической доходности
за горизонт h: p2.5, p05, p25, p50, p75, p95, p97.5.

Из квантилей на конце горизонта строятся:
  * вероятности сценариев P(доходность > X%), P(падение > Y%), P(рост);
  * сценарные плашки (стресс p05, пессимистичный p25, центральный p50,
    оптимистичный p75);
  * квантильные траектории по дням (через масштаб sqrt(t/h));
  * вероятности максимальной просадки внутри горизонта (блочный бутстрэп,
    откалиброванный по ширине квантилей).

Вероятности по квантилям — интерполяция обратной функции распределения в
пробит-шкале; за пределами p2.5/p97.5 используется линейная экстраполяция в
пробит-шкале с ограничением хвоста 0.1%. Это прозрачная и воспроизводимая
эвристика, а не гарантия.
"""
from __future__ import annotations

import logging
import math
import warnings
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from .ensemble import recency_weights

log = logging.getLogger(__name__)

QUANTILE_LEVELS: tuple[float, ...] = (0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975)
LEVEL_KEYS: dict[float, str] = {
    0.025: "p025", 0.05: "p05", 0.25: "p25", 0.5: "p50",
    0.75: "p75", 0.95: "p95", 0.975: "p975",
}
KEY_LEVELS: dict[str, float] = {v: k for k, v in LEVEL_KEYS.items()}
SCENARIO_CARDS: tuple[tuple[float, str, str], ...] = (
    (0.05, "stress", "Стресс (p05)"),
    (0.25, "pessimistic", "Пессимистичный (p25)"),
    (0.5, "central", "Центральный (p50)"),
    (0.75, "optimistic", "Оптимистичный (p75)"),
)
DEFAULT_DD_THRESHOLDS: tuple[float, ...] = (5.0, 10.0, 20.0)
_NORM = NormalDist()
_Z_CLAMP = 3.09  # ~0.1% / 99.9% — ограничение хвоста вероятностей
_PROB_MIN, _PROB_MAX = 0.001, 0.999

try:  # LightGBM — основной квантильный движок (лёгкая зависимость ~1.4 МБ)
    import lightgbm as _lgb  # type: ignore

    HAS_LIGHTGBM = True
except Exception:  # pragma: no cover - проверяется тестами при наличии/отсутствии
    _lgb = None  # type: ignore
    HAS_LIGHTGBM = False


# --------------------------------------------------------------------------- #
# Построение и обучение квантильных моделей
# --------------------------------------------------------------------------- #
def _make_quantile_model(level: float, *, fast: bool, backend: str) -> Any:
    """Создаёт одну квантильную регрессионную модель для уровня ``level``."""
    if backend == "lightgbm" and HAS_LIGHTGBM:
        return _lgb.LGBMRegressor(
            objective="quantile",
            alpha=float(level),
            n_estimators=48 if fast else 90,
            learning_rate=0.06,
            num_leaves=11 if fast else 15,
            max_depth=4,
            min_child_samples=24 if fast else 20,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=1,
            verbosity=-1,
            force_col_wise=True,
        )
    from sklearn.ensemble import GradientBoostingRegressor

    return GradientBoostingRegressor(
        loss="quantile",
        alpha=float(level),
        n_estimators=35 if fast else 60,
        learning_rate=0.06,
        max_depth=2,
        min_samples_leaf=10,
        random_state=42,
    )


def _fix_crossing(matrix: np.ndarray) -> np.ndarray:
    """Устраняет пересечение квантилей: каждая строка становится неубывающей."""
    arr = np.asarray(matrix, dtype=float).copy()
    if arr.ndim == 1:
        return np.maximum.accumulate(arr)
    for i in range(arr.shape[0]):
        row = arr[i]
        if np.all(np.isfinite(row)):
            arr[i] = np.maximum.accumulate(row)
    return arr


def _fit_quantile_set(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_pred: pd.DataFrame,
    *,
    fast: bool,
    backend: str,
    sample_weight: np.ndarray | None = None,
) -> np.ndarray:
    """Обучает 7 квантильных моделей и возвращает матрицу (n_pred, 7)."""
    cols: list[np.ndarray] = []
    for level in QUANTILE_LEVELS:
        model = _make_quantile_model(level, fast=fast, backend=backend)
        try:
            if sample_weight is not None:
                model.fit(X_tr, y_tr, sample_weight=sample_weight)
            else:
                model.fit(X_tr, y_tr)
        except Exception:
            if backend == "lightgbm":
                model = _make_quantile_model(level, fast=fast, backend="sklearn")
                if sample_weight is not None:
                    model.fit(X_tr, y_tr, sample_weight=sample_weight)
                else:
                    model.fit(X_tr, y_tr)
            else:
                raise
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pred = np.asarray(model.predict(X_pred), dtype=float)
        cols.append(pred)
    return _fix_crossing(np.column_stack(cols))


@dataclass
class QuantileForecast:
    """Результат квантильной модели: прогноз на последнем баре + OOF-метрики."""

    levels: tuple[float, ...] = QUANTILE_LEVELS
    terminal: dict[float, float] = field(default_factory=dict)
    oof: np.ndarray | None = None
    oof_actual: np.ndarray | None = None
    model: str = ""
    backend: str = ""
    fallback: bool = False
    error: str = ""
    n_train: int = 0
    metrics: dict[str, Any] | None = None

    def oof_metrics(self) -> dict[str, Any]:
        """Покрытие коридоров и pinball-loss на out-of-fold прогнозах."""
        if self.metrics is not None:
            return dict(self.metrics)
        if self.oof is None or self.oof_actual is None:
            return {"available": False}
        valid = np.all(np.isfinite(self.oof), axis=1) & np.isfinite(self.oof_actual)
        n = int(valid.sum())
        if n < 10:
            return {"available": False, "n_oof": n}
        q = self.oof[valid]
        y = self.oof_actual[valid]
        p025, p05, p25, p50, p75, p95, p975 = (q[:, i] for i in range(len(QUANTILE_LEVELS)))
        cov95 = float(np.mean((y >= p025) & (y <= p975)) * 100.0)
        cov90 = float(np.mean((y >= p05) & (y <= p95)) * 100.0)
        cov50 = float(np.mean((y >= p25) & (y <= p75)) * 100.0)
        hits = {
            0.025: (p025 <= y).astype(float),
            0.05: (p05 <= y).astype(float),
            0.25: (p25 <= y).astype(float),
            0.5: (p50 <= y).astype(float),
            0.75: (p75 <= y).astype(float),
            0.95: (p95 <= y).astype(float),
            0.975: (p975 <= y).astype(float),
        }
        pinballs: list[float] = []
        for i, level in enumerate(QUANTILE_LEVELS):
            diff = y - q[:, i]
            pinballs.append(float(np.mean(np.maximum(level * diff, (level - 1.0) * diff))))
        return {
            "available": True,
            "n_oof": n,
            "coverage_95": round(cov95, 2),
            "coverage_90": round(cov90, 2),
            "coverage_50": round(cov50, 2),
            "pinball_loss": round(float(np.mean(pinballs)), 6),
            "target_coverage_95": 95.0,
            "target_coverage_90": 90.0,
            "hit_rates": {LEVEL_KEYS[level]: round(float(np.mean(v)) * 100.0, 2) for level, v in hits.items()},
        }

    def terminal_array(self) -> np.ndarray:
        return np.array([self.terminal.get(level, np.nan) for level in self.levels], dtype=float)


def _empirical_fallback(y: np.ndarray | None, *, error: str = "") -> QuantileForecast:
    """Эмпирические квантили — крайний резерв, если квантильные модели недоступны."""
    if y is not None and len(y) >= 20:
        y_arr = np.asarray(y, dtype=float)
        y_arr = y_arr[np.isfinite(y_arr)]
        qs = np.quantile(y_arr, QUANTILE_LEVELS) if len(y_arr) else np.zeros(len(QUANTILE_LEVELS))
    else:
        qs = np.array([-0.05, -0.04, -0.02, 0.0, 0.02, 0.04, 0.05], dtype=float)
    qs = _fix_crossing(qs)
    return QuantileForecast(
        terminal={float(lv): float(v) for lv, v in zip(QUANTILE_LEVELS, qs)},
        model="Эмпирические квантили (резерв)",
        backend="empirical",
        fallback=True,
        error=error,
    )


def _metrics_from_eval(q_fit: np.ndarray, y_eval: np.ndarray) -> dict[str, Any]:
    """Метрики покрытия и pinball-loss для матрицы квантилей q_fit (7,) на y_eval."""
    q = np.asarray(q_fit, dtype=float)
    y = np.asarray(y_eval, dtype=float)
    q = np.maximum.accumulate(q)
    p025, p05, p25, p50, p75, p95, p975 = q
    hit_rates = {
        "p025": round(float(np.mean(y >= p025)) * 100.0, 2),
        "p05": round(float(np.mean(y >= p05)) * 100.0, 2),
        "p25": round(float(np.mean(y >= p25)) * 100.0, 2),
        "p50": round(float(np.mean(y >= p50)) * 100.0, 2),
        "p75": round(float(np.mean(y >= p75)) * 100.0, 2),
        "p95": round(float(np.mean(y >= p95)) * 100.0, 2),
        "p975": round(float(np.mean(y >= p975)) * 100.0, 2),
    }
    pinballs: list[float] = []
    for i, level in enumerate(QUANTILE_LEVELS):
        diff = y - q[i]
        pinballs.append(float(np.mean(np.maximum(level * diff, (level - 1.0) * diff))))
    return {
        "available": True,
        "coverage_95": round(float(np.mean((y >= p025) & (y <= p975)) * 100.0), 2),
        "coverage_90": round(float(np.mean((y >= p05) & (y <= p95)) * 100.0), 2),
        "coverage_50": round(float(np.mean((y >= p25) & (y <= p75)) * 100.0), 2),
        "pinball_loss": round(float(np.mean(pinballs)), 6),
        "target_coverage_95": 95.0,
        "target_coverage_90": 90.0,
        "hit_rates": hit_rates,
    }


def weighted_quantile(values: np.ndarray, weights: np.ndarray,
                      levels: tuple[float, ...] | np.ndarray = QUANTILE_LEVELS) -> np.ndarray:
    """Взвешенные квантили (метод серединных накопленных весов)."""
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    mask = np.isfinite(v) & np.isfinite(w) & (w > 0)
    v, w = v[mask], w[mask]
    if len(v) == 0:
        return np.full(len(levels), np.nan, dtype=float)
    if len(v) == 1:
        return np.full(len(levels), float(v[0]), dtype=float)
    order = np.argsort(v, kind="mergesort")
    v, w = v[order], w[order]
    cw = np.cumsum(w) - 0.5 * w
    total = float(np.sum(w))
    if total <= 0:
        return np.quantile(v, levels)
    cw = cw / total
    qs = np.asarray(levels, dtype=float)
    return np.interp(qs, cw, v, left=float(v[0]), right=float(v[-1]))


RESIDUAL_HALF_LIFE = 150.0  # полураспад веса свежести OOF-остатков, торговых баров


def _expanding_weighted_metrics(resid: np.ndarray, positions: np.ndarray, *,
                                half_life: float = RESIDUAL_HALF_LIFE,
                                start_frac: float = 0.5) -> dict[str, Any]:
    """Честная walk-forward оценка покрытия: expanding-окно + веса свежести.

    Для каждой точки k из последних (1 − start_frac) OOF-остатков квантили
    строятся только по предыдущим остаткам с экспоненциальными весами
    (полураспад ``half_life`` баров), затем проверяется попадание факта.
    """
    n = len(resid)
    start = max(40, int(n * start_frac))
    if n - start < 15:
        return {"available": False}
    hit95 = hit90 = hit50 = 0
    hit_rates = {LEVEL_KEYS[lv]: 0 for lv in QUANTILE_LEVELS}
    pinball_sum = 0.0
    count = 0
    levels = QUANTILE_LEVELS
    for k in range(start, n):
        prev = resid[:k]
        pos = positions[:k]
        w = np.power(0.5, np.maximum(0.0, float(positions[k]) - pos) / max(half_life, 1.0))
        q = _fix_crossing(weighted_quantile(prev, w, levels))
        y = float(resid[k])
        if q[0] <= y <= q[6]:
            hit95 += 1
        if q[1] <= y <= q[5]:
            hit90 += 1
        if q[2] <= y <= q[4]:
            hit50 += 1
        for i, lv in enumerate(levels):
            if y >= q[i]:
                hit_rates[LEVEL_KEYS[lv]] += 1
            diff = y - q[i]
            pinball_sum += float(max(lv * diff, (lv - 1.0) * diff))
        count += 1
    if count == 0:
        return {"available": False}
    return {
        "available": True,
        "n_oof": int(count),
        "coverage_95": round(hit95 / count * 100.0, 2),
        "coverage_90": round(hit90 / count * 100.0, 2),
        "coverage_50": round(hit50 / count * 100.0, 2),
        "pinball_loss": round(pinball_sum / (count * len(levels)), 6),
        "target_coverage_95": 95.0,
        "target_coverage_90": 90.0,
        "hit_rates": {k: round(v / count * 100.0, 2) for k, v in hit_rates.items()},
        "evaluation": "expanding_walk_forward_weighted_oof_residuals",
        "half_life_bars": float(half_life),
    }


def residual_quantile_forecast(
    ens: Any,
    y: np.ndarray | pd.Series,
    *,
    n_train: int | None = None,
    half_life: float = RESIDUAL_HALF_LIFE,
) -> QuantileForecast:
    """Квантили из out-of-fold остатков ансамбля (быстро и калиброванно).

    Для каждого walk-forward OOF-наблюдения уже есть взвешенный прогноз
    ансамбля ``ens.oof_pred``; остатки ``y - oof_pred`` образуют эмпирическое
    распределение ошибок вне выборки. Квантили остатков с экспоненциальными
    весами свежести (полураспад 150 торговых баров) задают форму прогнозного
    распределения вокруг центрального прогноза — без дополнительного обучения
    тяжёлых моделей и с адаптацией к текущему режиму волатильности.

    Покрытие измеряется честно на expanding-окне: для каждой из последних 50%
    OOF-точек квантили строятся только по прошлым остаткам (с теми же весами),
    затем проверяется попадание фактической доходности.
    """
    y_arr = np.asarray(y, dtype=float)
    oof_pred = getattr(ens, "oof_pred", None)
    if oof_pred is None:
        return _empirical_fallback(y_arr, error="Ансамбль не вернул OOF-прогнозы")
    oof_arr = np.asarray(oof_pred, dtype=float)
    if len(oof_arr) != len(y_arr):
        return _empirical_fallback(y_arr, error="Размер OOF-прогнозов не совпадает с y")
    mask = np.isfinite(oof_arr) & np.isfinite(y_arr)
    if int(mask.sum()) < 30:
        return _empirical_fallback(y_arr, error="Недостаточно OOF-остатков для квантильной оценки")
    resid = (y_arr - oof_arr)[mask]
    positions = np.where(mask)[0].astype(float)
    # Веса свежести для терминальных квантилей: последние OOF-наблюдения важнее
    w_all = np.power(0.5, np.maximum(0.0, float(positions[-1]) - positions) / max(float(half_life), 1.0))
    q_all = _fix_crossing(weighted_quantile(resid, w_all, QUANTILE_LEVELS))
    metrics: dict[str, Any] = {"available": False, "n_residuals": int(len(resid))}
    try:
        m = _expanding_weighted_metrics(resid, positions, half_life=half_life)
        if m.get("available"):
            metrics = m
            metrics["n_residuals"] = int(len(resid))
    except Exception as exc:  # noqa: BLE001 — метрики не должны ломать прогноз
        log.warning("Не удалось оценить OOF-покрытие квантилей: %s", exc)
    return QuantileForecast(
        terminal={float(lv): float(v) for lv, v in zip(QUANTILE_LEVELS, q_all)},
        model="Residual Quantile (OOF-остатки ансамбля, веса свежести)",
        backend="residual",
        fallback=False,
        n_train=int(n_train if n_train is not None else len(y_arr)),
        metrics=metrics,
    )


def train_quantile_forecast(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    fast: bool = False,
    embargo: int = 0,
    horizon: int = 1,
    progress: Callable[[str, int], None] | None = None,
) -> QuantileForecast:
    """Обучает квантильную модель с walk-forward OOF-оценкой покрытия.

    Схема валидации аналогична ансамблю: 2 фолда TimeSeriesSplit, из обучающей
    части каждого фолда выбрасываются последние ``embargo`` наблюдений (обычно h),
    чтобы перекрывающиеся горизонты не давали утечку. На финальном обучении
    используются веса свежести (полураспад 180 баров).
    """
    y_raw = np.asarray(y, dtype=float)
    mask_finite = np.isfinite(y_raw)
    if len(X) < 45 or int(mask_finite.sum()) < 30:
        return _empirical_fallback(y_raw, error="Недостаточно данных для квантильной модели")
    if len(y_raw) >= 20:
        lo, hi = np.quantile(y_raw[mask_finite], [0.005, 0.995])
        y_arr = np.clip(y_raw, float(lo), float(hi))
    else:
        y_arr = y_raw.copy()
    n = len(X)
    backend = "lightgbm" if HAS_LIGHTGBM else "sklearn"
    tscv = TimeSeriesSplit(n_splits=2)
    oof = np.full((n, len(QUANTILE_LEVELS)), np.nan, dtype=float)
    used_folds = 0
    last_error = ""
    try:
        for fold_i, (tr_idx, va_idx) in enumerate(tscv.split(X), start=1):
            if progress:
                progress(f"Квантильная модель: walk-forward фолд {fold_i}/2…", 30 + int(12 * (fold_i - 1) / 2))
            if embargo > 0:
                if len(tr_idx) - embargo < 30:
                    continue
                tr_idx = tr_idx[:-embargo]
            if len(tr_idx) < 25 or len(va_idx) == 0:
                continue
            X_tr, y_tr = X.iloc[tr_idx], y_arr[tr_idx]
            X_va = X.iloc[va_idx]
            pred = _fit_quantile_set(X_tr, y_tr, X_va, fast=fast, backend=backend)
            oof[va_idx, :] = _fix_crossing(pred)
            used_folds += 1
        if used_folds == 0:
            raise ValueError("Недостаточно данных для walk-forward квантильной валидации")
        sw = recency_weights(n, half_life=180.0)
        last_pred = _fit_quantile_set(X, y_arr, X.iloc[[-1]], fast=fast, backend=backend, sample_weight=sw)
        row = _fix_crossing(last_pred[0])
        if not np.all(np.isfinite(row)):
            raise ValueError("Квантильная модель вернула нечисловой прогноз")
        model_name = "LightGBM Quantile" if backend == "lightgbm" else "Sklearn Quantile GBDT"
        return QuantileForecast(
            terminal={float(lv): float(v) for lv, v in zip(QUANTILE_LEVELS, row)},
            oof=_fix_crossing(oof),
            oof_actual=y_arr.copy(),
            model=model_name,
            backend=backend,
            fallback=False,
            n_train=n,
        )
    except Exception as exc:  # noqa: BLE001 — квантильная модель не должна ломать прогноз
        last_error = str(exc)[:200]
        log.warning("Квантильная модель недоступна, используется резерв: %s", exc)
        if backend == "lightgbm":
            # Одна повторная попытка на sklearn-бэкенде
            try:
                return _train_sklearn_fallback(
                    X, y_arr, fast=fast, embargo=embargo, n=n, progress=progress
                )
            except Exception as exc2:  # noqa: BLE001
                last_error = f"{last_error}; {str(exc2)[:160]}"
        return _empirical_fallback(y_arr, error=last_error)


def _train_sklearn_fallback(
    X: pd.DataFrame, y_arr: np.ndarray, *, fast: bool, embargo: int, n: int,
    progress: Callable[[str, int], None] | None = None,
) -> QuantileForecast:
    """Повторная попытка обучить квантильные модели на sklearn-бэкенде."""
    tscv = TimeSeriesSplit(n_splits=2)
    oof = np.full((n, len(QUANTILE_LEVELS)), np.nan, dtype=float)
    used = 0
    for fold_i, (tr_idx, va_idx) in enumerate(tscv.split(X), start=1):
        if embargo > 0:
            if len(tr_idx) - embargo < 30:
                continue
            tr_idx = tr_idx[:-embargo]
        if len(tr_idx) < 25 or len(va_idx) == 0:
            continue
        pred = _fit_quantile_set(X.iloc[tr_idx], y_arr[tr_idx], X.iloc[va_idx], fast=fast, backend="sklearn")
        oof[va_idx, :] = _fix_crossing(pred)
        used += 1
    if used == 0:
        raise ValueError("sklearn-фолбэк: нет валидных фолдов")
    sw = recency_weights(n, half_life=180.0)
    row = _fix_crossing(
        _fit_quantile_set(X, y_arr, X.iloc[[-1]], fast=fast, backend="sklearn", sample_weight=sw)[0]
    )
    return QuantileForecast(
        terminal={float(lv): float(v) for lv, v in zip(QUANTILE_LEVELS, row)},
        oof=_fix_crossing(oof),
        oof_actual=y_arr.copy(),
        model="Sklearn Quantile GBDT (резерв)",
        backend="sklearn",
        fallback=False,
        n_train=n,
    )


# --------------------------------------------------------------------------- #
# Вероятности из квантилей
# --------------------------------------------------------------------------- #
def _probit(p: float) -> float:
    return _NORM.inv_cdf(min(max(float(p), 1e-9), 1.0 - 1e-9))


def _cdf(z: float) -> float:
    return _NORM.cdf(min(max(float(z), -8.0), 8.0))


def cdf_at(quantiles: dict[float, float] | np.ndarray, threshold: float,
           levels: tuple[float, ...] = QUANTILE_LEVELS) -> float:
    """P(X <= threshold) по квантильной функции (интерполяция в пробит-шкале)."""
    if isinstance(quantiles, dict):
        ordered = sorted(quantiles.keys())
        lv = np.asarray(ordered, dtype=float)
        vals = np.asarray([quantiles[k] for k in ordered], dtype=float)
    else:
        lv = np.asarray(levels, dtype=float)
        vals = np.asarray(quantiles, dtype=float)
    if len(vals) != len(lv) or len(vals) < 2 or not np.all(np.isfinite(vals)):
        return 0.5
    vals = np.maximum.accumulate(vals)
    if not np.isfinite(threshold):
        return 0.5
    z = np.asarray([_probit(p) for p in lv], dtype=float)
    if threshold <= vals[0]:
        if vals[1] > vals[0] + 1e-15:
            slope = (z[1] - z[0]) / (vals[1] - vals[0])
            zx = z[0] + slope * (threshold - vals[0])
        else:
            zx = z[0] - 3.0
    elif threshold >= vals[-1]:
        if vals[-1] > vals[-2] + 1e-15:
            slope = (z[-1] - z[-2]) / (vals[-1] - vals[-2])
            zx = z[-1] + slope * (threshold - vals[-1])
        else:
            zx = z[-1] + 3.0
    else:
        i = int(np.searchsorted(vals, threshold, side="right") - 1)
        i = max(0, min(i, len(vals) - 2))
        width = vals[i + 1] - vals[i]
        if width <= 1e-15:
            zx = z[i]
        else:
            zx = z[i] + (threshold - vals[i]) / width * (z[i + 1] - z[i])
    zx = min(max(float(zx), -_Z_CLAMP), _Z_CLAMP)
    return float(min(max(_cdf(zx), _PROB_MIN), _PROB_MAX))


def prob_above(quantiles: dict[float, float] | np.ndarray, threshold: float,
               levels: tuple[float, ...] = QUANTILE_LEVELS) -> float:
    """P(X > threshold) по квантильной функции; результат в [0.001; 0.999]."""
    return float(min(max(1.0 - cdf_at(quantiles, threshold, levels), _PROB_MIN), _PROB_MAX))


def _quantile_dict_from_array(values: np.ndarray, levels: tuple[float, ...] = QUANTILE_LEVELS) -> dict[float, float]:
    return {float(lv): float(v) for lv, v in zip(levels, _fix_crossing(values))}


def scenario_probabilities(
    terminal_returns: dict[float, float],
    *,
    up_pct: float = 10.0,
    down_pct: float = 10.0,
    extra_thresholds: tuple[float, ...] = (5.0, 10.0, 20.0),
) -> dict[str, Any]:
    """Расчёт вероятностей сценариев по терминальным квантилям лог-доходности."""
    lv = tuple(sorted(terminal_returns.keys()))
    p_up = prob_above(terminal_returns, 0.0, levels=lv)
    p_down = cdf_at(terminal_returns, 0.0, levels=lv)
    log_up = math.log1p(max(up_pct, 0.01) / 100.0)
    log_down = math.log1p(-min(max(down_pct, 0.01), 95.0) / 100.0)
    p_up_thr = prob_above(terminal_returns, log_up, levels=lv)
    p_down_thr = 1.0 - prob_above(terminal_returns, log_down, levels=lv)
    probs_up: dict[str, float] = {}
    probs_down: dict[str, float] = {}
    for thr in extra_thresholds:
        log_t = math.log1p(thr / 100.0)
        probs_up[f"+{thr:g}%"] = round(prob_above(terminal_returns, log_t, levels=lv) * 100.0, 1)
        probs_down[f"-{thr:g}%"] = round((1.0 - prob_above(terminal_returns, -log_t, levels=lv)) * 100.0, 1)
    return {
        "prob_up": round(p_up * 100.0, 1),
        "prob_down": round(p_down * 100.0, 1),
        "prob_up_threshold": round(p_up_thr * 100.0, 1),
        "prob_down_threshold": round(p_down_thr * 100.0, 1),
        "up_pct": float(up_pct),
        "down_pct": float(down_pct),
        "probs_up_by_threshold": probs_up,
        "probs_down_by_threshold": probs_down,
    }


# --------------------------------------------------------------------------- #
# Траектории, сценарии, просадка
# --------------------------------------------------------------------------- #
def align_terminal_quantiles(
    raw: dict[float, float],
    central_log: float,
    safety: float,
) -> dict[float, float]:
    """Сдвигает форму распределения к центральному прогнозу и ограничивает хвосты.

    ``raw`` — квантили лог-доходности от квантильной модели (или смеси форм).
    Возвращает монотонные квантили, у которых медиана p50 равна ``central_log``
    (в пределах safety), а значения лежат в [-safety, +safety].
    """
    if not raw:
        return {lv: float(central_log) for lv in QUANTILE_LEVELS}
    levels = sorted(raw.keys())
    med = float(raw.get(0.5, np.median([raw[k] for k in levels])))
    dev = {}
    for lv in levels:
        d = float(raw[lv]) - med
        if lv < 0.5:
            d = min(d, 0.0)
        elif lv > 0.5:
            d = max(d, 0.0)
        else:
            d = 0.0
        dev[lv] = d
    out: dict[float, float] = {}
    for lv in levels:
        v = float(np.clip(central_log + dev[lv], -safety, safety))
        out[lv] = v
    # монотонность и фиксация медианы = центральный прогноз
    ordered = sorted(out.keys())
    vals = np.maximum.accumulate(np.array([out[k] for k in ordered], dtype=float))
    out = {k: float(v) for k, v in zip(ordered, vals)}
    if 0.5 in out:
        c = float(np.clip(central_log, -safety, safety))
        out[0.5] = c
        for k in ordered:
            if k < 0.5:
                out[k] = min(out[k], c)
            elif k > 0.5:
                out[k] = max(out[k], c)
    return out


def build_quantile_paths(
    current_price: float,
    central_log: float,
    days: int,
    terminal_returns: dict[float, float],
) -> dict[str, list[float]]:
    """Строит траектории квантилей по дням: лог-путь = drift*t + dev*sqrt(t).

    p50-путь в точности совпадает с центральной траекторией (равномерный
    лог-дрейф), а отклонения квантилей расширяются пропорционально sqrt(t/h).
    """
    days = int(max(days, 1))
    paths: dict[str, list[float]] = {LEVEL_KEYS[lv]: [] for lv in QUANTILE_LEVELS}
    price = max(float(current_price), 1e-12)
    for t in range(1, days + 1):
        frac = t / days
        sqrt_frac = math.sqrt(frac)
        for lv in QUANTILE_LEVELS:
            r_term = float(terminal_returns.get(lv, central_log))
            dev = r_term - central_log
            log_val = central_log * frac + dev * sqrt_frac
            if lv == 0.5:
                log_val = central_log * frac
            paths[LEVEL_KEYS[lv]].append(float(price * math.exp(log_val)))
    return paths


def scenario_cards(
    current_price: float,
    terminal_returns: dict[float, float],
) -> list[dict[str, Any]]:
    """Сценарные плашки: стресс p05, пессимистичный p25, центральный p50, оптимистичный p75."""
    cards: list[dict[str, Any]] = []
    hint = {
        "stress": "В ~5% сценариев доходность ниже этого уровня",
        "pessimistic": "В ~25% сценариев доходность ниже этого уровня",
        "central": "Медиана распределения (p50)",
        "optimistic": "В ~25% сценариев доходность выше этого уровня",
    }
    for level, key, label in SCENARIO_CARDS:
        r = float(terminal_returns.get(level, 0.0))
        price = float(current_price * math.exp(r))
        cards.append({
            "key": key,
            "level": level,
            "quantile": LEVEL_KEYS[level],
            "label": label,
            "price": price,
            "return_pct": (math.exp(r) - 1.0) * 100.0,
            "prob_text": hint[key],
        })
    return cards


def simulate_drawdown_probs(
    hist_log: np.ndarray,
    total_log: float,
    days: int,
    terminal_returns: dict[float, float] | None,
    *,
    seed: int,
    n_paths: int = 2000,
    block: int = 5,
    thresholds: tuple[float, ...] = DEFAULT_DD_THRESHOLDS,
) -> dict[str, Any]:
    """Вероятности максимальной просадки внутри горизонта (блочный бутстрэп).

    Исторические центрированные дневные лог-доходности сэмплируются блоками;
    масштаб шума подгоняется под ширину p05–p95 квантильной модели, чтобы
    просадка была согласована с прогнозным коридором. Это оценка, а не гарантия.
    """
    hist = np.asarray(hist_log, dtype=float)
    hist = hist[np.isfinite(hist)]
    out: dict[str, Any] = {f"dd_{int(round(t))}pct": None for t in thresholds}
    out["method"] = "block_bootstrap_scaled"
    if len(hist) < 20 or days <= 0 or n_paths <= 0:
        return out
    centered = hist - float(np.mean(hist))
    n_hist = len(centered)
    block = max(2, min(int(block), max(2, n_hist // 4)))
    n_blocks = int(math.ceil(days / block))
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    max_start = max(1, n_hist - block + 1)
    starts = rng.integers(0, max_start, size=(int(n_paths), n_blocks))
    idx = starts[:, :, None] + np.arange(block)[None, None, :]
    sampled = centered[idx].reshape(int(n_paths), n_blocks * block)[:, :days]
    cum = np.cumsum(sampled, axis=1)
    if terminal_returns:
        lv = sorted(terminal_returns.keys())
        lo = float(terminal_returns.get(0.05, min(terminal_returns[k] for k in lv)))
        hi = float(terminal_returns.get(0.95, max(terminal_returns[k] for k in lv)))
        target = max(hi - lo, 1e-9)
        hist_spread = float(np.quantile(cum[:, -1], 0.95) - np.quantile(cum[:, -1], 0.05))
        k = target / hist_spread if hist_spread > 1e-9 else 1.0
        k = float(np.clip(k, 0.25, 4.0))
        cum = cum * k
    cum = cum - np.median(cum, axis=0, keepdims=True)
    t_frac = np.arange(1, days + 1, dtype=float) / float(days)
    log_paths = float(total_log) * t_frac[None, :] + cum
    prices = np.exp(log_paths)
    ones = np.ones((int(n_paths), 1), dtype=float)
    peak = np.maximum.accumulate(np.concatenate([ones, prices], axis=1), axis=1)[:, 1:]
    dd = prices / np.maximum(peak, 1e-12) - 1.0
    max_dd = np.min(dd, axis=1)  # <= 0
    for thr in thresholds:
        out[f"dd_{int(round(thr))}pct"] = round(float(np.mean(max_dd <= -float(thr) / 100.0)) * 100.0, 1)
    out["dd_median_pct"] = round(float(np.median(max_dd)) * 100.0, 2)
    out["dd_p90_pct"] = round(float(np.quantile(max_dd, 0.10)) * 100.0, 2)  # 10% худших траекторий
    out["n_paths"] = int(n_paths)
    return out


def corridor_width_pct(
    terminal_returns: dict[float, float],
    *,
    quantile: float = 0.95,
) -> float:
    """Нормированная ширина коридора: (p95/p50 − 1)·100% на конце горизонта."""
    if not terminal_returns:
        return 0.0
    med = float(terminal_returns.get(0.5, 0.0))
    hi = float(terminal_returns.get(quantile, med))
    try:
        return float(max(0.0, (math.exp(hi - med) - 1.0) * 100.0))
    except OverflowError:
        return 999.0
