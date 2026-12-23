# -*- coding: utf-8 -*-
"""ML-ансамбль из 6 моделей: walk-forward валидация с эмбарго, адаптивные веса.

Модели:
  1. Gradient Boosting (GBR) — max_features='sqrt' для скорости и разнообразия
  2. Random Forest (RF)
  3. HistGradient Boosting (HGB)
  4. Extra Trees (ET)
  5. Ridge-регрессия (L2) в пайплайне StandardScaler + стандартизация target
  6. SVR (RBF-ядро) в пайплайне StandardScaler + стандартизация target

Цель обучения — логарифмическая доходность за горизонт h (direct multi-horizon):
модель напрямую прогнозирует log(Close[t+h] / Close[t]). В walk-forward валидации
из обучающей части каждого фолда выбрасываются последние h наблюдений (эмбарго),
чтобы перекрывающиеся горизонты не создавали утечку данных.
Веса моделей обратно пропорциональны MAE на out-of-sample фолдах.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

log = logging.getLogger(__name__)

class ScaledTargetRegressor:
    """Обёртка: стандартизирует target по обучающей выборке и возвращает прогноз в исходном масштабе.

    Нужна для Ridge и SVR, чтобы штрафы/эпсилон не зависели от масштаба доходности
    (дневная ~1%, 90-дневная — десятки процентов). Поддерживает sample_weight.
    """

    def __init__(self, regressor: Any) -> None:
        self.regressor = regressor
        self.y_mean_ = 0.0
        self.y_std_ = 1.0

    def fit(self, X: Any, y: Any, sample_weight: Any | None = None) -> "ScaledTargetRegressor":
        y_arr = np.asarray(y, dtype=float)
        self.y_mean_ = float(np.mean(y_arr))
        std = float(np.std(y_arr))
        self.y_std_ = std if std > 1e-12 else 1.0
        ys = (y_arr - self.y_mean_) / self.y_std_
        if sample_weight is not None:
            if isinstance(self.regressor, Pipeline):
                self.regressor.fit(X, ys, model__sample_weight=sample_weight)
            else:
                self.regressor.fit(X, ys, sample_weight=sample_weight)
        else:
            self.regressor.fit(X, ys)
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.regressor.predict(X), dtype=float) * self.y_std_ + self.y_mean_


MODEL_LABELS: dict[str, str] = {
    "gb": "Gradient Boosting",
    "rf": "Random Forest",
    "hgb": "HistGradient Boosting",
    "et": "Extra Trees",
    "ridge": "Ridge (L2)",
    "svr": "SVR (RBF)",
}
MODEL_KEYS = ["gb", "rf", "hgb", "et", "ridge", "svr"]


@dataclass
class ModelScore:
    key: str
    label: str
    weight: float = 0.0
    mae: float = float("nan")
    dir_accuracy: float = float("nan")
    ok: bool = True
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "weight": round(float(self.weight), 6),
            "mae": None if not math.isfinite(self.mae) else round(float(self.mae), 6),
            "dir_accuracy": None if not math.isfinite(self.dir_accuracy) else round(float(self.dir_accuracy), 4),
            "ok": bool(self.ok),
            "error": self.error,
        }


def _make_models(fast: bool = False) -> dict[str, Any]:
    """Свежие экземпляры 6 моделей. fast — облегчённый режим (сравнение активов)."""
    if fast:
        gb = GradientBoostingRegressor(
            n_estimators=50, learning_rate=0.08, max_depth=2, max_features="sqrt",
            min_samples_leaf=8, subsample=0.85, random_state=42,
        )
        rf = RandomForestRegressor(n_estimators=40, max_depth=6, min_samples_leaf=4, max_features=0.5,
                                   random_state=42, n_jobs=1)
        hgb = HistGradientBoostingRegressor(max_iter=35, learning_rate=0.08, max_depth=3, min_samples_leaf=20,
                                            l2_regularization=1.0, early_stopping=False, random_state=42)
        et = ExtraTreesRegressor(n_estimators=40, max_depth=7, min_samples_leaf=3, max_features=0.7,
                                 random_state=42, n_jobs=1)
    else:
        gb = GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.06, max_depth=2, max_features="sqrt",
            min_samples_leaf=8, subsample=0.85, random_state=42,
        )
        rf = RandomForestRegressor(n_estimators=80, max_depth=7, min_samples_leaf=4, max_features=0.5,
                                   random_state=42, n_jobs=1)
        hgb = HistGradientBoostingRegressor(max_iter=65, learning_rate=0.06, max_depth=3, min_samples_leaf=20,
                                            l2_regularization=1.0, early_stopping=False, random_state=42)
        et = ExtraTreesRegressor(n_estimators=80, max_depth=9, min_samples_leaf=3, max_features=0.7,
                                 random_state=42, n_jobs=1)
    return {
        "gb": gb,
        "rf": rf,
        "hgb": hgb,
        "et": et,
        "ridge": ScaledTargetRegressor(Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=10.0))])),
        "svr": ScaledTargetRegressor(Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVR(kernel="rbf", C=0.5, epsilon=0.01, gamma="scale", cache_size=300)),
        ])),
    }


def _fit_with_weights(model: Any, X: pd.DataFrame | np.ndarray, y: np.ndarray, weights: np.ndarray) -> None:
    if isinstance(model, Pipeline):
        model.fit(X, y, model__sample_weight=weights)
    else:
        model.fit(X, y, sample_weight=weights)


def recency_weights(n: int, half_life: float = 180.0) -> np.ndarray:
    """Экспоненциально убывающие веса: свежие наблюдения важнее (half_life в барах)."""
    if n <= 0:
        return np.array([], dtype=float)
    age = np.arange(n - 1, -1, -1, dtype=float)
    w = np.power(0.5, age / max(half_life, 1.0))
    w = w / w.mean()
    return w


def _winsorize(y: np.ndarray) -> np.ndarray:
    if len(y) < 20:
        return y.copy()
    lo, hi = np.quantile(y, [0.005, 0.995])
    return np.clip(y, float(lo), float(hi))


@dataclass
class TrainedEnsemble:
    models: dict[str, Any]
    weights: dict[str, float]
    scores: list[ModelScore]
    feature_cols: list[str]
    lower: pd.Series
    upper: pd.Series
    fill: pd.Series
    n_train: int
    fast: bool = False
    horizon: int = 1
    y_clip: tuple[float, float] = (-0.25, 0.25)
    oof_pred: np.ndarray | None = None
    oof_actual: np.ndarray | None = None

    def predict_row(self, row: pd.DataFrame | pd.Series) -> tuple[float, dict[str, float]]:
        """Возвращает (взвешенный прогноз, {модель: прогноз}) для одной строки признаков."""
        if isinstance(row, pd.Series):
            frame = row[self.feature_cols].to_frame().T.astype(float)
        else:
            frame = row[self.feature_cols].astype(float).iloc[[0]]
        frame = frame.replace([np.inf, -np.inf], np.nan)
        frame = frame.clip(lower=self.lower, upper=self.upper, axis=1)
        frame = frame.fillna(self.fill)
        per_model: dict[str, float] = {}
        total = 0.0
        total_w = 0.0
        for key, model in self.models.items():
            w = self.weights.get(key, 0.0)
            if w <= 0:
                continue
            try:
                pred = float(model.predict(frame)[0])
            except Exception as exc:  # noqa: BLE001 — одна модель не должна ломать прогноз
                log.warning("Модель %s не смогла предсказать: %s", key, exc)
                continue
            if not math.isfinite(pred):
                continue
            per_model[key] = pred
            total += w * pred
            total_w += w
        if total_w <= 0:
            raise RuntimeError("Ни одна модель ансамбля не смогла построить прогноз")
        return total / total_w, per_model


def train_ensemble(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    fast: bool = False,
    embargo: int = 0,
    horizon: int = 1,
    progress: Callable[[str, int], None] | None = None,
) -> TrainedEnsemble:
    """Обучает 6 моделей: walk-forward CV с эмбарго для весов + финальный fit.

    ``embargo`` — сколько последних train-наблюдений исключать в каждом фолде
    (обычно равно горизонту h при перекрывающихся h-дневных доходностях).
    """
    if len(X) < 45:
        raise ValueError("Недостаточно данных для обучения ансамбля (нужно ≥ 45 наблюдений)")
    y_raw = np.asarray(y, dtype=float)
    y_arr = _winsorize(y_raw)
    y_clip = (float(np.min(y_arr)), float(np.max(y_arr))) if len(y_arr) else (-0.25, 0.25)
    n = len(X)
    folds = 2
    tscv = TimeSeriesSplit(n_splits=folds)
    splits = list(tscv.split(X))
    oof: dict[str, np.ndarray] = {k: np.full(n, np.nan) for k in MODEL_KEYS}
    errors: dict[str, str] = {k: "" for k in MODEL_KEYS}
    used_folds = 0

    for fold_i, (tr_idx, va_idx) in enumerate(splits, start=1):
        if progress:
            progress(f"Walk-forward валидация моделей: фолд {fold_i}/{folds}…", 20 + int(22 * (fold_i - 1) / folds))
        if embargo > 0:
            if len(tr_idx) - embargo < 30:
                continue
            tr_idx = tr_idx[:-embargo]
        if len(tr_idx) < 25 or len(va_idx) == 0:
            continue
        used_folds += 1
        models_fold = _make_models(fast=fast)
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr = y_arr[tr_idx]
        for key, model in models_fold.items():
            if errors.get(key):
                continue
            try:
                model.fit(X_tr, y_tr)
                pred = np.asarray(model.predict(X_va), dtype=float)
                oof[key][va_idx] = pred
            except Exception as exc:  # noqa: BLE001
                errors[key] = str(exc)[:200]
                log.warning("Модель %s упала на фолде %d: %s", key, fold_i, exc)

    if used_folds == 0:
        raise ValueError("Недостаточно данных для walk-forward валидации (увеличьте историю или уменьшите горизонт)")

    scores: list[ModelScore] = []
    raw_weights: dict[str, float] = {}
    for key in MODEL_KEYS:
        preds = oof[key]
        mask = np.isfinite(preds)
        ms = ModelScore(key=key, label=MODEL_LABELS[key], ok=True, error=errors.get(key, ""))
        if errors.get(key) or mask.sum() < 10:
            ms.ok = False
            ms.error = ms.error or "недостаточно валидных прогнозов"
            scores.append(ms)
            continue
        err = np.abs(preds[mask] - y_arr[mask])
        ms.mae = float(np.mean(err))
        ms.dir_accuracy = float(np.mean((preds[mask] > 0) == (y_arr[mask] > 0)))
        quality = 1.0 / max(ms.mae, 1e-7)
        if math.isfinite(ms.dir_accuracy) and ms.dir_accuracy < 0.48:
            quality *= 0.6
        raw_weights[key] = quality
        scores.append(ms)

    valid_keys = [k for k, v in raw_weights.items() if v > 0]
    if not valid_keys:
        raise RuntimeError("Все модели ансамбля завершились ошибкой на валидации")

    total_raw = sum(raw_weights[k] for k in valid_keys)
    weights = {k: raw_weights[k] / total_raw for k in valid_keys}
    if len(valid_keys) >= 3:
        floor, cap = 0.04, 0.38
        for _ in range(8):
            clamped = {k: min(cap, max(floor, w)) for k, w in weights.items()}
            s = sum(clamped.values())
            weights = {k: v / s for k, v in clamped.items()}

    # Взвешенный OOF-прогноз ансамбля — основа квантильной модели остатков (v6.0).
    # Считается по тем же walk-forward фолдам, без дополнительного обучения.
    oof_pred = np.full(n, np.nan, dtype=float)
    for i in range(n):
        num = 0.0
        den = 0.0
        for key in valid_keys:
            arr = oof.get(key)
            if arr is not None and np.isfinite(arr[i]):
                w = float(weights.get(key, 0.0))
                num += w * float(arr[i])
                den += w
        if den > 1e-12:
            oof_pred[i] = num / den

    if progress:
        progress("Обучение финального ансамбля из 6 моделей…", 44)
    final_models = _make_models(fast=fast)
    sw = recency_weights(n, half_life=180.0)
    fitted: dict[str, Any] = {}
    for key in valid_keys:
        model = final_models[key]
        try:
            _fit_with_weights(model, X, y_arr, sw)
            fitted[key] = model
        except Exception as exc:  # noqa: BLE001
            log.warning("Финальное обучение %s не удалось: %s", key, exc)
            weights[key] = 0.0
    if not fitted:
        raise RuntimeError("Не удалось обучить ни одну модель ансамбля")
    wsum = sum(weights[k] for k in fitted)
    weights = {k: weights[k] / wsum for k in fitted}
    for ms in scores:
        ms.weight = float(weights.get(ms.key, 0.0))
        if ms.key not in fitted:
            ms.ok = False
            ms.error = ms.error or "финальное обучение не удалось"
            ms.weight = 0.0

    lower = X.quantile(0.005).astype(float)
    upper = X.quantile(0.995).astype(float)
    fill = X.median().astype(float).fillna(0.0)
    return TrainedEnsemble(
        models=fitted,
        weights=weights,
        scores=scores,
        feature_cols=list(X.columns),
        lower=lower,
        upper=upper,
        fill=fill,
        n_train=n,
        fast=fast,
        horizon=horizon,
        y_clip=y_clip,
        oof_pred=oof_pred,
        oof_actual=y_arr.copy(),
    )


def train_direction_model(
    X: pd.DataFrame,
    up: pd.Series,
    *,
    embargo: int = 0,
    progress: Callable[[str, int], None] | None = None,
) -> tuple[Any | None, float, float]:
    """Классификатор направления (рост/падение) с честным holdout и эмбарго.

    Возвращает (model, вероятность_роста_на_последнем_баре, holdout_accuracy).
    """
    y = np.asarray(up, dtype=int)
    if len(X) < 60 or len(np.unique(y)) < 2:
        return None, 0.5, float("nan")

    def _clf() -> HistGradientBoostingClassifier:
        return HistGradientBoostingClassifier(
            max_iter=55, learning_rate=0.08, max_depth=3,
            min_samples_leaf=20, l2_regularization=1.0, early_stopping=False,
            random_state=42,
        )

    split = max(45, int(len(X) * 0.8))
    split = min(split, len(X) - 10)
    acc = float("nan")
    try:
        if progress:
            progress("Оценка направления движения (классификатор)…", 50)
        val_start = split
        train_end = split - max(0, embargo)
        if train_end >= 30 and len(np.unique(y[:train_end])) == 2 and len(np.unique(y[val_start:])) >= 1:
            clf_val = _clf()
            w_val = recency_weights(train_end, half_life=180.0)
            clf_val.fit(X.iloc[:train_end], y[:train_end], sample_weight=w_val)
            pred_val = clf_val.predict(X.iloc[val_start:])
            acc = float(np.mean(pred_val == y[val_start:]))
        clf = _clf()
        clf.fit(X, y, sample_weight=recency_weights(len(X), half_life=180.0))
        proba = clf.predict_proba(X.iloc[[-1]])[0]
        classes = list(clf.classes_)
        prob_up = float(proba[classes.index(1)]) if 1 in classes else 0.0
        return clf, prob_up, acc
    except Exception as exc:  # noqa: BLE001
        log.warning("Классификатор направления не обучен: %s", exc)
        return None, 0.5, acc
