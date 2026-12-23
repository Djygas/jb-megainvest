# -*- coding: utf-8 -*-
"""Калибровка вероятностей JB MegaInvest v6.0 MEGA.

Хранит и применяет монотонные изотонические отображения «назначенная
вероятность → фактическая частота» (sklearn IsotonicRegression), построенные
на walk-forward OOF-событиях. Файл калибровки лежит в
``%USERPROFILE%\\.jb_megainvest\\calibration\\isotonic.json``; в settings.json
хранится только версия калибровки. Если файла нет — вероятности не меняются
(калибровка не применяется), а в отчёт выводится OOF-покрытие квантилей.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

CALIBRATION_FILE = "isotonic.json"


def fit_isotonic_map(probabilities_pct: list[float] | np.ndarray, outcomes: list[int] | np.ndarray,
                     *, min_samples: int = 50) -> dict[str, Any] | None:
    """Строит изотоническую карту (в процентах) по назначенным вероятностям и исходам 0/1."""
    x = np.asarray(probabilities_pct, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < min_samples or len(np.unique(y < 0.5)) < 2:
        return None
    # Для устойчивости ограничиваем хвосты и сортируем
    x = np.clip(x, 0.0, 100.0)
    order = np.argsort(x)
    x, y = x[order], y[order]
    try:
        from sklearn.isotonic import IsotonicRegression

        iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
        fitted = iso.fit_transform(x, y)
    except Exception:
        # Простейший ручной биннинг как резерв
        bins = np.linspace(0, 100, 11)
        idx = np.clip(np.digitize(x, bins) - 1, 0, len(bins) - 2)
        fitted = np.array([y[idx == b].mean() if np.any(idx == b) else y.mean() for b in idx])
    # Прореживаем точки: границы + уникальные значения (не более ~60 точек)
    xs = x.astype(float)
    ys = (fitted * 100.0).astype(float)
    keep = np.unique(np.concatenate([[0, len(xs) - 1], np.linspace(0, len(xs) - 1, min(60, len(xs))).astype(int)]))
    return {
        "x": [round(float(v), 2) for v in xs[keep]],
        "y": [round(float(v), 2) for v in ys[keep]],
        "n": int(len(x)),
        "base_rate_pct": round(float(np.mean(y)) * 100.0, 2),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def apply_isotonic(prob_pct: float, mapping: dict[str, Any] | None) -> float:
    """Применяет кусочно-линейную изотоническую карту к вероятности в процентах."""
    if not mapping:
        return float(prob_pct)
    try:
        x = np.asarray(mapping.get("x") or [], dtype=float)
        y = np.asarray(mapping.get("y") or [], dtype=float)
        if len(x) < 2 or len(x) != len(y):
            return float(prob_pct)
        val = float(np.interp(float(prob_pct), x, y, left=float(y[0]), right=float(y[-1])))
        return float(min(99.5, max(0.5, val)))
    except Exception:
        return float(prob_pct)


def apply_scenario_calibration(probs: dict[str, Any], mapping: dict[str, Any] | None) -> dict[str, Any]:
    """Применяет карты к вероятностям сценариев, сохраняя согласованность.

    Поддерживаемые ключи карт:
      * ``prob_up`` — калибрует P(рост); если отдельной карты ``prob_down`` нет,
        то P(снижение) = 100 − P(рост), чтобы сумма оставалась 100%;
      * ``up:+10%`` / ``down:-10%`` — калибруют конкретный порог из
        ``probs_up_by_threshold`` / ``probs_down_by_threshold``; скалярные
        ``prob_up_threshold`` / ``prob_down_threshold`` синхронизируются только
        для совпадающего порога (при смене X/Y в настройках карта 10% не
        применяется к другому порогу);
      * значения клампятся: порог роста ≤ P(рост), порог снижения ≤ P(снижение).
    """
    if not mapping or not isinstance(mapping, dict):
        return probs
    out = dict(probs)
    out["probs_up_by_threshold"] = dict(out.get("probs_up_by_threshold") or {})
    out["probs_down_by_threshold"] = dict(out.get("probs_down_by_threshold") or {})
    calibrated_up = False
    if "prob_up" in mapping and "prob_up" in out:
        try:
            out["prob_up"] = round(apply_isotonic(float(out["prob_up"]), mapping["prob_up"]), 1)
            calibrated_up = True
        except (TypeError, ValueError):
            pass
    if "prob_down" in mapping and "prob_down" in out:
        try:
            out["prob_down"] = round(apply_isotonic(float(out["prob_down"]), mapping["prob_down"]), 1)
        except (TypeError, ValueError):
            pass
    elif calibrated_up:
        out["prob_down"] = round(100.0 - float(out["prob_up"]), 1)
    # Пороговые вероятности: ключи калибровки вида "up:+10%" / "down:-10%"
    for field, prefix in (("probs_up_by_threshold", "up:"), ("probs_down_by_threshold", "down:")):
        vals = out.get(field)
        if isinstance(vals, dict):
            new_vals = dict(vals)
            for thr_key, val in vals.items():
                cal_key = prefix + thr_key
                if cal_key in mapping:
                    try:
                        new_vals[thr_key] = round(apply_isotonic(float(val), mapping[cal_key]), 1)
                    except (TypeError, ValueError):
                        pass
            out[field] = new_vals
    # Синхронизация скалярных пороговых вероятностей только для совпавшего порога
    try:
        up_x = float(out.get("up_pct", 10.0))
        down_y = float(out.get("down_pct", 10.0))
        up_key = f"+{up_x:g}%"
        down_key = f"-{down_y:g}%"
        if up_key in out["probs_up_by_threshold"]:
            out["prob_up_threshold"] = out["probs_up_by_threshold"][up_key]
        if down_key in out["probs_down_by_threshold"]:
            out["prob_down_threshold"] = out["probs_down_by_threshold"][down_key]
    except (TypeError, ValueError):
        pass
    # Согласованность: вложенные вероятности не могут превышать вероятность стороны
    try:
        pu = float(out.get("prob_up", 100.0))
        pd = float(out.get("prob_down", 100.0))
        if "prob_up_threshold" in out:
            out["prob_up_threshold"] = round(min(float(out["prob_up_threshold"]), pu), 1)
        if "prob_down_threshold" in out:
            out["prob_down_threshold"] = round(min(float(out["prob_down_threshold"]), pd), 1)
        for k in list(out["probs_up_by_threshold"].keys()):
            out["probs_up_by_threshold"][k] = round(min(float(out["probs_up_by_threshold"][k]), pu), 1)
        for k in list(out["probs_down_by_threshold"].keys()):
            out["probs_down_by_threshold"][k] = round(min(float(out["probs_down_by_threshold"][k]), pd), 1)
    except (TypeError, ValueError):
        pass
    return out


def load_calibration_file(path: str | Path) -> dict[str, Any] | None:
    """Читает файл калибровки по прямому пути (или None, если файла нет/он повреждён)."""
    path = Path(path)
    try:
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        maps = data.get("maps")
        if not isinstance(maps, dict) or not maps:
            return None
        return data
    except Exception:
        return None


def load_calibration(calibration_dir: str | Path) -> dict[str, Any] | None:
    """Читает файл калибровки из папки калибровки (или None)."""
    return load_calibration_file(Path(calibration_dir) / CALIBRATION_FILE)


def save_calibration(calibration_dir: str | Path, data: dict[str, Any]) -> Path:
    calibration_dir = Path(calibration_dir)
    calibration_dir.mkdir(parents=True, exist_ok=True)
    path = calibration_dir / CALIBRATION_FILE
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def reliability_table(probabilities_pct: list[float] | np.ndarray, outcomes: list[int] | np.ndarray,
                      bins: tuple[float, ...] = (0, 35, 45, 55, 65, 75, 100)) -> list[dict[str, Any]]:
    """Таблица надёжности: бины назначенной вероятности → средняя вероятность и факт. частота."""
    x = np.asarray(probabilities_pct, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    rows: list[dict[str, Any]] = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (x >= lo) & (x < hi if hi < 100 else x <= hi)
        n = int(sel.sum())
        if n == 0:
            continue
        mean_p = float(np.mean(x[sel]))
        freq = float(np.mean(y[sel]) * 100.0)
        rows.append({
            "bin": f"{lo:g}–{hi:g}%",
            "n": n,
            "mean_predicted_pct": round(mean_p, 1),
            "actual_frequency_pct": round(freq, 1),
            "gap_pp": round(freq - mean_p, 1),
        })
    return rows
