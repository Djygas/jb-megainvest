# -*- coding: utf-8 -*-
"""Калибровка вероятностей и проверка покрытия квантильных коридоров (ТЗ v2.0, К3–К4).

Скрипт прогоняет инструменты через walk-forward OOF ансамбля (6 ML-моделей),
строит residual-quantile распределение и собирает честные expanding-события:
  * покрытие 95%-коридора (p2.5–p97.5), 90% (p05–p95), 50% (p25–p75);
  * назначенные вероятности P(рост), P(рост > +10%), P(снижение > 10%)
    против фактических исходов;
  * таблицы надёжности «назначенная вероятность → фактическая частота»;
  * изотонические карты коррекции (sklearn IsotonicRegression) и Brier score
    до/после; карты сохраняются, только если расхождение существенно (> 10 п.п.).

Примеры:
    .venv\\Scripts\\python.exe tools\\calibrate.py --tickers SBER,IMOEX,GAZP,BTC-USD
    .venv\\Scripts\\python.exe tools\\calibrate.py --horizon 30 --limit 80 --out dist_qa/calibration_h30.json
    .venv\\Scripts\\python.exe tools\\calibrate.py --horizon 30 --install   # в %USERPROFILE%\\.jb_megainvest\\calibration
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mega_invest.calibration import (  # noqa: E402
    apply_isotonic,
    fit_isotonic_map,
    reliability_table,
    save_calibration,
)
from mega_invest.data import DataService  # noqa: E402
from mega_invest.ensemble import train_ensemble  # noqa: E402
from mega_invest.indicators import build_feature_dataset, compute_indicators  # noqa: E402
from mega_invest.instruments import ALL_INSTRUMENTS, get_instrument  # noqa: E402
from mega_invest.quantiles import (  # noqa: E402
    QUANTILE_LEVELS,
    RESIDUAL_HALF_LIFE,
    _fix_crossing,
    prob_above,
    residual_quantile_forecast,
    weighted_quantile,
)
from mega_invest.storage import Storage  # noqa: E402

# (ключ, порог лог-доходности, сторона) — соответствуют ключам scenario_probabilities
EVENTS: list[tuple[str, float, str]] = [
    ("prob_up", 0.0, "up"),
    ("up:+10%", math.log(1.10), "up"),
    ("down:-10%", math.log(0.90), "down"),
]


def _events_for_instrument(resid: np.ndarray, positions: np.ndarray, days: int,
                           half_life: float = RESIDUAL_HALF_LIFE) -> dict[str, list[tuple[float, int]]]:
    """Expanding-события последних 50% OOF-остатков: (назначенная вероятность %, исход 0/1)."""
    n = len(resid)
    start = max(40, int(n * 0.5))
    out: dict[str, list[tuple[float, int]]] = {key: [] for key, _thr, _side in EVENTS}
    for k in range(start, n):
        w = np.power(0.5, np.maximum(0.0, float(positions[k]) - positions[:k]) / max(half_life, 1.0))
        q = _fix_crossing(weighted_quantile(resid[:k], w, QUANTILE_LEVELS))
        y = float(resid[k])
        for key, thr, side in EVENTS:
            if side == "up":
                p = prob_above(q, thr)
                outcome = 1 if y > thr else 0
            else:
                p = 1.0 - prob_above(q, thr)
                outcome = 1 if y <= thr else 0
            out[key].append((float(p * 100.0), int(outcome)))
    return out


def _brier(events: list[tuple[float, int]]) -> float:
    if not events:
        return float("nan")
    return float(np.mean([(p / 100.0 - y) ** 2 for p, y in events]))


def _max_gap(rows: list[dict], min_n: int = 20) -> tuple[float, int]:
    big = [abs(float(r["gap_pp"])) for r in rows if int(r["n"]) >= min_n]
    gaps10 = sum(1 for r in rows if int(r["n"]) >= min_n and abs(float(r["gap_pp"])) > 10.0)
    return (round(max(big), 1) if big else 0.0), int(gaps10)


def _coverage_summary(values: list[float]) -> dict:
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if len(arr) == 0:
        return {"n": 0}
    return {
        "n": int(len(arr)),
        "mean": round(float(arr.mean()), 2),
        "median": round(float(np.median(arr)), 2),
        "min": round(float(arr.min()), 2),
        "max": round(float(arr.max()), 2),
        "within_88_97": int(np.sum((arr >= 88.0) & (arr <= 97.0))),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Калибровка вероятностей и покрытия JB MegaInvest v6.0")
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--limit", type=int, default=80)
    ap.add_argument("--tickers", type=str, default="", help="Список тикеров через запятую (иначе все инструменты)")
    ap.add_argument("--full", action="store_true", help="Полный ансамбль (медленнее); по умолчанию fast=True")
    ap.add_argument("--out", type=str, default="", help="Путь JSON-отчёта (по умолчанию dist_qa/calibration_h<horizon>.json)")
    ap.add_argument("--install", action="store_true", help="Установить карты в каталог калибровки пользователя и settings.json")
    ap.add_argument("--asset", action="store_true", help="Записать карты в assets/calibration_isotonic.json (встроенная калибровка)")
    ap.add_argument("--data-dir", type=str, default="", help="Каталог данных/кэша (по умолчанию %%USERPROFILE%%\\.jb_megainvest)")
    args = ap.parse_args(argv)

    days = int(args.horizon)
    fast = not args.full
    out_path = Path(args.out) if args.out else (ROOT / "dist_qa" / f"calibration_h{days}.json")
    storage = Storage(args.data_dir or None)
    data_service = DataService(storage=storage)
    if args.tickers.strip():
        instruments = [get_instrument(t.strip()) for t in args.tickers.split(",") if t.strip()]
    else:
        instruments = list(ALL_INSTRUMENTS)[: max(1, int(args.limit))]
    print(f"Калибровка: горизонт {days} дн., инструментов {len(instruments)}, fast={fast}", flush=True)

    cov95: list[float] = []
    cov90: list[float] = []
    cov50: list[float] = []
    per_instrument: list[dict] = []
    failures: list[dict] = []
    train_events: dict[str, list[tuple[float, int]]] = {k: [] for k, _t, _s in EVENTS}
    eval_events: dict[str, list[tuple[float, int]]] = {k: [] for k, _t, _s in EVENTS}
    t0 = time.time()
    for i, ins in enumerate(instruments, start=1):
        ts = time.time()
        try:
            md = data_service.get(ins)
            df = md.df
            if len(df) < 260:
                raise ValueError(f"мало истории: {len(df)} баров")
            ind = compute_indicators(df)
            X, y, _cols = build_feature_dataset(ind, horizon=days)
            if len(X) < 80:
                raise ValueError(f"мало наблюдений: {len(X)}")
            ens = train_ensemble(X, y, fast=fast, embargo=days, horizon=days)
            qf = residual_quantile_forecast(ens, y.to_numpy(dtype=float), n_train=len(X))
            m = qf.oof_metrics()
            ya = y.to_numpy(dtype=float)
            oof = ens.oof_pred
            mask = np.isfinite(oof) & np.isfinite(ya)
            resid = (ya - oof)[mask]
            positions = np.where(mask)[0].astype(float)
            item = {
                "ticker": ins.ticker, "rows": int(len(df)), "n_train": int(len(X)),
                "n_resid": int(len(resid)),
                "coverage_95": m.get("coverage_95"), "coverage_90": m.get("coverage_90"),
                "coverage_50": m.get("coverage_50"), "n_oof": m.get("n_oof"),
            }
            per_instrument.append(item)
            if m.get("available"):
                cov95.append(float(m["coverage_95"]))
                cov90.append(float(m["coverage_90"]))
                cov50.append(float(m["coverage_50"]))
            if len(resid) >= 60:
                ev = _events_for_instrument(resid, positions, days)
                for key, pairs in ev.items():
                    split = int(len(pairs) * 0.6)
                    train_events[key].extend(pairs[:split])
                    eval_events[key].extend(pairs[split:])
            print(f"[{i}/{len(instruments)}] {ins.ticker}: покрытие 95%={item['coverage_95']}% 90%={item['coverage_90']}% "
                  f"(n_oof={item['n_oof']}, resid={len(resid)}, {time.time() - ts:.1f} с)", flush=True)
        except Exception as exc:  # noqa: BLE001
            failures.append({"ticker": ins.ticker, "error": f"{type(exc).__name__}: {str(exc)[:160]}"})
            print(f"[{i}/{len(instruments)}] {ins.ticker}: ОШИБКА {type(exc).__name__}: {str(exc)[:140]}", flush=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    version = f"v6.0-{stamp}-h{days}"
    report_events: dict[str, dict] = {}
    final_maps: dict[str, dict] = {}
    for key, _thr, _side in EVENTS:
        tr = train_events[key]
        ev = eval_events[key]
        all_ev = tr + ev
        mp_train = fit_isotonic_map([p for p, _ in tr], [y for _, y in tr]) if len(tr) >= 50 else None
        mp_full = fit_isotonic_map([p for p, _ in all_ev], [y for _, y in all_ev]) if len(all_ev) >= 50 else None
        if mp_full is not None:
            final_maps[key] = mp_full
        rel_before = reliability_table([p for p, _ in ev], [y for _, y in ev]) if ev else []
        if mp_train is not None and ev:
            p_after = [apply_isotonic(p, mp_train) for p, _ in ev]
            rel_after = reliability_table(p_after, [y for _, y in ev])
            brier_after = _brier(list(zip(p_after, [y for _, y in ev])))
        else:
            rel_after = rel_before
            brier_after = _brier(ev) if ev else float("nan")
        gap_b, gaps_b = _max_gap(rel_before)
        gap_a, gaps_a = _max_gap(rel_after)
        report_events[key] = {
            "n_train": len(tr), "n_eval": len(ev), "n_all": len(all_ev),
            "base_rate_eval_pct": round(float(np.mean([y for _, y in ev]) * 100.0), 2) if ev else None,
            "brier_before": round(_brier(ev), 5) if ev else None,
            "brier_after_train_map": round(brier_after, 5) if ev else None,
            "brier_skill_pct": round((1.0 - brier_after / _brier(ev)) * 100.0, 2) if ev and _brier(ev) > 0 else None,
            "max_gap_before_pp": gap_b, "max_gap_after_pp": gap_a,
            "bins_gt10_before": gaps_b, "bins_gt10_after": gaps_a,
            "reliability_before": rel_before, "reliability_after_train_map": rel_after,
            "isotonic_available": mp_full is not None,
        }

    report = {
        "version": version,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "horizon": days,
        "fast": fast,
        "half_life_bars": RESIDUAL_HALF_LIFE,
        "instruments_requested": len(instruments),
        "instruments_ok": len(per_instrument),
        "failures": failures,
        "coverage_95": _coverage_summary(cov95),
        "coverage_90": _coverage_summary(cov90),
        "coverage_50": _coverage_summary(cov50),
        "events": report_events,
        "maps": final_maps,
        "per_instrument": per_instrument,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== ИТОГ КАЛИБРОВКИ ===", flush=True)
    for name in ("coverage_95", "coverage_90", "coverage_50"):
        c = report[name]
        print(f"{name}: mean={c.get('mean')}% median={c.get('median')}% min={c.get('min')}% max={c.get('max')}% "
              f"в цели 88–97%: {c.get('within_88_97')}/{c.get('n')}", flush=True)
    for key, ev in report_events.items():
        print(f"{key}: n={ev['n_all']} Brier {ev['brier_before']} → {ev['brier_after_train_map']} "
              f"(skill {ev['brier_skill_pct']}%), max gap {ev['max_gap_before_pp']} → {ev['max_gap_after_pp']} п.п.", flush=True)
    print(f"Отчёт: {out_path}", flush=True)

    # В калибровочный файл включаем только карты, прошедшие holdout-проверку:
    # Brier не хуже более чем на 1% и максимальное расхождение в бинах не выросло
    # (и не превышает 10 п.п., если до этого было в пределах 10 п.п.).
    selected_maps: dict[str, dict] = {}
    for key, mp in final_maps.items():
        ev = report_events.get(key) or {}
        skill = ev.get("brier_skill_pct")
        gap_b = ev.get("max_gap_before_pp")
        gap_a = ev.get("max_gap_after_pp")
        if skill is not None and gap_b is not None and gap_a is not None:
            if float(skill) > -1.0 and float(gap_a) <= max(float(gap_b), 10.0):
                selected_maps[key] = mp
    report["selected_maps"] = sorted(selected_maps.keys())
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Карты, прошедшие holdout-отбор:", sorted(selected_maps.keys()) or "нет", flush=True)

    cal_payload = {
        "version": version,
        "created_at": report["created_at"],
        "horizon": days,
        "fast": fast,
        "maps": selected_maps,
        "coverage": {k: report[k] for k in ("coverage_95", "coverage_90", "coverage_50")},
        "events": {k: {kk: v[kk] for kk in ("n_all", "brier_before", "brier_after_train_map", "brier_skill_pct",
                                            "max_gap_before_pp", "max_gap_after_pp") if kk in v}
                   for k, v in report_events.items()},
        "source_report": out_path.name,
    }
    if args.install:
        save_calibration(storage.calibration_dir, cal_payload)
        storage.save_settings({"calibration_version": version})
        print(f"Калибровка установлена: {Path(storage.calibration_dir) / 'isotonic.json'} (версия {version})", flush=True)
    if args.asset:
        asset_path = ROOT / "assets" / "calibration_isotonic.json"
        asset_path.write_text(json.dumps(cal_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Встроенная калибровка сохранена: {asset_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
