# -*- coding: utf-8 -*-
"""AI Pack worker JB MegaInvest v6.0 MEGA.

Запускается отдельным процессом из основного приложения:
  runtime\\python.exe worker.py  < request.json  > response.json

Протокол: JSON через stdin; финальный JSON — единственная строка в stdout.
Прогресс и служебные сообщения пишутся в stderr строками «PROGRESS: ...».
Модели:
  * chronos3 — amazon/chronos-3-mini (Apache-2.0), Chronos3Pipeline;
  * kronos   — NeoQuasar/Kronos-mini + Kronos-Tokenizer-2k (MIT), вендоренный
    код в папке model/ (лицензия MIT в model/LICENSE).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback
import warnings
from pathlib import Path

# Библиотеки могут печатать в stdout — уводим весь stdout в stderr, а итоговый
# JSON пишем в сохранённый реальный stdout.
_REAL_STDOUT = sys.stdout
sys.stdout = sys.stderr
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
warnings.filterwarnings("ignore")

PACK_DIR = Path(__file__).resolve().parent
if str(PACK_DIR) not in sys.path:
    sys.path.insert(0, str(PACK_DIR))

QUANTILE_LEVELS = (0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975)
CHRONOS_REPO = os.environ.get("JB_MEGA_CHRONOS_REPO", "amazon/chronos-3-mini")
KRONOS_REPO = os.environ.get("JB_MEGA_KRONOS_REPO", "NeoQuasar/Kronos-mini")
KRONOS_TOKENIZER_REPO = os.environ.get("JB_MEGA_KRONOS_TOKENIZER", "NeoQuasar/Kronos-Tokenizer-2k")
KRONOS_LOOKBACK = 128
KRONOS_MAX_CONTEXT = 128
KRONOS_VARIANT_NOTE = (
    "Kronos-mini (4.1M, CPU-вариант); Horizons 7/14; сэмплирование траекторий"
)


class WorkerError(RuntimeError):
    pass


def progress(message: str) -> None:
    try:
        print("PROGRESS: " + str(message).replace("\n", " ")[:300], file=sys.stderr, flush=True)
    except Exception:
        pass


def emit(data: dict) -> None:
    _REAL_STDOUT.write(json.dumps(data, ensure_ascii=False) + "\n")
    _REAL_STDOUT.flush()


def _models_dir(payload: dict | None = None) -> Path:
    env = os.environ.get("JB_MEGA_MODELS_DIR")
    if env:
        return Path(env)
    if payload and payload.get("models_dir"):
        return Path(str(payload["models_dir"]))
    return Path.home() / ".jb_megainvest" / "models"


def _torch_threads() -> int:
    try:
        import torch
        n = max(1, min(4, os.cpu_count() or 2))
        torch.set_num_threads(n)
        return n
    except Exception:
        return 1


def _hf_ready(model_dir: Path, *, min_weight_bytes: int = 1_000_000) -> bool:
    try:
        if not (model_dir / "config.json").exists():
            return False
        weights = [p for p in model_dir.glob("*.safetensors") if p.stat().st_size > min_weight_bytes]
        if not weights:
            weights = [p for p in model_dir.glob("*.bin") if p.stat().st_size > min_weight_bytes]
        return bool(weights)
    except Exception:
        return False


def _ensure_hf(repo_id: str, dest: Path, label: str) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    if _hf_ready(dest):
        return dest
    progress(f"Загрузка модели {label} из Hugging Face ({repo_id})…")
    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:  # noqa: BLE001
        raise WorkerError(f"Не установлен huggingface_hub: {exc}") from exc
    try:
        snapshot_download(repo_id=repo_id, local_dir=str(dest))
    except Exception as exc:  # noqa: BLE001
        raise WorkerError(f"Не удалось скачать модель {label}: {type(exc).__name__}: {str(exc)[:160]}") from exc
    if not _hf_ready(dest):
        raise WorkerError(f"Модель {label} скачана не полностью (нет config.json/весов)")
    progress(f"Модель {label} готова")
    return dest


# --------------------------------------------------------------------------- #
# Chronos-3-mini
# --------------------------------------------------------------------------- #
def _load_chronos3(models_dir: Path):
    import torch  # noqa: F401
    _torch_threads()
    from chronos import Chronos3Pipeline

    model_dir = _ensure_hf(CHRONOS_REPO, models_dir / "chronos3", "Chronos-3-mini")
    progress("Chronos-3-mini: загрузка модели в память…")
    try:
        pipeline = Chronos3Pipeline.from_pretrained(str(model_dir), device_map="cpu")
    except Exception as exc:  # noqa: BLE001
        raise WorkerError(f"Chronos-3-mini не загрузилась: {type(exc).__name__}: {str(exc)[:160]}") from exc
    return pipeline


def _forecast_chronos3(pipeline, task: dict, calendar_days: bool = False) -> dict:
    import numpy as np
    import pandas as pd

    bars = task.get("bars") or []
    horizon = int(task.get("horizon") or 0)
    if len(bars) < 30:
        raise WorkerError("Chronos-3-mini: слишком мало баров истории (нужно ≥ 30)")
    if horizon < 1 or horizon > 180:
        raise WorkerError("Chronos-3-mini: недопустимый горизонт")
    ctx = bars[-512:]
    dates = pd.to_datetime([b["d"] for b in ctx])
    closes = np.array([float(b["c"]) for b in ctx], dtype=float)
    if not np.all(np.isfinite(closes)) or np.any(closes <= 0):
        raise WorkerError("Chronos-3-mini: некорректные цены в истории")
    last_close = float(closes[-1])
    ctx_df = pd.DataFrame({"item_id": "target", "timestamp": dates, "target": closes})
    quantiles = [float(q) for q in task.get("quantile_levels") or QUANTILE_LEVELS]
    t0 = time.time()
    out = pipeline.predict_df(
        ctx_df,
        prediction_length=horizon,
        quantile_levels=quantiles,
        id_column="item_id",
        timestamp_column="timestamp",
        target="target",
        batch_size=1,
        freq=("D" if calendar_days else "B"),
    )
    if out is None or len(out) == 0:
        raise WorkerError("Chronos-3-mini вернула пустой прогноз")
    # Ищем колонки квантилей по числовым именам
    col_map: dict[float, str] = {}
    for c in out.columns:
        try:
            val = float(str(c))
        except (TypeError, ValueError):
            continue
        for lv in quantiles:
            if abs(val - lv) < 1e-6:
                col_map[lv] = str(c)
    if 0.5 not in col_map and "predictions" in out.columns:
        col_map[0.5] = "predictions"
    last_row = out.iloc[-1]
    q_prices: dict[float, float] = {}
    as_of = None
    if "timestamp" in out.columns:
        try:
            as_of = pd.Timestamp(out["timestamp"].iloc[-1]).strftime("%Y-%m-%d")
        except Exception:
            as_of = None
    for lv in quantiles:
        col = col_map.get(lv)
        if col is None:
            raise WorkerError(f"Chronos-3-mini: в ответе нет колонки квантиля {lv}")
        price = float(last_row[col])
        if not math.isfinite(price) or price <= 0:
            raise WorkerError("Chronos-3-mini: нечисловой квантиль цены")
        q_prices[lv] = price
    # Монотонность
    ordered = sorted(q_prices.items())
    vals = np.maximum.accumulate(np.array([p for _, p in ordered], dtype=float))
    q_prices = {lv: float(p) for (lv, _), p in zip(ordered, vals)}
    q_log = {f"{lv:g}": float(math.log(p / last_close)) for lv, p in q_prices.items()}
    med_lv = 0.5 if 0.5 in q_prices else ordered[len(ordered) // 2][0]
    median_log = float(q_log.get(f"{med_lv:g}", math.log(q_prices[med_lv] / last_close)))
    return {
        "ok": True,
        "quantiles_log": q_log,
        "median_log": median_log,
        "last_close": last_close,
        "horizon": horizon,
        "as_of_horizon_end": as_of,
        "samples_used": 1,
        "elapsed": round(time.time() - t0, 2),
        "model": CHRONOS_REPO,
    }


# --------------------------------------------------------------------------- #
# Kronos-mini
# --------------------------------------------------------------------------- #
def _load_kronos(models_dir: Path):
    import torch

    _torch_threads()
    from model import Kronos, KronosPredictor, KronosTokenizer

    base = models_dir / "kronos"
    model_dir = _ensure_hf(KRONOS_REPO, base, "Kronos-mini")
    tok_dir = _ensure_hf(KRONOS_TOKENIZER_REPO, base / "tokenizer", "Kronos-Tokenizer-2k")
    progress("Kronos-mini: загрузка токенизатора и модели в память…")
    try:
        tokenizer = KronosTokenizer.from_pretrained(str(tok_dir))
        model = Kronos.from_pretrained(str(model_dir))
        model.eval()
        predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=KRONOS_MAX_CONTEXT)
    except Exception as exc:  # noqa: BLE001
        raise WorkerError(f"Kronos-mini не загрузилась: {type(exc).__name__}: {str(exc)[:200]}") from exc
    return predictor


def _future_dates(last_ts, horizon: int, calendar_days: bool):
    import pandas as pd

    start = pd.Timestamp(last_ts) + pd.Timedelta(days=1)
    if calendar_days:
        return pd.date_range(start=start, periods=horizon, freq="D")
    return pd.bdate_range(start=start, periods=horizon)


def _forecast_kronos(predictor, task: dict, *, seed: int = 42, calendar_days: bool = False) -> dict:
    import numpy as np
    import pandas as pd
    import torch

    bars = task.get("bars") or []
    horizon = int(task.get("horizon") or 0)
    if len(bars) < 40:
        raise WorkerError("Kronos: слишком мало баров истории (нужно ≥ 40)")
    if horizon < 1 or horizon > 14:
        raise WorkerError("Kronos: поддерживаются только горизонты 7 и 14 дней (CPU-лимит)")
    samples = int(task.get("samples") or 1)
    samples = max(1, min(samples, 16))
    ctx = bars[-KRONOS_LOOKBACK:]
    dates = pd.to_datetime([b["d"] for b in ctx])
    open_ = np.array([float(b["o"]) for b in ctx], dtype=float)
    high = np.array([float(b["h"]) for b in ctx], dtype=float)
    low = np.array([float(b["l"]) for b in ctx], dtype=float)
    close = np.array([float(b["c"]) for b in ctx], dtype=float)
    volume = np.array([float(b.get("v") or 0.0) for b in ctx], dtype=float)
    for arr in (open_, high, low, close, volume):
        if not np.all(np.isfinite(arr)):
            raise WorkerError("Kronos: в истории есть нечисловые значения")
    if np.any(close <= 0) or np.any(open_ <= 0) or np.any(high <= 0) or np.any(low <= 0):
        raise WorkerError("Kronos: цены должны быть положительными")
    # Согласованность OHLC и объёма
    high = np.maximum.reduce([high, open_, close])
    low = np.minimum.reduce([low, open_, close])
    volume = np.clip(volume, 0.0, None)
    last_close = float(close[-1])
    x_df = pd.DataFrame({
        "open": open_, "high": high, "low": low, "close": close,
        "volume": volume, "amount": volume * (open_ + high + low + close) / 4.0,
    })
    x_ts = pd.Series(dates)
    y_ts = _future_dates(dates[-1], horizon, calendar_days)
    t0 = time.time()
    paths: list[np.ndarray] = []
    for i in range(samples):
        torch.manual_seed(int(seed) + 1009 * i)
        out = predictor.predict(
            df=x_df, x_timestamp=x_ts, y_timestamp=pd.Series(y_ts), pred_len=horizon,
            T=1.0, top_p=0.9, sample_count=1, verbose=False,
        )
        path = np.asarray(out["close"].to_numpy(dtype=float), dtype=float)
        if path.shape[0] != horizon or not np.all(np.isfinite(path)) or np.any(path <= 0):
            raise WorkerError("Kronos вернула некорректную траекторию")
        paths.append(path)
    mat = np.vstack(paths)  # (samples, horizon)
    terminal = mat[:, -1]
    q_prices = np.quantile(terminal, list(QUANTILE_LEVELS))
    q_prices = np.maximum.accumulate(q_prices)
    q_log = {f"{lv:g}": float(math.log(max(float(p), 1e-12) / last_close)) for lv, p in zip(QUANTILE_LEVELS, q_prices)}
    med_price = float(np.median(terminal))
    median_log = float(math.log(max(med_price, 1e-12) / last_close))
    return {
        "ok": True,
        "quantiles_log": q_log,
        "median_log": median_log,
        "last_close": last_close,
        "horizon": horizon,
        "samples_used": samples,
        "elapsed": round(time.time() - t0, 2),
        "model": KRONOS_REPO,
        "note": KRONOS_VARIANT_NOTE,
    }


# --------------------------------------------------------------------------- #
# Обработка действий
# --------------------------------------------------------------------------- #
def _prepare(payload: dict) -> dict:
    models_dir = _models_dir(payload)
    engines = payload.get("engines") or ["chronos3", "kronos"]
    prepared: list[str] = []
    errors: dict[str, str] = {}
    for key in engines:
        try:
            if key == "chronos3":
                _ensure_hf(CHRONOS_REPO, models_dir / "chronos3", "Chronos-3-mini")
            elif key == "kronos":
                _ensure_hf(KRONOS_REPO, models_dir / "kronos", "Kronos-mini")
                _ensure_hf(KRONOS_TOKENIZER_REPO, models_dir / "kronos" / "tokenizer", "Kronos-Tokenizer-2k")
            else:
                errors[key] = "неизвестный движок"
                continue
            prepared.append(key)
        except Exception as exc:  # noqa: BLE001
            errors[key] = str(exc)[:200]
    return {"ok": not errors, "action": "prepare", "prepared": prepared, "errors": errors,
            "models_dir": str(models_dir)}


def _batch(payload: dict) -> dict:
    tasks = payload.get("tasks") or []
    if not isinstance(tasks, list) or not tasks:
        return {"ok": False, "error": "нет задач для расчёта"}
    models_dir = _models_dir(payload)
    calendar_days = bool(payload.get("calendar_days", False))
    seed = int(payload.get("seed", 42))
    results: list[dict] = []
    engines_loaded: dict[str, object] = {}
    load_errors: dict[str, str] = {}
    # Группируем по движкам, чтобы модель загружалась один раз
    order: list[str] = []
    for t in tasks:
        e = str(t.get("engine"))
        if e not in order:
            order.append(e)
    by_engine: dict[str, list[dict]] = {e: [] for e in order}
    for t in tasks:
        by_engine[str(t.get("engine"))].append(t)
    for engine in order:
        progresses = {"chronos3": "Chronos-3-mini", "kronos": "Kronos-mini"}.get(engine, engine)
        try:
            if engine == "chronos3":
                if engine not in engines_loaded:
                    engines_loaded[engine] = _load_chronos3(models_dir)
            elif engine == "kronos":
                if engine not in engines_loaded:
                    engines_loaded[engine] = _load_kronos(models_dir)
            else:
                load_errors[engine] = "неизвестный движок"
        except Exception as exc:  # noqa: BLE001
            load_errors[engine] = str(exc)[:240]
    for engine in order:
        group = by_engine.get(engine) or []
        if engine in load_errors:
            for t in group:
                results.append({"id": str(t.get("id")), "engine": engine, "ok": False,
                                "error": load_errors[engine]})
            continue
        obj = engines_loaded.get(engine)
        for idx, t in enumerate(group, start=1):
            try:
                progress(f"{progresses}: расчёт {idx}/{len(group)}…")
                if engine == "chronos3":
                    res = _forecast_chronos3(obj, t, calendar_days=calendar_days)
                else:
                    res = _forecast_kronos(obj, t, seed=seed + idx, calendar_days=calendar_days)
                res["id"] = str(t.get("id"))
                res["engine"] = engine
                results.append(res)
            except Exception as exc:  # noqa: BLE001
                results.append({"id": str(t.get("id")), "engine": engine, "ok": False,
                                "error": f"{type(exc).__name__}: {str(exc)[:220]}"})
    return {"ok": True, "action": "batch", "results": results}


def main() -> int:
    t0 = time.time()
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
        action = str(payload.get("action") or "batch")
        if action == "ping":
            out = {"ok": True, "action": "ping", "pack_dir": str(PACK_DIR),
                   "kronos_repo": KRONOS_REPO, "chronos_repo": CHRONOS_REPO}
        elif action == "prepare":
            out = _prepare(payload)
        elif action in ("batch", "forecast"):
            if action == "forecast":
                payload = {"tasks": [payload]}
            out = _batch(payload)
        else:
            out = {"ok": False, "error": f"неизвестное действие: {action}"}
    except Exception as exc:  # noqa: BLE001
        out = {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}",
               "trace": traceback.format_exc()[-1200:]}
    out["worker_elapsed"] = round(time.time() - t0, 2)
    emit(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
