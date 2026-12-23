# -*- coding: utf-8 -*-
"""Опциональные AI-движки JB MegaInvest v6.0 MEGA (AI Pack).

Основное приложение не содержит PyTorch и весов foundation-моделей. AI Pack —
отдельный скачиваемый архив (~200–400 МБ) с переносимым Python-рантаймом,
CPU-сборкой PyTorch, библиотекой chronos-forecasting и вендоренным кодом
Kronos (MIT). Веса моделей (Chronos-3-mini ~93 МБ, Kronos-small ~115 МБ)
докачиваются в ``%USERPROFILE%\\.jb_megainvest\\models`` при первом
использовании (с прогрессом в интерфейсе).

Движки:
  * chronos3 — amazon/chronos-3-mini (Apache-2.0): encoder-only, 103 квантиля,
    zero-shot, прямой прогноз на горизонт;
  * kronos   — NeoQuasar/Kronos-small + Kronos-Tokenizer-base (MIT): финансовая
    foundation-модель по K-line (OHLCV), авторегрессионный сэмплинг траекторий.

Каждый движок проходит предварительный OOS-гейт на 2–3 исторических окнах
(те же горизонты, что и текущий прогноз). В ансамбль (центр и форму
распределения) движок попадает только если его медианный прогноз лучше
наивного нулевого прогноза по MAE не менее чем на 5% и направление ≥ 50%.
Иначе его вес равен 0, а результат показывается как «мнение движка».
Суммарный вес AI-движков ограничен 30% (15% для горизонтов 60/90 дней).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

AI_PACK_VERSION = "6.0.0"
AI_PACK_ZIP_NAME = f"JBMegaInvest-AIPack-{AI_PACK_VERSION}.zip"
AI_PACK_URL = (
    f"https://github.com/Djygas/jb-megainvest/releases/download/v{AI_PACK_VERSION}/{AI_PACK_ZIP_NAME}"
)
# SHA-256 архива AI Pack (6.0.0); пустая строка — не проверять
AI_PACK_SHA256 = "52c1638cc5d75b02f2c0eea8e1564909412129dea10e2008f231aa35201bf50c"
AI_PACK_MANIFEST = "pack.json"
DEFAULT_TIMEOUT = 60.0
AI_MAX_TOTAL_WEIGHT = 0.30
AI_MAX_LONG_HORIZON_WEIGHT = 0.15
AI_MIN_SKILL = 0.05
AI_MIN_DIR_ACC = 50.0

ENGINE_ORDER: tuple[str, ...] = ("chronos3", "kronos")
ENGINE_SPECS: dict[str, dict[str, Any]] = {
    "chronos3": {
        "label": "Chronos-3-mini",
        "full_label": "Chronos-3-mini (Amazon, Apache-2.0)",
        "repo": "amazon/chronos-3-mini",
        "license": "Apache-2.0",
        "weights_mb": 93,
        "horizons": (7, 14, 30, 60, 90),
        "is_quantile": True,
        "note": "zero-shot, encoder-only, 103 квантиля; один прямой прогноз на горизонт",
    },
    "kronos": {
        "label": "Kronos-mini",
        "full_label": "Kronos-mini (NeoQuasar, MIT)",
        "repo": "NeoQuasar/Kronos-mini",
        "tokenizer_repo": "NeoQuasar/Kronos-Tokenizer-2k",
        "license": "MIT",
        "weights_mb": 33,
        "horizons": (7, 14),
        "is_quantile": False,
        "note": "финансовая K-line foundation-модель (4.1M, CPU-вариант); на 2 vCPU ~12 с на 7 дн. и ~22 с на 14 дн. при 8 сэмплах; горизонты 30+ отключены",
    },
}


class AIEngineError(RuntimeError):
    """Ошибка AI Pack / AI-движка (без секретов)."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_extract_zip(zip_path: Path, target_dir: Path) -> None:
    """Безопасная распаковка ZIP: запрет абсолютных путей, '..' и выхода за target_dir."""
    target_dir.mkdir(parents=True, exist_ok=True)
    root = target_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            name = info.filename
            if not name or name.endswith("/"):
                continue
            norm = name.replace("\\", "/")
            if norm.startswith("/") or (len(norm) > 1 and norm[1] == ":") or ".." in norm.split("/"):
                raise AIEngineError(f"Небезопасный путь в архиве AI Pack: {name[:80]}")
            dest = (root / norm).resolve()
            try:
                dest.relative_to(root)
            except ValueError as exc:
                raise AIEngineError(f"Небезопасный путь в архиве AI Pack: {name[:80]}") from exc
            dest.parent.mkdir(parents=True, exist_ok=True)
            if info.file_size > 2 * 1024 * 1024 * 1024:
                raise AIEngineError("Слишком большой файл в архиве AI Pack")
            with zf.open(info, "r") as src, open(dest, "wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)


class AIPackManager:
    """Управление AI Pack: статус, скачивание, установка, удаление, модели."""

    def __init__(self, storage: Any, *, pack_url: str | None = None,
                 expected_sha256: str | None = None, pack_dir: str | Path | None = None) -> None:
        self.storage = storage
        env_dir = os.environ.get("JB_MEGA_AI_PACK_DIR")
        if pack_dir is not None:
            self.pack_dir = Path(pack_dir)
        elif env_dir:
            self.pack_dir = Path(env_dir)
        else:
            self.pack_dir = Path(storage.root) / "ai_pack"
        self.pack_url = pack_url or os.environ.get("JB_MEGA_AI_PACK_URL") or AI_PACK_URL
        self.expected_sha256 = (
            expected_sha256 if expected_sha256 is not None
            else os.environ.get("JB_MEGA_AI_PACK_SHA256", AI_PACK_SHA256)
        )
        env_models = os.environ.get("JB_MEGA_MODELS_DIR")
        self.models_dir = Path(env_models) if env_models else Path(storage.models_dir)

    @property
    def python_exe(self) -> Path:
        return self.pack_dir / "runtime" / "python.exe"

    @property
    def worker_script(self) -> Path:
        return self.pack_dir / "worker.py"

    @property
    def manifest_path(self) -> Path:
        return self.pack_dir / AI_PACK_MANIFEST

    def manifest(self) -> dict[str, Any]:
        try:
            if self.manifest_path.exists():
                data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                return data if isinstance(data, dict) else {}
        except Exception:
            pass
        return {}

    def is_installed(self) -> bool:
        return bool(self.python_exe.exists() and self.worker_script.exists() and self.manifest_path.exists())

    def status(self) -> dict[str, Any]:
        installed = self.is_installed()
        info = self.manifest() if installed else {}
        models = self.models_status()
        return {
            "installed": installed,
            "version": info.get("version", ""),
            "pack_dir": str(self.pack_dir),
            "models_dir": str(self.models_dir),
            "url": self.pack_url,
            "size_note": "AI Pack ≈ 200–400 МБ; веса моделей Chronos-3-mini 93 МБ и Kronos-small 115 МБ докачиваются отдельно",
            "models": models,
            "models_ready": all(v.get("ready") for v in models.values()) if models else False,
        }

    def models_status(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for key, spec in ENGINE_SPECS.items():
            d = self.models_dir / key
            ready = False
            size_mb = 0.0
            try:
                if d.exists():
                    files = [p for p in d.rglob("*") if p.is_file()]
                    size_mb = sum(p.stat().st_size for p in files) / 1e6
                    has_cfg = any(p.name == "config.json" for p in files)
                    has_weights = any(p.suffix.lower() in (".safetensors", ".bin", ".pt", ".pth") and p.stat().st_size > 1_000_000 for p in files)
                    if key == "chronos3":
                        ready = has_cfg and any(p.suffix == ".safetensors" and p.stat().st_size > 10_000_000 for p in files)
                    else:
                        # Kronos: веса модели + токенизатора (в подпапке tokenizer или отдельными файлами)
                        tokenizer_dir = d / "tokenizer"
                        has_tok = False
                        if tokenizer_dir.exists():
                            has_tok = any(p.name == "config.json" for p in tokenizer_dir.rglob("*")) and any(
                                p.suffix == ".safetensors" and p.stat().st_size > 1_000_000 for p in tokenizer_dir.rglob("*")
                            )
                        ready = has_cfg and has_weights and (has_tok or len([p for p in d.rglob("*.safetensors") if p.stat().st_size > 1_000_000]) >= 2)
            except Exception:
                ready = False
            out[key] = {"ready": ready, "size_mb": round(size_mb, 1), "path": str(d)}
        return out

    def install_from_zip(self, zip_path: str | Path, *, progress: Callable[[str], None] | None = None) -> dict[str, Any]:
        """Распаковывает AI Pack из ZIP в ``pack_dir`` (безопасно, с заменой старой версии)."""
        zip_path = Path(zip_path)
        if not zip_path.exists():
            raise AIEngineError("Архив AI Pack не найден")
        parent = self.pack_dir.parent
        parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = parent / f"ai_pack_extract_{os.getpid()}_{int(time.time())}"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        try:
            if progress:
                progress("Распаковка AI Pack…")
            _safe_extract_zip(zip_path, tmp_dir)
            # Допускаем как корень архива с worker.py, так и вложенную папку
            root = tmp_dir
            if not (root / "worker.py").exists():
                candidates = [p.parent for p in tmp_dir.rglob("worker.py")]
                if candidates:
                    root = candidates[0]
            if not (root / "worker.py").exists() or not (root / AI_PACK_MANIFEST).exists():
                raise AIEngineError("Архив AI Pack повреждён: нет worker.py или pack.json")
            manifest = json.loads((root / AI_PACK_MANIFEST).read_text(encoding="utf-8"))
            if not isinstance(manifest, dict):
                raise AIEngineError("Некорректный pack.json в AI Pack")
            if self.pack_dir.exists():
                shutil.rmtree(self.pack_dir, ignore_errors=True)
            root.rename(self.pack_dir)
            return manifest
        finally:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)

    def download_and_install(self, *, progress: Callable[[str, float | None], None] | None = None,
                             timeout: float = 120.0) -> dict[str, Any]:
        """Скачивает ZIP AI Pack, проверяет SHA-256 (если задан) и устанавливает."""
        import requests

        url = self.pack_url
        if not url:
            raise AIEngineError("Не задан URL AI Pack")
        tmp_dir = Path(tempfile.mkdtemp(prefix="jbmega_aipack_"))
        zip_path = tmp_dir / AI_PACK_ZIP_NAME
        try:
            with requests.get(url, stream=True, timeout=(15.0, timeout)) as resp:
                if resp.status_code >= 400:
                    raise AIEngineError(f"Не удалось скачать AI Pack: HTTP {resp.status_code}")
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                last_report = 0.0
                with open(zip_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 256):
                        if not chunk:
                            continue
                        f.write(chunk)
                        done += len(chunk)
                        now = time.time()
                        if progress and (now - last_report > 0.5 or (total and done >= total)):
                            last_report = now
                            pct = (done / total * 100.0) if total else None
                            progress(f"Скачивание AI Pack: {done / 1e6:.1f} МБ" + (f" / {total / 1e6:.1f} МБ ({pct:.0f}%)" if total else ""), pct)
            if self.expected_sha256:
                if progress:
                    progress("Проверка SHA-256 архива AI Pack…", None)
                actual = _sha256_file(zip_path)
                if actual.lower() != str(self.expected_sha256).strip().lower():
                    raise AIEngineError("SHA-256 AI Pack не совпадает — установка отменена")
            if progress:
                progress("Установка AI Pack…", None)

            def _unzip_progress(msg: str) -> None:
                if progress:
                    progress(msg, None)

            return self.install_from_zip(zip_path, progress=_unzip_progress)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def remove(self) -> None:
        if self.pack_dir.exists():
            shutil.rmtree(self.pack_dir, ignore_errors=True)


@dataclass
class _Task:
    id: str
    engine: str
    df: pd.DataFrame
    horizon: int
    samples: int
    actual_log: float | None = None
    origin_idx: int | None = None


class AIEngineService:
    """Вызов AI-движков через subprocess-воркер, OOS-гейт и кэширование."""

    def __init__(self, storage: Any, *, pack: AIPackManager | None = None,
                 timeout: float = DEFAULT_TIMEOUT, context_bars: int = 512) -> None:
        self.storage = storage
        self.pack = pack or AIPackManager(storage)
        self.timeout = float(timeout)
        self.context_bars = int(context_bars)
        self._progress_lock = threading.Lock()

    # ---- конфигурация ---------------------------------------------------- #
    def available(self) -> bool:
        return self.pack.is_installed()

    def enabled_engine_keys(self, settings: dict[str, Any] | None = None) -> list[str]:
        if not self.available():
            return []
        try:
            s = settings if settings is not None else self.storage.load_settings()
        except Exception:
            s = {}
        if not bool(s.get("ai_engines_enabled", True)):
            return []
        keys: list[str] = []
        for key in ENGINE_ORDER:
            flag = s.get(f"ai_engine_{key}", True)
            if bool(flag):
                keys.append(key)
        return keys

    def info(self) -> dict[str, Any]:
        st = self.pack.status()
        st["engines"] = [
            {
                "key": key,
                "label": spec["label"],
                "full_label": spec["full_label"],
                "repo": spec["repo"],
                "license": spec["license"],
                "weights_mb": spec["weights_mb"],
                "note": spec["note"],
                "ready": bool(st.get("models", {}).get(key, {}).get("ready")),
                "horizons": list(spec["horizons"]),
            }
            for key, spec in ENGINE_SPECS.items()
        ]
        return st

    # ---- запуск воркера -------------------------------------------------- #
    def _worker_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env.update({
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUNBUFFERED": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
            "TRANSFORMERS_NO_ADVISORY_WARNINGS": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "JB_MEGA_AI_PACK_DIR": str(self.pack.pack_dir),
            "JB_MEGA_MODELS_DIR": str(self.models_dir),
        })
        return env

    @property
    def models_dir(self) -> Path:
        env = os.environ.get("JB_MEGA_MODELS_DIR")
        return Path(env) if env else Path(self.storage.models_dir)

    def _run_worker(self, payload: dict[str, Any], *, on_line: Callable[[str], None] | None = None,
                    timeout: float | None = None) -> dict[str, Any]:
        """Запускает воркер, передаёт JSON через stdin и читает прогресс из stderr."""
        if not self.pack.is_installed():
            raise AIEngineError("AI Pack не установлен")
        cmd = [str(self.pack.python_exe), str(self.pack.worker_script)]
        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        env = self._worker_env()
        env["JB_MEGA_MODELS_DIR"] = str(self.models_dir)
        proc = subprocess.Popen(
            cmd,
            cwd=str(self.pack.pack_dir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            creationflags=creationflags,
        )
        def _feed() -> None:
            try:
                assert proc.stdin is not None
                proc.stdin.write(json.dumps(payload, ensure_ascii=False))
                proc.stdin.close()
            except Exception:
                pass

        def _read_err() -> None:
            try:
                assert proc.stderr is not None
                for line in proc.stderr:
                    line = line.strip()
                    if not line or on_line is None:
                        continue
                    if line.startswith("PROGRESS:"):
                        text = line[len("PROGRESS:"):].strip()
                        with self._progress_lock:
                            try:
                                on_line(text)
                            except Exception:
                                pass
                    # прочие сообщения библиотек не показываем в UI (только в лог)
                    elif "Error" in line or "Traceback" in line:
                        log.warning("AI worker: %s", line[:300])
            except Exception:
                pass

        feeder = threading.Thread(target=_feed, daemon=True)
        reader = threading.Thread(target=_read_err, daemon=True)
        feeder.start()
        reader.start()
        out_text = ""
        limit = float(timeout or self.timeout)
        timed_out = threading.Event()

        def _kill() -> None:
            timed_out.set()
            try:
                proc.kill()
            except Exception:
                pass

        watchdog = threading.Timer(limit, _kill)
        watchdog.daemon = True
        watchdog.start()
        try:
            assert proc.stdout is not None
            out_text = proc.stdout.read()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                _kill()
        finally:
            watchdog.cancel()
            feeder.join(timeout=2)
            reader.join(timeout=2)
        if timed_out.is_set():
            raise AIEngineError(f"AI-движок превысил таймаут {int(limit)} с — использован резервный расчёт")
        code = proc.returncode
        text = (out_text or "").strip()
        data: dict[str, Any] | None = None
        if text:
            for line in reversed(text.splitlines()):
                line = line.strip()
                if line.startswith("{"):
                    try:
                        data = json.loads(line)
                        break
                    except json.JSONDecodeError:
                        continue
        if data is None:
            err = f"AI worker завершился с кодом {code} и не вернул JSON"
            raise AIEngineError(err)
        if code != 0 and not data.get("ok"):
            raise AIEngineError(str(data.get("error") or f"AI worker: код {code}")[:300])
        return data

    # ---- подготовка моделей --------------------------------------------- #
    def prepare_models(self, engines: list[str] | None = None, *,
                       on_line: Callable[[str], None] | None = None, timeout: float = 600.0) -> dict[str, Any]:
        keys = list(engines or ENGINE_ORDER)
        payload = {"action": "prepare", "engines": keys, "models_dir": str(self.models_dir)}
        return self._run_worker(payload, on_line=on_line, timeout=timeout)

    def remove_models(self, engines: list[str] | None = None) -> None:
        for key in (engines or list(ENGINE_SPECS.keys())):
            d = self.models_dir / key
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)

    # ---- сериализация баров ---------------------------------------------- #
    @staticmethod
    def _bars(df: pd.DataFrame, limit: int = 512) -> list[dict[str, Any]]:
        tail = df.tail(limit)
        bars: list[dict[str, Any]] = []
        for idx, row in tail.iterrows():
            try:
                date_val = pd.Timestamp(idx).strftime("%Y-%m-%d")
            except Exception:
                date_val = str(idx)[:10]
            bars.append({
                "d": date_val,
                "o": round(float(row.get("Open", row["Close"])), 8),
                "h": round(float(row.get("High", row["Close"])), 8),
                "l": round(float(row.get("Low", row["Close"])), 8),
                "c": round(float(row["Close"]), 8),
                "v": round(float(row.get("Volume", 0.0) or 0.0), 4),
            })
        return bars

    # ---- основной сценарий ------------------------------------------------ #
    def _validation_origins(self, df: pd.DataFrame, days: int) -> list[int]:
        n = len(df)
        max_origins = 3 if days <= 14 else 2
        origins: list[int] = []
        for j in range(1, max_origins + 1):
            t_idx = n - 1 - j * days
            if t_idx >= 120 and t_idx + days <= n - 1:
                origins.append(t_idx)
        return origins

    @staticmethod
    def _cache_token(ticker: str, days: int, df: pd.DataFrame, samples: int) -> str:
        try:
            last = pd.Timestamp(df.index[-1]).strftime("%Y-%m-%d")
        except Exception:
            last = str(df.index[-1])[:10]
        return f"{AI_PACK_VERSION}|{ticker}|{days}|{last}|{len(df)}|{samples}"

    def forecast(self, engine_keys: list[str], df: pd.DataFrame, days: int, ticker: str, *,
                 validation: bool = True, samples: int = 24, force_refresh: bool = False,
                 force_validation: bool = False, calendar_days: bool = False,
                 on_line: Callable[[str], None] | None = None,
                 timeout: float | None = None) -> list[dict[str, Any]]:
        """Возвращает список результатов по движкам (с весами после OOS-гейта).

        Никогда не выбрасывает исключение наружу: ошибки движков отражаются в
        полях ``ok=False`` и ``error``, чтобы прогноз строился без них.
        """
        keys = [k for k in engine_keys if k in ENGINE_SPECS]
        if not keys or not self.available():
            return []
        token = self._cache_token(ticker, int(days), df, int(samples))
        tasks: list[_Task] = []
        results: dict[str, dict[str, Any]] = {}
        validations: dict[str, dict[str, Any]] = {}
        final_cache: dict[str, dict[str, Any]] = {}
        pending_final: set[str] = set()

        def _cache_get(key: str) -> Any:
            try:
                return self.storage.cache_get(key)
            except Exception:
                return None

        def _cache_set(key: str, value: Any) -> None:
            try:
                self.storage.cache_set(key, value)
            except Exception:
                pass

        for key in keys:
            spec = ENGINE_SPECS[key]
            if int(days) not in spec["horizons"]:
                results[key] = {"ok": False, "engine": key, "error": f"горизонт {days} дн. не поддерживается"}
                continue
            # финальный прогноз
            ck = f"ai_forecast:{token}|{key}|{spec['repo']}"
            cached = None if force_refresh else _cache_get(ck)
            if isinstance(cached, dict) and cached.get("ok") and isinstance(cached.get("quantiles_log"), dict):
                results[key] = dict(cached)
                final_cache[key] = cached
            else:
                pending_final.add(key)
                tasks.append(_Task(id=f"final|{key}", engine=key, df=df, horizon=int(days),
                                   samples=max(1, min(int(samples), 8)) if key == "kronos" else 1))
            # валидация
            if validation:
                vk = f"ai_validation:{token}|{key}|{spec['repo']}"
                vc = None if force_validation else _cache_get(vk)
                if isinstance(vc, dict) and vc.get("origins"):
                    validations[key] = vc
                else:
                    origins = self._validation_origins(df, int(days))
                    if len(origins) >= 2:
                        v_tasks: list[_Task] = []
                        for j, t_idx in enumerate(origins):
                            actual_log = float(np.log(float(df["Close"].iloc[t_idx + days]) / float(df["Close"].iloc[t_idx])))
                            v_tasks.append(_Task(
                                id=f"val|{key}|{j}", engine=key, df=df.iloc[: t_idx + 1].copy(),
                                horizon=int(days), samples=2 if key == "kronos" else 1,
                                actual_log=actual_log, origin_idx=t_idx,
                            ))
                        tasks.extend(v_tasks)
                        # временная запись для последующей сборки метрик
                        validations[key] = {"_pending": True, "origins": origins}
                    else:
                        validations[key] = {"origins": [], "error": "недостаточно истории для OOS-валидации",
                                            "passed": False, "weight": 0.0}

        # Запуск всех недостающих задач одним пакетом (модели загружаются один раз)
        if tasks:
            payload = {
                "action": "batch",
                "models_dir": str(self.models_dir),
                "calendar_days": bool(calendar_days),
                "tasks": [
                    {
                        "id": t.id, "engine": t.engine, "horizon": int(t.horizon), "samples": int(t.samples),
                        "bars": self._bars(t.df, self.context_bars),
                    }
                    for t in tasks
                ],
            }
            task_timeout = timeout or max(self.timeout, 25.0 * len(tasks) + 25.0)
            if timeout is None:
                # Первый запуск может включать загрузку весов моделей с Hugging Face — даём запас времени
                try:
                    missing_models = any(
                        not bool((self.pack.models_status().get(k) or {}).get("ready"))
                        for k in keys if k in ENGINE_SPECS
                    )
                except Exception:
                    missing_models = False
                if missing_models:
                    task_timeout += 360.0
            batch_error = ""
            batch_results: dict[str, dict[str, Any]] = {}
            try:
                resp = self._run_worker(payload, on_line=on_line, timeout=task_timeout)
                for item in resp.get("results") or []:
                    if isinstance(item, dict) and item.get("id"):
                        batch_results[str(item["id"])] = item
            except Exception as exc:  # noqa: BLE001
                batch_error = str(exc)[:240]
                log.warning("AI-движки: пакетный расчёт не выполнен: %s", batch_error)
            # разбор результатов
            for t in tasks:
                item = batch_results.get(t.id) or {"ok": False, "error": batch_error or "нет ответа движка"}
                if not item.get("ok"):
                    err = str(item.get("error") or batch_error or "неизвестная ошибка")[:240]
                    mapped = {"ok": False, "engine": t.engine, "error": err}
                else:
                    mapped = dict(item)
                    mapped["ok"] = True
                if t.id.startswith("final|"):
                    key = t.id.split("|", 1)[1]
                    if mapped.get("ok"):
                        ck = f"ai_forecast:{token}|{key}|{ENGINE_SPECS[key]['repo']}"
                        _cache_set(ck, mapped)
                        final_cache[key] = mapped
                    results[key] = mapped
                else:
                    _, key, j_str = t.id.split("|", 2)
                    validation = validations.setdefault(key, {"origins": []})
                    validation.setdefault("_raw", {})[str(t.origin_idx)] = {
                        "ok": bool(mapped.get("ok")),
                        "median_log": mapped.get("median_log"),
                        "actual_log": t.actual_log,
                        "error": mapped.get("error", ""),
                    }
        # Сборка валидации и гейта
        for key in keys:
            spec = ENGINE_SPECS[key]
            v = validations.get(key) or {}
            if v.get("_pending") or "_raw" in v:
                raw = v.get("_raw") or {}
                pairs = []
                for item in raw.values():
                    if item.get("ok") and item.get("median_log") is not None and item.get("actual_log") is not None:
                        try:
                            pairs.append((float(item["median_log"]), float(item["actual_log"])))
                        except (TypeError, ValueError):
                            pass
                origins = v.get("origins") or []
                if len(pairs) >= 2:
                    errs = [abs(p - a) for p, a in pairs]
                    mae = float(np.mean(errs))
                    zero_mae = float(np.mean([abs(a) for _p, a in pairs]))
                    dir_acc = float(np.mean([(p > 0) == (a > 0) for p, a in pairs]) * 100.0)
                    skill = float(1.0 - mae / zero_mae) if zero_mae > 1e-12 else 0.0
                    weight_cap = AI_MAX_LONG_HORIZON_WEIGHT if int(days) > 30 else 0.20
                    passed = bool(skill > AI_MIN_SKILL and dir_acc >= AI_MIN_DIR_ACC and mae < zero_mae)
                    weight = float(np.clip(0.5 * skill, 0.05, weight_cap)) if passed else 0.0
                    v_new = {
                        "origins": origins, "n_origins": len(pairs), "mae": mae, "zero_mae": zero_mae,
                        "skill": skill, "dir_accuracy": dir_acc, "passed": passed, "weight": weight,
                        "weight_cap": weight_cap, "min_skill": AI_MIN_SKILL, "min_dir_acc": AI_MIN_DIR_ACC,
                        "pairs": [{"pred_log": round(p, 6), "actual_log": round(a, 6)} for p, a in pairs],
                        "note": (
                            f"OOS-гейт пройден: MAE {mae:.4f} против наивного {zero_mae:.4f} "
                            f"(skill {skill * 100:+.1f}%), направление {dir_acc:.0f}%"
                            if passed else
                            f"OOS-гейт не пройден: MAE {mae:.4f} против наивного {zero_mae:.4f} "
                            f"(skill {skill * 100:+.1f}%), направление {dir_acc:.0f}% — вес 0"
                        ),
                    }
                else:
                    v_new = {"origins": origins, "n_origins": len(pairs), "passed": False, "weight": 0.0,
                             "mae": None, "zero_mae": None, "skill": None, "dir_accuracy": None,
                             "weight_cap": AI_MAX_LONG_HORIZON_WEIGHT if int(days) > 30 else 0.20,
                             "note": "недостаточно валидных OOS-окон для гейта — вес 0"}
                # Кэшируем только состоявшуюся валидацию (≥2 пары); транзиентный
                # таймаут/сбой сети не должен «замораживать» вес движка на весь день.
                if pairs and not v_new.get("error"):
                    vk = f"ai_validation:{token}|{key}|{spec['repo']}"
                    _cache_set(vk, v_new)
                validations[key] = v_new
            elif not v:
                validations[key] = {"origins": [], "passed": False, "weight": 0.0,
                                    "note": "валидация отключена — вес 0"}

        # Нормализация суммарного веса AI ≤ 30% (15% для 60/90)
        raw_weights: dict[str, float] = {}
        for key in keys:
            res = results.get(key) or {}
            if res.get("ok") and validations.get(key, {}).get("passed"):
                raw_weights[key] = float(validations[key].get("weight") or 0.0)
        cap_total = AI_MAX_LONG_HORIZON_WEIGHT if int(days) > 30 else AI_MAX_TOTAL_WEIGHT
        total_w = sum(raw_weights.values())
        norm_weights: dict[str, float] = {}
        if total_w > cap_total and total_w > 0:
            for k, w in raw_weights.items():
                norm_weights[k] = w * cap_total / total_w
        else:
            norm_weights = dict(raw_weights)

        out: list[dict[str, Any]] = []
        for key in ENGINE_ORDER:
            if key not in keys:
                continue
            spec = ENGINE_SPECS[key]
            res = results.get(key) or {"ok": False, "error": "движок не запускался"}
            val = validations.get(key) or {}
            ok = bool(res.get("ok"))
            weight = float(norm_weights.get(key, 0.0)) if ok else 0.0
            quantiles: dict[float, float] = {}
            if ok:
                raw_q = res.get("quantiles_log") or {}
                try:
                    for k_str, v in raw_q.items():
                        quantiles[float(k_str)] = float(v)
                except (TypeError, ValueError):
                    quantiles = {}
            entry: dict[str, Any] = {
                "key": key,
                "label": spec["full_label"],
                "short_label": spec["label"],
                "repo": spec["repo"],
                "license": spec["license"],
                "external": True,
                "ok": ok and bool(quantiles),
                "quantiles": quantiles,
                "median_log": float(res.get("median_log")) if ok and res.get("median_log") is not None else None,
                "weight": weight,
                "mae": val.get("mae"),
                "zero_mae": val.get("zero_mae"),
                "skill": val.get("skill"),
                "dir_accuracy": (None if val.get("dir_accuracy") is None else float(val["dir_accuracy"]) / 100.0),
                "validation": val,
                "validation_origins": int(val.get("n_origins") or 0),
                "passed_gate": bool(val.get("passed")),
                "cached": bool(res.get("cached", False)) or (key in final_cache and not force_refresh and not pending_final),
                "elapsed": res.get("elapsed"),
                "error": str(res.get("error") or ""),
                "note": (
                    val.get("note") if val else ("OOS-валидация не проводилась" if ok else str(res.get("error") or ""))
                ),
            }
            if not entry["ok"] and not entry["error"]:
                entry["error"] = "движок вернул пустые квантили"
            out.append(entry)
        return out
