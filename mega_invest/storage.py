# -*- coding: utf-8 -*-
"""Локальное хранилище JB MegaInvest: настройки, история, кэш, отчёты, логи.

Данные пользователя хранятся в ``%USERPROFILE%\\.jb_megainvest`` (можно переопределить
переменной окружения ``JB_MEGA_DATA_DIR``). В Program Files ничего не пишется.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

DEFAULT_SETTINGS: dict[str, Any] = {
    "last_ticker": "IMOEX",
    "days": 30,
    "compare_category": "",
    "load_news": True,
    # v6.0 MEGA: сценарии и вероятности
    "scenario_up_pct": 10.0,
    "scenario_down_pct": 10.0,
    "quantile_engine": "residual",  # residual (по умолчанию) | lightgbm (экспериментально)
    # v6.0 MEGA: опциональные AI-движки (AI Pack скачивается отдельно)
    "ai_engines_enabled": True,
    "ai_engine_chronos3": True,
    "ai_engine_kronos": True,
    "ai_samples": 24,
    # v6.0 MEGA: опциональный LLM-слой (ключ — только в Credential Manager)
    "llm_enabled": False,
    "llm_base_url": "",
    "llm_model": "",
    "llm_credential_name": "jb_megainvest_llm_api_key",
    "calibration_version": "",
}


def default_data_dir() -> Path:
    env = os.environ.get("JB_MEGA_DATA_DIR")
    if env:
        return Path(env)
    base = os.environ.get("USERPROFILE") or str(Path.home())
    return Path(base) / ".jb_megainvest"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    for attempt in range(6):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.08 * (attempt + 1))


class Storage:
    """Потокобезопасное локальное хранилище."""

    HISTORY_LIMIT = 120

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root) if root else default_data_dir()
        self.cache_dir = self.root / "cache"
        self.reports_dir = self.root / "reports"
        self.logs_dir = self.root / "logs"
        self.models_dir = self.root / "models"
        self.calibration_dir = self.root / "calibration"
        for d in (self.root, self.cache_dir, self.reports_dir, self.logs_dir,
                  self.models_dir, self.calibration_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.settings_path = self.root / "settings.json"
        self.history_path = self.root / "history.json"
        self._lock = threading.RLock()

    # ---- настройки --------------------------------------------------------- #
    def load_settings(self) -> dict[str, Any]:
        with self._lock:
            data: dict[str, Any] = {}
            try:
                if self.settings_path.exists():
                    raw = json.loads(self.settings_path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        data = raw
            except Exception:
                data = {}
            merged = dict(DEFAULT_SETTINGS)
            merged.update({k: v for k, v in data.items() if k in DEFAULT_SETTINGS})
            return merged

    def save_settings(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            current = self.load_settings()
            current.update({k: v for k, v in patch.items() if k in DEFAULT_SETTINGS})
            try:
                _atomic_write_text(self.settings_path, json.dumps(current, ensure_ascii=False, indent=2))
            except Exception:
                pass
            return current

    # ---- история прогнозов -------------------------------------------------- #
    def load_history(self) -> list[dict[str, Any]]:
        with self._lock:
            try:
                if not self.history_path.exists():
                    return []
                raw = json.loads(self.history_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    items = raw.get("items", [])
                elif isinstance(raw, list):
                    items = raw
                else:
                    items = []
                return [x for x in items if isinstance(x, dict)]
            except Exception:
                return []

    def append_history(self, entry: dict[str, Any]) -> list[dict[str, Any]]:
        with self._lock:
            items = self.load_history()
            items.append(entry)
            items = items[-self.HISTORY_LIMIT:]
            try:
                _atomic_write_text(
                    self.history_path,
                    json.dumps({"version": 1, "items": items}, ensure_ascii=False, indent=2),
                )
            except Exception:
                pass
            return items

    def clear_history(self) -> None:
        with self._lock:
            try:
                _atomic_write_text(self.history_path, json.dumps({"version": 1, "items": []}, ensure_ascii=False))
            except Exception:
                pass

    # ---- дисковый кэш ------------------------------------------------------- #
    def _cache_path(self, key: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", key)[:48]
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
        return self.cache_dir / f"{safe}_{digest}.json"

    def cache_get(self, key: str) -> Any | None:
        with self._lock:
            path = self._cache_path(key)
            try:
                if not path.exists():
                    return None
                raw = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and "payload" in raw:
                    return raw["payload"]
                return raw
            except Exception:
                return None

    def cache_set(self, key: str, payload: Any) -> None:
        with self._lock:
            path = self._cache_path(key)
            try:
                _atomic_write_text(path, json.dumps({"key": key, "payload": payload}, ensure_ascii=False))
            except Exception:
                pass

    def clear_cache(self) -> None:
        with self._lock:
            for f in self.cache_dir.glob("*.json"):
                try:
                    f.unlink()
                except OSError:
                    pass

    # ---- отчёты ------------------------------------------------------------- #
    def save_report(self, ticker: str, text: str, *, extension: str = "md") -> Path:
        with self._lock:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe = re.sub(r"[^A-Za-z0-9_-]+", "_", ticker).strip("_") or "report"
            path = self.reports_dir / f"JB_MegaInvest_{safe}_{stamp}.{extension}"
            _atomic_write_text(path, text)
            return path
