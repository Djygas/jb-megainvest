# -*- coding: utf-8 -*-
"""Тесты AI Pack и AI-движков без PyTorch/сети (fake worker, безопасный ZIP, OOS-гейт)."""
from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path

import pytest

from mega_invest.ai_engines import (
    AIEngineError,
    AIEngineService,
    AIPackManager,
    ENGINE_ORDER,
    ENGINE_SPECS,
)
from mega_invest.quantiles import QUANTILE_LEVELS
from mega_invest.storage import Storage
from tests.conftest import make_ohlcv


def _make_zip(path: Path, files: dict[str, str], *, nested: bool = False) -> Path:
    prefix = "packroot/" if nested else ""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, content in files.items():
            zf.writestr(prefix + name, content)
    return path


def _manifest(version: str = "6.0.0") -> str:
    return json.dumps({"name": "JB MegaInvest AI Pack", "version": version, "entry": "worker.py"})


def test_install_from_zip_and_status(tmp_path):
    st = Storage(tmp_path / "data")
    mgr = AIPackManager(st, pack_dir=tmp_path / "ai_pack")
    assert mgr.is_installed() is False
    assert mgr.status()["installed"] is False
    zp = _make_zip(tmp_path / "pack.zip", {
        "worker.py": "print('worker')", "pack.json": _manifest("6.0.0"), "runtime/python.exe": "MZ",
    })
    manifest = mgr.install_from_zip(zp)
    assert manifest["version"] == "6.0.0"
    assert mgr.is_installed() is True
    assert (mgr.pack_dir / "worker.py").exists() and (mgr.python_exe).exists()
    status = mgr.status()
    assert status["installed"] is True and status["version"] == "6.0.0"
    assert "chronos3" in status["models"] and "kronos" in status["models"]
    assert status["models_ready"] is False
    # вложенная корневая папка в архиве тоже поддерживается
    st2 = Storage(tmp_path / "data2")
    mgr2 = AIPackManager(st2, pack_dir=tmp_path / "ai_pack2")
    zp2 = _make_zip(tmp_path / "pack2.zip", {
        "worker.py": "x", "pack.json": _manifest("6.0.1"), "runtime/python.exe": "MZ",
    }, nested=True)
    assert mgr2.install_from_zip(zp2)["version"] == "6.0.1" and mgr2.is_installed()
    mgr.remove()
    assert mgr.pack_dir.exists() is False and mgr.is_installed() is False


def test_zip_slip_and_bad_archives_are_rejected(tmp_path):
    st = Storage(tmp_path / "data")
    mgr = AIPackManager(st, pack_dir=tmp_path / "ai_pack")
    # path traversal
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("../evil.txt", "bad")
        zf.writestr("worker.py", "x")
        zf.writestr("pack.json", _manifest())
    with pytest.raises(AIEngineError):
        mgr.install_from_zip(evil)
    assert not (tmp_path / "evil.txt").exists() and not mgr.is_installed()
    # абсолютный путь
    evil2 = tmp_path / "evil2.zip"
    with zipfile.ZipFile(evil2, "w") as zf:
        zf.writestr("/abs/evil.txt", "bad")
    with pytest.raises(AIEngineError):
        mgr.install_from_zip(evil2)
    # нет pack.json / worker.py
    bad = _make_zip(tmp_path / "bad.zip", {"worker.py": "x"})
    with pytest.raises(AIEngineError):
        mgr.install_from_zip(bad)
    # несуществующий файл
    with pytest.raises(AIEngineError):
        mgr.install_from_zip(tmp_path / "missing.zip")


class _FakePack:
    def __init__(self, pack_dir: Path, installed: bool = True):
        self.pack_dir = pack_dir
        self._installed = installed

    def is_installed(self) -> bool:
        return self._installed


def _quantiles_log(median: float = 0.03, spread: float = 0.06) -> dict[str, float]:
    vals = [median - 2.2 * spread, median - 1.6 * spread, median - 0.7 * spread, median,
            median + 0.7 * spread, median + 1.6 * spread, median + 2.2 * spread]
    return {f"{lv:g}": v for lv, v in zip(QUANTILE_LEVELS, vals)}


class _GateWorker:
    """Подменяет _run_worker: chronos3 хорошо предсказывает OOS, kronos — наоборот."""

    def __init__(self, df, days: int):
        self.df = df
        self.days = days
        self.calls: list[dict] = []
        self.n = len(df)
        self.origins = [self.n - 1 - (j + 1) * days for j in range(3 if days <= 14 else 2)]
        self.origins = [t for t in self.origins if t >= 120 and t + days <= self.n - 1]
        self.fail: str | None = None

    def __call__(self, payload, *, on_line=None, timeout=None):
        self.calls.append(payload)
        if self.fail:
            raise AIEngineError(self.fail)
        results = []
        for t in payload.get("tasks", []):
            tid = str(t.get("id", ""))
            eng = t.get("engine")
            if tid.startswith("val|"):
                j = int(tid.split("|")[2])
                o = self.origins[j]
                actual = math.log(float(self.df["Close"].iloc[o + self.days]) / float(self.df["Close"].iloc[o]))
                if eng == "chronos3":
                    pred = actual * 0.9  # малое преимущество, направление верное
                else:
                    pred = -actual * 1.2  # направление неверное
                results.append({"id": tid, "engine": eng, "ok": True, "median_log": pred,
                                "quantiles_log": _quantiles_log(pred, 0.01)})
            else:
                med = 0.04 if eng == "chronos3" else -0.02
                results.append({"id": tid, "engine": eng, "ok": True, "median_log": med,
                                "quantiles_log": _quantiles_log(med, 0.05), "elapsed": 0.5})
        return {"ok": True, "action": "batch", "results": results}


def test_service_gate_weights_cache_and_force_refresh(tmp_path):
    st = Storage(tmp_path / "data")
    df = make_ohlcv(400, seed=3)
    days = 7
    svc = AIEngineService(st, pack=_FakePack(tmp_path / "pack"))
    worker = _GateWorker(df, days)
    svc._run_worker = worker  # type: ignore[method-assign]
    entries = svc.forecast(["chronos3", "kronos"], df, days, "SBER", validation=True, samples=8)
    assert [e["key"] for e in entries] == ["chronos3", "kronos"]
    c3, kr = entries
    assert c3["ok"] and c3["passed_gate"] and 0.05 <= c3["weight"] <= 0.20
    assert c3["validation_origins"] == len(worker.origins) >= 2
    assert c3["skill"] > 0.05 and c3["mae"] < c3["zero_mae"] and c3["dir_accuracy"] == 1.0
    assert kr["ok"] and kr["passed_gate"] is False and kr["weight"] == 0.0
    assert "гейт" in (kr["note"] or "").lower()
    assert sum(e["weight"] for e in entries) <= 0.3000001
    # все задачи (валидация + финальные) ушли одним пакетом
    assert len(worker.calls) == 1
    assert {t["id"] for t in worker.calls[0]["tasks"]} >= {"final|chronos3", "final|kronos"}
    # повторный вызов — из кэша, воркер не запускается
    entries2 = svc.forecast(["chronos3", "kronos"], df, days, "SBER", validation=True, samples=8)
    assert len(worker.calls) == 1
    assert entries2[0]["weight"] == pytest.approx(c3["weight"])
    assert entries2[1]["weight"] == 0.0
    assert entries2[0]["cached"] is True
    # force_refresh пересчитывает финальные прогнозы, но не историческую валидацию
    entries3 = svc.forecast(["chronos3", "kronos"], df, days, "SBER", validation=True, samples=8, force_refresh=True)
    assert len(worker.calls) == 2
    task_ids = [t["id"] for t in worker.calls[1]["tasks"]]
    assert "final|chronos3" in task_ids and not any(i.startswith("val|") for i in task_ids)
    assert entries3[0]["passed_gate"] is True and entries3[1]["weight"] == 0.0


def test_service_batch_failure_and_unavailable(tmp_path):
    st = Storage(tmp_path / "data")
    df = make_ohlcv(360, seed=4)
    svc = AIEngineService(st, pack=_FakePack(tmp_path / "pack"))
    worker = _GateWorker(df, 14)
    worker.fail = "AI-движок превысил таймаут 60 с — использован резервный расчёт"
    svc._run_worker = worker  # type: ignore[method-assign]
    entries = svc.forecast(["chronos3", "kronos"], df, 14, "SBER", validation=True, samples=8)
    assert len(entries) == 2
    assert all(e["ok"] is False and e["weight"] == 0.0 for e in entries)
    assert all("таймаут" in e["error"] for e in entries)
    # невыключенный/неустановленный движок просто не вызывается
    svc2 = AIEngineService(st, pack=_FakePack(tmp_path / "none", installed=False))
    assert svc2.available() is False and svc2.enabled_engine_keys() == []
    assert svc2.forecast(["chronos3"], df, 14, "SBER") == []
    # неподдерживаемый горизонт для Kronos (30 дн.) — ok False без запуска
    svc3 = AIEngineService(st, pack=_FakePack(tmp_path / "pack3"))
    worker3 = _GateWorker(df, 30)
    svc3._run_worker = worker3  # type: ignore[method-assign]
    entries3 = svc3.forecast(["chronos3", "kronos"], df, 30, "SBER", validation=True, samples=8)
    kr = next(e for e in entries3 if e["key"] == "kronos")
    assert kr["ok"] is False and kr["weight"] == 0.0 and "горизонт" in kr["error"]
    assert not any(t["id"] == "final|kronos" for call in worker3.calls for t in call["tasks"])


def test_enabled_engine_keys_respects_settings(tmp_path):
    st = Storage(tmp_path / "data")
    svc = AIEngineService(st, pack=_FakePack(tmp_path / "pack"))
    assert svc.enabled_engine_keys() == list(ENGINE_ORDER)
    st.save_settings({"ai_engines_enabled": False})
    assert svc.enabled_engine_keys() == []
    st.save_settings({"ai_engines_enabled": True, "ai_engine_kronos": False})
    assert svc.enabled_engine_keys() == ["chronos3"]
    st.save_settings({"ai_engine_chronos3": False})
    assert svc.enabled_engine_keys() == []
    svc_off = AIEngineService(st, pack=_FakePack(tmp_path / "pack", installed=False))
    st.save_settings({"ai_engines_enabled": True, "ai_engine_chronos3": True, "ai_engine_kronos": True})
    assert svc_off.enabled_engine_keys() == []


def test_engine_specs_have_valid_horizons_and_models():
    for key, spec in ENGINE_SPECS.items():
        assert spec["repo"] and spec["license"] in ("Apache-2.0", "MIT")
        assert set(spec["horizons"]) <= {7, 14, 30, 60, 90}
        assert spec["weights_mb"] > 0
    assert ENGINE_SPECS["kronos"]["horizons"] == (7, 14)  # CPU-лимит mini
    assert ENGINE_ORDER == ("chronos3", "kronos")
