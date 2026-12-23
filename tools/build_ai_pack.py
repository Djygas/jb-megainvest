# -*- coding: utf-8 -*-
"""Сборка опционального AI Pack для JB MegaInvest v6.0 MEGA.

Результат:
    dist_ai\\JBMegaInvest-AIPack-6.0.0.zip   — переносимый Python 3.12 + CPU PyTorch
                                               + chronos-forecasting + код Kronos + worker.py
    dist_ai\\AIPack-SHA256.txt               — SHA-256 архива

Использование:
    .venv\\Scripts\\python.exe tools\\build_ai_pack.py
    .venv\\Scripts\\python.exe tools\\build_ai_pack.py --rebuild-runtime

Рантайм кэшируется в ai_pack_build\\runtime; при повторной сборке переиспользуется,
если импорт torch и chronos проходит успешно. Архив НЕ содержит весов моделей —
они докачиваются воркером в models\\ при первом использовании / по кнопке.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "ai_pack_src"
BUILD = ROOT / "ai_pack_build"
DIST = ROOT / "dist_ai"


def app_version() -> str:
    txt = (ROOT / "mega_invest" / "__init__.py").read_text(encoding="utf-8")
    m = re.search(r'__version__\s*=\s*"([^"]+)"', txt)
    return m.group(1) if m else "6.0.0"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _run(cmd: list[str], *, cwd: Path | None = None, input_text: str | None = None,
         timeout: int = 900, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    print("+", " ".join(str(x) for x in cmd[:6]), "…" if len(cmd) > 6 else "", flush=True)
    return subprocess.run(
        cmd, cwd=str(cwd) if cwd else None, input=input_text, text=True,
        capture_output=True, encoding="utf-8", errors="replace", timeout=timeout, env=env,
    )


def _runtime_works(runtime: Path) -> bool:
    if not (runtime / "python.exe").exists():
        return False
    try:
        proc = _run([str(runtime / "python.exe"), "-c",
                     "import torch, chronos, transformers, huggingface_hub; print(torch.__version__)"], timeout=180)
        return proc.returncode == 0 and "2.16" in (proc.stdout or "")
    except Exception:
        return False


def build_runtime(runtime: Path, *, rebuild: bool = False) -> None:
    """Создаёт переносимый Python-рантайм с CPU-PyTorch и chronos-forecasting."""
    if not rebuild and _runtime_works(runtime):
        print(f"Рантайм уже готов: {runtime}", flush=True)
        return
    if runtime.exists():
        print(f"Удаление старого рантайма: {runtime}", flush=True)
        shutil.rmtree(runtime)
    runtime.mkdir(parents=True, exist_ok=True)
    base = Path(sys.base_prefix)
    print(f"Копирование базового Python {sys.version.split()[0]} из {base}…", flush=True)
    for fname in ("python.exe", "pythonw.exe", "python3.dll", "python312.dll",
                  "vcruntime140.dll", "vcruntime140_1.dll", "LICENSE.txt"):
        src = base / fname
        if src.exists():
            shutil.copy2(src, runtime / fname)
    shutil.copytree(base / "DLLs", runtime / "DLLs",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    shutil.copytree(
        base / "Lib", runtime / "Lib",
        ignore=shutil.ignore_patterns("site-packages", "test", "tests", "idlelib", "tkinter",
                                      "turtledemo", "ensurepip", "pydoc_data", "__pycache__", "*.pyc", "*.pyo"),
        ignore_dangling_symlinks=True,
    )
    site = runtime / "Lib" / "site-packages"
    site.mkdir(exist_ok=True)
    requirements = SRC / "requirements-ai.txt"
    venv_site = Path(os.environ.get("JB_MEGA_AI_SITE_SRC") or (ROOT / ".venv-ai" / "Lib" / "site-packages"))
    t0 = time.time()
    if venv_site.exists() and (venv_site / "torch").exists():
        print(f"Копирование готовых зависимостей из {venv_site}…", flush=True)
        shutil.copytree(
            venv_site, site, dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "pip", "setuptools", "wheel", "tests", "test"),
        )
        # Убираем ненужные заголовки/тесты C++-слоя torch, чтобы уменьшить архив
        for extra in ("torch/include", "torch/share", "torch/test"):
            p = site / extra
            if p.exists():
                shutil.rmtree(p, ignore_errors=True)
    else:
        print("Установка зависимостей AI Pack (pip --target)…", flush=True)
        proc = _run([sys.executable, "-m", "pip", "install", "--target", str(site), "--no-compile",
                     "--disable-pip-version-check", "--upgrade", "-r", str(requirements)], timeout=1800)
        print(proc.stdout[-2500:], flush=True)
        if proc.returncode != 0:
            print(proc.stderr[-4000:], flush=True)
            raise SystemExit("ОШИБКА: не удалось установить зависимости AI Pack")
        print(f"Зависимости установлены за {time.time() - t0:.1f} с", flush=True)
    # Удаляем кэши байткода, чтобы уменьшить архив
    for cache in list(runtime.rglob("__pycache__")):
        shutil.rmtree(cache, ignore_errors=True)
    if not _runtime_works(runtime):
        proc = _run([str(runtime / "python.exe"), "-c", "import torch, chronos"], timeout=120)
        print(proc.stdout[-1500:], proc.stderr[-2500:], flush=True)
        raise SystemExit("ОШИБКА: собранный рантайм AI Pack не импортирует torch/chronos")
    print(f"Рантайм готов за {time.time() - t0:.1f} с", flush=True)


def write_manifest(pack: Path, version: str) -> None:
    manifest = {
        "name": "JB MegaInvest AI Pack",
        "version": version,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.version.split()[0],
        "platform": "windows-x64",
        "engines": [
            {"key": "chronos3", "model": "amazon/chronos-3-mini", "license": "Apache-2.0", "size_mb": 93},
            {"key": "kronos", "model": "NeoQuasar/Kronos-mini", "tokenizer": "NeoQuasar/Kronos-Tokenizer-2k",
             "license": "MIT", "size_mb": 33},
        ],
        "entry": "worker.py",
        "runtime": "runtime/python.exe",
    }
    (pack / "pack.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def copy_pack_files(pack: Path, version: str, runtime_src: Path) -> None:
    """Копирует worker, код Kronos и манифест в папку сборки, используя готовый runtime."""
    for name in ("worker.py", "README_AIPACK.md"):
        shutil.copy2(SRC / name, pack / name)
    dst_model = pack / "model"
    if dst_model.exists():
        shutil.rmtree(dst_model)
    shutil.copytree(SRC / "model", dst_model, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    write_manifest(pack, version)
    # runtime: копируем/переносим из кэша сборки (или создаём)
    dst_runtime = pack / "runtime"
    if dst_runtime.exists():
        shutil.rmtree(dst_runtime)
    # Если pack == BUILD/pack, runtime можно разместить прямо здесь
    if runtime_src.resolve() != dst_runtime.resolve():
        runtime_src.rename(dst_runtime) if runtime_src.parent == pack else shutil.copytree(runtime_src, dst_runtime)


def smoke_test(pack: Path) -> None:
    runtime = pack / "runtime" / "python.exe"
    if not runtime.exists():
        raise SystemExit("ОШИБКА: в AI Pack нет runtime/python.exe")
    proc = _run([str(runtime), "-c",
                 "import torch, chronos, transformers, huggingface_hub, model; print('OK', torch.__version__)"],
                cwd=pack, timeout=180)
    if proc.returncode != 0 or "OK" not in (proc.stdout or ""):
        print(proc.stdout[-1500:], proc.stderr[-3000:], flush=True)
        raise SystemExit("ОШИБКА: smoke-test импорта AI Pack не пройден")
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    proc2 = _run([str(runtime), str(pack / "worker.py")], cwd=pack, input_text=json.dumps({"action": "ping"}),
                 timeout=120, env=env)
    ok = False
    try:
        data = json.loads((proc2.stdout or "").strip().splitlines()[-1])
        ok = bool(data.get("ok"))
    except Exception:
        ok = False
    if not ok:
        print(proc2.stdout[-1500:], proc2.stderr[-2500:], flush=True)
        raise SystemExit("ОШИБКА: worker.py не прошёл ping-тест")
    print("Smoke-test AI Pack: OK", flush=True)


def zip_pack(pack: Path, out_zip: Path) -> None:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    files = [p for p in pack.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"]
    files.sort(key=lambda p: p.relative_to(pack).as_posix())
    print(f"Упаковка {len(files)} файлов в {out_zip.name}…", flush=True)
    t0 = time.time()
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for i, p in enumerate(files, start=1):
            zf.write(p, p.relative_to(pack).as_posix())
            if i % 2000 == 0:
                print(f"  … {i}/{len(files)}", flush=True)
    print(f"ZIP готов за {time.time() - t0:.1f} с: {out_zip.stat().st_size / 1e6:.1f} МБ", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild-runtime", action="store_true", help="пересобрать runtime (pip install заново)")
    args = ap.parse_args(argv)
    ver = app_version()
    DIST.mkdir(exist_ok=True)
    BUILD.mkdir(exist_ok=True)
    runtime_cache = BUILD / "runtime"
    build_runtime(runtime_cache, rebuild=bool(args.rebuild_runtime))

    pack = BUILD / "pack"
    if pack.exists():
        shutil.rmtree(pack)
    pack.mkdir(parents=True, exist_ok=True)
    # Собираем pack: файлы + runtime (копия из кэша; кэш сохраняем для повторных сборок)
    for name in ("worker.py", "README_AIPACK.md"):
        shutil.copy2(SRC / name, pack / name)
    shutil.copytree(SRC / "model", pack / "model", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    write_manifest(pack, ver)
    print("Копирование runtime в пакет…", flush=True)
    t0 = time.time()
    shutil.copytree(runtime_cache, pack / "runtime", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    print(f"Runtime скопирован за {time.time() - t0:.1f} с", flush=True)
    smoke_test(pack)
    out_zip = DIST / f"JBMegaInvest-AIPack-{ver}.zip"
    zip_pack(pack, out_zip)
    digest = sha256_file(out_zip)
    (DIST / "AIPack-SHA256.txt").write_text(f"{digest}  {out_zip.name}\n", encoding="utf-8")
    print(f"SHA256 {out_zip.name}: {digest}", flush=True)
    print("Готово. Загрузите ZIP в GitHub Release и впишите SHA-256 в mega_invest/ai_engines.py (AI_PACK_SHA256).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
