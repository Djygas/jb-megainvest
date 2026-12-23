# -*- coding: utf-8 -*-
"""Сборка релиза JB MegaInvest v6.0 MEGA: onedir + portable onefile (PyInstaller) + установщик Inno Setup.

Использование:
    .venv\\Scripts\\python.exe tools\\build_exe.py            # всё: onedir, portable, установщик, SHA256
    .venv\\Scripts\\python.exe tools\\build_exe.py --no-installer

Результаты:
    dist\\JB MegaInvest\\JB MegaInvest.exe            (onedir, основа установщика)
    dist\\JBMegaInvest-portable-<версия>.exe        (portable, один файл)
    dist_installer\\JBMegaInvest-Setup-<версия>.exe (установщик для текущего пользователя)
    dist\\SHA256SUMS.txt                            (хэши релизных EXE)
"""
from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "build_logs"
DIST = ROOT / "dist"
PACKAGING = ROOT / "packaging"


def app_version() -> str:
    txt = (ROOT / "mega_invest" / "__init__.py").read_text(encoding="utf-8")
    m = re.search(r'__version__\s*=\s*"([^"]+)"', txt)
    return m.group(1) if m else "6.0.0"


# Исключаем ненужные тяжёлые модули (меньше размер EXE и быстрее сборка)
EXCLUDES = [
    "tkinter", "matplotlib", "IPython", "pytest", "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick", "PySide6.QtQuick", "PySide6.QtQuick3D", "PySide6.QtQml", "PySide6.QtQmlModels",
    "PySide6.Qt3DCore", "PySide6.Qt3DRender", "PySide6.Qt3DInput", "PySide6.Qt3DAnimation", "PySide6.Qt3DExtras",
    "PySide6.QtMultimedia", "PySide6.QtMultimediaWidgets", "PySide6.QtCharts", "PySide6.QtDataVisualization",
    "PySide6.QtGraphs", "PySide6.QtPdf", "PySide6.QtPdfWidgets", "PySide6.QtDesigner", "PySide6.QtHelp",
    "PySide6.QtTest", "PySide6.QtSql", "PySide6.QtDBus", "PySide6.QtBluetooth", "PySide6.QtNfc",
    "PySide6.QtPositioning", "PySide6.QtLocation", "PySide6.QtSensors", "PySide6.QtSerialPort",
    "PySide6.QtWebChannel", "PySide6.QtWebSockets", "PySide6.QtOpenGL", "PySide6.QtOpenGLWidgets",
    # Экспериментальный квантильный LightGBM-режим не используется по умолчанию (residual-quantile);
    # исключаем его из EXE, чтобы установщик остался ≤ 80 МБ. Из исходников режим доступен.
    "lightgbm",
]

COMMON = [
    "--noconfirm", "--clean", "--windowed",
    "--icon", str(ROOT / "assets" / "mega.ico"),
    "--add-data", f"{ROOT / 'assets'};assets",
    "--collect-submodules", "mega_invest",
    "--collect-data", "tzdata",
]
for mod in EXCLUDES:
    COMMON += ["--exclude-module", mod]


def version_resource_file(ver: str) -> Path:
    """Генерирует файл ресурсов версии Windows для PyInstaller."""
    PACKAGING.mkdir(exist_ok=True)
    parts = [int(x) for x in re.findall(r"\d+", ver)[:4]] + [0, 0, 0, 0]
    tup = tuple(parts[:4])
    content = f"""# UTF-8
VSVersionInfo(
  ffi=FixedFileInfo(
    filevers={tup}, prodvers={tup}, mask=0x3f, flags=0x0, OS=0x40004, fileType=0x1, subtype=0x0, date=(0, 0)
  ),
  kids=[
    StringFileInfo([
      StringTable('040904B0', [
        StringStruct('CompanyName', 'Djygas'),
        StringStruct('FileDescription', 'JB MegaInvest v6.0 MEGA - Investment Forecaster (Russia & World)'),
        StringStruct('FileVersion', '{ver}'),
        StringStruct('InternalName', 'JBMegaInvest'),
        StringStruct('LegalCopyright', 'Copyright (c) 2026 Djygas'),
        StringStruct('OriginalFilename', 'JBMegaInvest.exe'),
        StringStruct('ProductName', 'JB MegaInvest'),
        StringStruct('ProductVersion', '{ver}')
      ])
    ]),
    VarFileInfo([VarStruct('Translation', [1033, 1200])])
  ]
)
"""
    path = PACKAGING / "version_info.txt"
    path.write_text(content, encoding="utf-8")
    return path


def _run(cmd: list[str], log_name: str, cwd: Path = ROOT, env: dict[str, str] | None = None) -> int:
    LOGS.mkdir(exist_ok=True)
    log_path = LOGS / log_name
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.run(cmd, cwd=str(cwd), stdout=log, stderr=subprocess.STDOUT, text=True, errors="replace", env=env)
    print(f"[{log_name}] exit={proc.returncode} за {time.time() - t0:.1f} с; лог: {log_path}", flush=True)
    return proc.returncode


def build_pyinstaller(name: str, extra: list[str], version_file: Path) -> int:
    cmd = [sys.executable, "-m", "PyInstaller", *COMMON, "--version-file", str(version_file), *extra,
           "--name", name, str(ROOT / "run_mega.py")]
    return _run(cmd, f"pyinstaller_{name.replace(' ', '_')}.log")


def find_iscc() -> Path | None:
    local = Path(os.environ.get("LOCALAPPDATA", ""))
    candidates = [
        local / "Programs" / "Inno Setup 7" / "ISCC.exe",
        local / "Programs" / "Inno Setup 6" / "ISCC.exe",
        Path(r"C:\Program Files (x86)\Inno Setup 7\ISCC.exe"),
        Path(r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe"),
        Path(r"C:\Program Files\Inno Setup 7\ISCC.exe"),
        Path(r"C:\Program Files\Inno Setup 6\ISCC.exe"),
    ]
    return next((p for p in candidates if p.exists()), None)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    ver = app_version()
    portable_name = f"JBMegaInvest-portable-{ver}"
    vf = version_resource_file(ver)
    print(f"Сборка JB MegaInvest {ver}: onedir + portable (PyInstaller)…", flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_onedir = pool.submit(build_pyinstaller, "JB MegaInvest", [], vf)
        f_onefile = pool.submit(build_pyinstaller, portable_name, ["--onefile"], vf)
        rc1, rc2 = f_onedir.result(), f_onefile.result()
    if rc1 != 0 or rc2 != 0:
        print("ОШИБКА сборки PyInstaller; см. build_logs/*.log", flush=True)
        return 1
    onedir_exe = DIST / "JB MegaInvest" / "JB MegaInvest.exe"
    portable_exe = DIST / f"{portable_name}.exe"
    if not onedir_exe.exists() or not portable_exe.exists():
        print("ОШИБКА: ожидаемые EXE не найдены после сборки", flush=True)
        return 1
    print(f"onedir:   {onedir_exe} ({onedir_exe.stat().st_size / 1024 / 1024:.1f} МБ)")
    print(f"portable: {portable_exe} ({portable_exe.stat().st_size / 1024 / 1024:.1f} МБ)")

    setup_exe: Path | None = None
    if "--no-installer" not in args:
        iscc = find_iscc()
        if iscc is None:
            print("ISCC.exe (Inno Setup 7) не найден — установщик не собран.", flush=True)
            return 2
        rc3 = _run([str(iscc), str(ROOT / "installer" / "JBMegaInvest.iss")], "iscc.log")
        if rc3 != 0:
            print("ОШИБКА компиляции установщика; см. build_logs/iscc.log", flush=True)
            return 3
        setup_exe = ROOT / "dist_installer" / f"JBMegaInvest-Setup-{ver}.exe"
        if not setup_exe.exists():
            print("ОШИБКА: установщик не найден после компиляции", flush=True)
            return 3
        print(f"installer: {setup_exe} ({setup_exe.stat().st_size / 1024 / 1024:.1f} МБ)")

    # SHA256 релизных файлов (portable + установщик + опциональный AI Pack, если уже собран)
    lines: list[str] = []
    release_files = [portable_exe] + ([setup_exe] if setup_exe else [])
    ai_pack_zip = ROOT / "dist_ai" / f"JBMegaInvest-AIPack-{ver}.zip"
    if ai_pack_zip.exists():
        release_files.append(ai_pack_zip)
    for p in release_files:
        digest = sha256_file(p)
        lines.append(f"{digest}  {p.name}")
        print(f"SHA256 {p.name}: {digest}")
    (DIST / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Готово. Релизные файлы лежат в dist\\ и dist_installer\\.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
