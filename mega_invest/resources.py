# -*- coding: utf-8 -*-
"""Поиск ресурсов (иконок, логотипов) как в исходниках, так и внутри PyInstaller EXE."""
from __future__ import annotations

import sys
from pathlib import Path


def asset_path(name: str) -> Path:
    bases: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        bases.append(Path(meipass) / "assets")
        bases.append(Path(meipass))
    exe_dir = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else None
    if exe_dir is not None:
        bases.append(exe_dir / "assets")
        bases.append(exe_dir / "_internal" / "assets")
    bases.append(Path(__file__).resolve().parent.parent / "assets")
    for base in bases:
        candidate = base / name
        if candidate.exists():
            return candidate
    return bases[-1] / name
