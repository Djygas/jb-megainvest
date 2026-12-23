# -*- coding: utf-8 -*-
"""JB MegaInvest v6.0 MEGA — клиент прогнозирования инвестиций (Россия и Мир)."""
from __future__ import annotations

import os as _os

# В frozen EXE (PyInstaller) процессы joblib/loky могут приводить к нестабильности
# при завершении; модели обучаются с n_jobs=1, а joblib при необходимости использует
# только потоки. Переменная должна быть установлена до импорта joblib/sklearn.
_os.environ.setdefault("JOBLIB_MULTIPROCESSING", "0")

__version__ = "6.0.0"
APP_NAME = "JB MegaInvest"
APP_TAGLINE = "v6.0 MEGA"
APP_TITLE = f"{APP_NAME} {APP_TAGLINE} — Инвестиционный прогноз: Россия и Мир"
