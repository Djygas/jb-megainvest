# -*- coding: utf-8 -*-
"""Фоновый исполнитель задач (QThread), чтобы интерфейс не замерзал во время ML-расчётов."""
from __future__ import annotations

import logging
import traceback
from typing import Any, Callable

from PySide6.QtCore import QThread, Signal

log = logging.getLogger(__name__)


class TaskWorker(QThread):
    progress = Signal(str, int)
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, fn: Callable[[Callable[[str, int], None]], Any], parent: Any = None) -> None:
        super().__init__(parent)
        self._fn = fn
        self.error_detail = ""

    def run(self) -> None:  # noqa: D401
        try:
            result = self._fn(lambda message, pct: self.progress.emit(str(message), int(pct)))
            self.succeeded.emit(result)
        except Exception as exc:  # noqa: BLE001
            self.error_detail = traceback.format_exc()
            log.error("Фоновая задача завершилась ошибкой: %s\n%s", exc, self.error_detail)
            message = str(exc).strip() or exc.__class__.__name__
            self.failed.emit(message)
