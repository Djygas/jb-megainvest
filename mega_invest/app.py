# -*- coding: utf-8 -*-
"""Точка входа приложения JB MegaInvest v6.0 MEGA."""
from __future__ import annotations

import logging
import logging.handlers
import os
import sys
import traceback
from typing import Any

from . import APP_NAME, APP_TITLE, __version__
from .resources import asset_path
from .storage import Storage


def setup_logging(storage: Storage) -> None:
    """Логи в %USERPROFILE%\\.jb_megainvest\\logs\\app.log (важно для windowed EXE)."""
    try:
        storage.logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = storage.logs_dir / "app.log"
        handler = logging.handlers.RotatingFileHandler(log_path, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        root = logging.getLogger()
        root.setLevel(logging.INFO)
        root.handlers.clear()
        root.addHandler(handler)
        # Приглушаем слишком разговорчивые библиотеки
        for noisy in ("urllib3", "requests", "PIL", "matplotlib"):
            logging.getLogger(noisy).setLevel(logging.WARNING)
    except Exception:
        pass


def _install_excepthook() -> None:
    def _hook(exc_type: Any, exc: Any, tb: Any) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        logging.getLogger("mega_invest").error("Необработанное исключение: %s", "".join(traceback.format_exception(exc_type, exc, tb)))

    sys.excepthook = _hook


def main(argv: list[str] | None = None) -> int:
    args = list(argv if argv is not None else sys.argv)
    storage = Storage()
    setup_logging(storage)
    _install_excepthook()

    if "--self-test" in args:
        from .selfcheck import run_self_test, write_selfcheck_log

        ok, lines = run_self_test(storage)
        write_selfcheck_log(storage, lines)
        logging.getLogger(__name__).info("Самопроверка: %s", lines[-1])
        return 0 if ok else 1

    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("JB.MegaInvest.6")
        except Exception:
            pass

    from PySide6.QtCore import Qt
    from PySide6.QtGui import QFont, QIcon
    from PySide6.QtWidgets import QApplication

    from .gui.main_window import MainWindow
    from .gui.theme import build_qss, install_titlebar_filter

    try:
        QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    except Exception:
        pass
    app = QApplication(args)
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_NAME)
    app.setOrganizationName("JB")
    app.setApplicationVersion(__version__)
    app.setStyle("Fusion")
    try:
        app.setFont(QFont("Segoe UI", 9))
    except Exception:
        pass
    ico = asset_path("mega.ico")
    if ico.exists():
        app.setWindowIcon(QIcon(str(ico)))
    app.setStyleSheet(build_qss())
    install_titlebar_filter(app)

    window = MainWindow(storage=storage)
    window.show()
    logging.getLogger(__name__).info("Запуск %s %s", APP_TITLE, __version__)
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
