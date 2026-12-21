# -*- coding: utf-8 -*-
"""Тёмная тема JB MegaInvest v5.0 MEGA (PySide6 QSS) и оформление окон Windows."""
from __future__ import annotations

import ctypes
import sys
from typing import Any

# Палитра (используется и в кастомных виджетах/графике)
PALETTE: dict[str, str] = {
    "bg": "#070c15",
    "panel": "#0e1624",
    "panel2": "#131f31",
    "panel3": "#1a2940",
    "input": "#0a1220",
    "border": "#1e3049",
    "border_light": "#2d4767",
    "text": "#e8f0fb",
    "text2": "#9fb0c8",
    "muted": "#7086a1",
    "accent": "#2dd4bf",
    "accent2": "#38bdf8",
    "accent_dark": "#0f766e",
    "gold": "#f6c453",
    "green": "#34d399",
    "green_bg": "#10352a",
    "green_border": "#1c6b4e",
    "red": "#f87171",
    "red_bg": "#3a1820",
    "red_border": "#7f2a35",
    "orange": "#fbbf24",
    "orange_bg": "#382711",
    "orange_border": "#7a551c",
    "purple": "#a78bfa",
    "purple_bg": "#251d47",
    "purple_border": "#4c3b8a",
    "blue_bg": "#122b4d",
    "blue_border": "#23548c",
    "chart_bg": "#0a1220",
    "chart_grid": "#1a2b42",
    "chart_hist": "#38bdf8",
    "chart_forecast": "#f6c453",
    "chart_band": "#2dd4bf",
    "selection": "#173a45",
}

# Стили для смысловых ключей сигналов/вердиктов: (fg, bg, border)
TONE_STYLES: dict[str, tuple[str, str, str]] = {
    "green": ("#6ee7a8", "#10352a", "#1c6b4e"),
    "strong_buy": ("#6ee7a8", "#10352a", "#1c6b4e"),
    "buy": ("#6ee7a8", "#10352a", "#1c6b4e"),
    "bullish": ("#6ee7a8", "#10352a", "#1c6b4e"),
    "moderately_bullish": ("#7dd3fc", "#122b3f", "#1f5c7a"),
    "teal": ("#2dd4bf", "#0d2f33", "#1a5b5f"),
    "orange": ("#fcd34d", "#382711", "#7a551c"),
    "neutral": ("#fcd34d", "#382711", "#7a551c"),
    "moderately_bearish": ("#fdba74", "#3a2312", "#7a4a1f"),
    "red": ("#fca5a5", "#3a1820", "#7f2a35"),
    "sell": ("#fca5a5", "#3a1820", "#7f2a35"),
    "strong_sell": ("#fca5a5", "#3a1820", "#7f2a35"),
    "bearish": ("#fca5a5", "#3a1820", "#7f2a35"),
    "high": ("#fca5a5", "#3a1820", "#7f2a35"),
    "medium": ("#fcd34d", "#382711", "#7a551c"),
    "low": ("#7dd3fc", "#122b3f", "#1f5c7a"),
    "minimal": ("#6ee7a8", "#10352a", "#1c6b4e"),
    "purple": ("#c4b5fd", "#251d47", "#4c3b8a"),
    "gold": ("#f6c453", "#2e2410", "#6b531c"),
    "blue": ("#93c5fd", "#122b4d", "#23548c"),
    "neutral_info": ("#cbd5e1", "#172337", "#2b415e"),
    "info": ("#9fb0c8", "#131f31", "#2b415e"),
    "grey": ("#9fb0c8", "#131f31", "#2b415e"),
    "unknown": ("#9fb0c8", "#131f31", "#2b415e"),
}

SIGNAL_KEY_TO_TONE = {
    "strong_buy": "strong_buy", "buy": "buy", "hold": "neutral", "sell": "sell", "strong_sell": "strong_sell",
}


def tone_style(color_key: str) -> tuple[str, str, str]:
    return TONE_STYLES.get(color_key, TONE_STYLES["info"])


def apply_window_titlebar(window: Any, dark: bool = True) -> None:
    """Включает тёмную системную рамку заголовка окна в Windows 10/11."""
    if sys.platform != "win32":
        return
    try:
        hwnd = int(window.winId())
        value = ctypes.c_int(1 if dark else 0)
        dwm = ctypes.windll.dwmapi
        for attr in (20, 19):
            try:
                dwm.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(value), ctypes.sizeof(value))
            except Exception:
                pass
    except Exception:
        pass


def install_titlebar_filter(app: Any) -> Any:
    """Применяет тёмную рамку ко всем диалогам приложения при показе."""
    try:
        from PySide6.QtCore import QEvent, QObject, Qt
        from PySide6.QtWidgets import QWidget
    except Exception:
        return None

    class _TitleBarFilter(QObject):
        def eventFilter(self, obj: Any, event: Any) -> bool:  # noqa: N802
            try:
                if event.type() == QEvent.Show and isinstance(obj, QWidget) and obj.isWindow():
                    if obj.windowType() not in (Qt.ToolTip, Qt.Popup, Qt.Tool, Qt.SplashScreen):
                        apply_window_titlebar(obj, True)
            except Exception:
                pass
            return False

    flt = _TitleBarFilter(app)
    app.installEventFilter(flt)
    return flt


def build_qss() -> str:
    p = PALETTE
    return f"""
* {{ outline: none; }}
QMainWindow, QDialog, QMessageBox {{ background-color: {p['bg']}; }}
QWidget {{ color: {p['text']}; font-family: 'Segoe UI', 'Arial'; font-size: 9.5pt; }}
QToolTip {{ background-color: {p['panel3']}; color: {p['text']}; border: 1px solid {p['border_light']}; padding: 5px 8px; }}

/* ---------- Каркас ---------- */
QFrame#header {{ background-color: {p['panel']}; border: 1px solid {p['border']}; border-radius: 12px; }}
QFrame#sidebar {{ background-color: {p['panel']}; border: 1px solid {p['border']}; border-radius: 12px; }}
QFrame#heroCard {{ background-color: {p['panel']}; border: 1px solid {p['border']}; border-radius: 12px; }}
QFrame#card {{ background-color: {p['panel']}; border: 1px solid {p['border']}; border-radius: 10px; }}
QFrame#subCard {{ background-color: {p['panel2']}; border: 1px solid {p['border']}; border-radius: 8px; }}
QFrame#metricCard {{ background-color: {p['panel2']}; border: 1px solid {p['border']}; border-radius: 10px; }}
QFrame#metricCard:hover {{ border: 1px solid {p['border_light']}; }}
QFrame#statusBar {{ background-color: {p['panel']}; border: 1px solid {p['border']}; border-radius: 8px; }}
QFrame#quickPanel {{ background-color: {p['panel2']}; border: 1px solid {p['border']}; border-radius: 9px; }}
QFrame#newsItem {{ background-color: {p['panel2']}; border: 1px solid {p['border']}; border-radius: 8px; }}
QFrame#compareCard {{ background-color: {p['panel2']}; border: 1px solid {p['border']}; border-radius: 10px; }}

/* ---------- Типографика ---------- */
QLabel#appTitle {{ font-size: 15pt; font-weight: 800; color: {p['text']}; letter-spacing: 0.3px; }}
QLabel#appTagline {{ color: {p['accent']}; font-size: 8pt; font-weight: 700; padding: 2px 8px; border: 1px solid #1a5b5f; background-color: #0d2f33; border-radius: 8px; }}
QLabel#appSubtitle {{ color: {p['muted']}; font-size: 8pt; }}
QLabel#sectionTitle {{ font-size: 10.5pt; font-weight: 700; color: {p['text']}; }}
QLabel#cardTitle {{ font-size: 11pt; font-weight: 700; color: {p['text']}; }}
QLabel#mutedLabel {{ color: {p['text2']}; }}
QLabel#smallMuted {{ color: {p['muted']}; font-size: 8pt; }}
QLabel#tinyMuted {{ color: {p['muted']}; font-size: 7.5pt; }}
QLabel#heroName {{ font-size: 16pt; font-weight: 800; color: {p['text']}; }}
QLabel#heroTicker {{ color: {p['accent2']}; font-size: 9pt; font-weight: 600; }}
QLabel#heroPrice {{ font-size: 22pt; font-weight: 800; color: {p['text']}; font-family: 'Consolas', 'Segoe UI'; }}
QLabel#monoValue {{ font-family: 'Consolas', 'Segoe UI'; }}
QLabel#clockLabel {{ color: {p['text2']}; font-family: 'Consolas'; font-size: 9pt; }}
QLabel#heroChangeUp {{ color: {p['green']}; font-size: 10pt; font-weight: 700; }}
QLabel#heroChangeDown {{ color: {p['red']}; font-size: 10pt; font-weight: 700; }}
QLabel#verdictBanner {{ font-size: 13pt; font-weight: 800; padding: 10px; border-radius: 8px; }}
QLabel#bulletText {{ color: {p['text2']}; font-size: 9.5pt; }}
QLabel#newsTitle {{ font-size: 9.5pt; font-weight: 600; color: {p['text']}; }}
QLabel#bigSentiment {{ font-size: 16pt; font-weight: 800; }}

/* ---------- Кнопки ---------- */
QPushButton {{ background-color: {p['panel2']}; border: 1px solid {p['border']}; border-radius: 7px; padding: 6px 12px; color: {p['text']}; }}
QPushButton:hover {{ background-color: {p['panel3']}; border-color: {p['border_light']}; }}
QPushButton:pressed {{ background-color: {p['selection']}; }}
QPushButton:disabled {{ color: {p['muted']}; background-color: {p['panel']}; border-color: {p['border']}; }}
QPushButton#primaryButton {{ background-color: {p['accent']}; color: #04211d; border: none; font-weight: 700; padding: 7px 16px; }}
QPushButton#primaryButton:hover {{ background-color: #5eead4; }}
QPushButton#primaryButton:pressed {{ background-color: #14b8a6; }}
QPushButton#primaryButton:disabled {{ background-color: {p['panel3']}; color: {p['muted']}; }}
QPushButton#accentButton {{ background-color: #1d4ed8; color: white; border: none; font-weight: 600; }}
QPushButton#accentButton:hover {{ background-color: #2563eb; }}
QPushButton#accentButton:disabled {{ background-color: {p['panel3']}; color: {p['muted']}; }}
QPushButton#purpleButton {{ background-color: #5b21b6; color: white; border: none; font-weight: 600; }}
QPushButton#purpleButton:hover {{ background-color: #6d28d9; }}
QPushButton#purpleButton:disabled {{ background-color: {p['panel3']}; color: {p['muted']}; }}
QPushButton#ghostButton {{ background-color: transparent; border: 1px solid {p['border']}; color: {p['text2']}; padding: 5px 10px; }}
QPushButton#ghostButton:hover {{ color: {p['text']}; background-color: {p['panel2']}; border-color: {p['border_light']}; }}
QPushButton#quickButton {{ background-color: {p['panel3']}; border: 1px solid {p['border']}; border-radius: 6px; padding: 6px 8px; font-size: 8.5pt; font-weight: 600; color: {p['text']}; text-align: center; }}
QPushButton#quickButton:hover {{ background-color: #233a57; border-color: {p['accent_dark']}; color: white; }}
QPushButton#instrumentButton {{ background-color: transparent; border: none; border-radius: 6px; text-align: left; padding: 4px 10px; font-size: 9pt; color: {p['text2']}; }}
QPushButton#instrumentButton:hover {{ background-color: {p['panel2']}; color: {p['text']}; }}
QPushButton#instrumentButton:checked {{ background-color: {p['selection']}; color: {p['accent']}; font-weight: 700; border-left: 3px solid {p['accent']}; padding-left: 7px; }}
QPushButton#linkButton {{ background-color: transparent; border: none; color: {p['accent2']}; padding: 2px 4px; font-size: 8.5pt; font-weight: 600; text-align: left; }}
QPushButton#linkButton:hover {{ color: {p['accent']}; }}

/* ---------- Поля ввода ---------- */
QLineEdit, QComboBox, QSpinBox {{ background-color: {p['input']}; border: 1px solid {p['border']}; border-radius: 7px; padding: 6px 9px; color: {p['text']}; selection-background-color: {p['accent_dark']}; selection-color: white; }}
QLineEdit:focus, QComboBox:focus {{ border-color: {p['accent_dark']}; }}
QLineEdit#searchInput {{ padding: 7px 10px; font-size: 9pt; }}
QComboBox {{ padding-right: 24px; }}
QComboBox::drop-down {{ subcontrol-origin: padding; subcontrol-position: top right; width: 22px; border-left: 1px solid {p['border']}; background-color: {p['panel2']}; border-top-right-radius: 6px; border-bottom-right-radius: 6px; }}
QComboBox::down-arrow {{ width: 0; height: 0; border-left: 4px solid transparent; border-right: 4px solid transparent; border-top: 5px solid {p['text2']}; }}
QComboBox QAbstractItemView {{ background-color: {p['panel2']}; color: {p['text']}; border: 1px solid {p['border_light']}; selection-background-color: {p['accent_dark']}; selection-color: white; outline: 0; padding: 3px; }}
QCheckBox {{ spacing: 7px; color: {p['text2']}; }}
QCheckBox::indicator {{ width: 15px; height: 15px; border: 1px solid {p['border_light']}; border-radius: 4px; background-color: {p['input']}; }}
QCheckBox::indicator:checked {{ background-color: {p['accent']}; border-color: {p['accent']}; }}

/* ---------- Прокрутка ---------- */
QScrollArea {{ background-color: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background-color: transparent; }}
QAbstractScrollArea::corner {{ background-color: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 9px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {p['border_light']}; border-radius: 4px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: {p['muted']}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0px; background: none; border: none; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
QScrollBar:horizontal {{ background: transparent; height: 9px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {p['border_light']}; border-radius: 4px; min-width: 30px; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0px; background: none; border: none; }}

/* ---------- Вкладки ---------- */
QTabWidget::pane {{ background-color: {p['panel']}; border: 1px solid {p['border']}; border-radius: 11px; top: -1px; }}
QTabBar {{ background-color: transparent; }}
QTabBar::tab {{ background-color: transparent; color: {p['text2']}; border: 1px solid transparent; border-bottom: none; padding: 8px 14px; margin-right: 3px; border-top-left-radius: 8px; border-top-right-radius: 8px; font-weight: 600; }}
QTabBar::tab:hover:!selected {{ color: {p['text']}; background-color: {p['panel2']}; }}
QTabBar::tab:selected {{ background-color: {p['panel']}; color: {p['accent']}; border-color: {p['border']}; border-bottom: 2px solid {p['accent']}; }}

/* ---------- Таблицы ---------- */
QTableWidget, QTableView {{ background-color: {p['panel']}; alternate-background-color: {p['panel2']}; gridline-color: {p['border']}; border: 1px solid {p['border']}; border-radius: 7px; selection-background-color: {p['selection']}; selection-color: {p['text']}; }}
QTableWidget::item {{ padding: 4px 6px; }}
QHeaderView {{ background-color: {p['panel2']}; border: none; }}
QHeaderView::section {{ background-color: {p['panel2']}; color: {p['text2']}; padding: 6px 8px; border: none; border-right: 1px solid {p['border']}; border-bottom: 1px solid {p['border']}; font-weight: 700; font-size: 8.5pt; }}
QTableCornerButton::section {{ background-color: {p['panel2']}; border: none; }}

/* ---------- Прогресс ---------- */
QProgressBar {{ border: none; border-radius: 3px; background-color: {p['panel3']}; height: 6px; text-align: center; }}
QProgressBar::chunk {{ border-radius: 3px; background-color: {p['accent']}; }}

/* ---------- Разное ---------- */
QSplitter::handle {{ background-color: {p['border']}; }}
QMenu {{ background-color: {p['panel2']}; color: {p['text']}; border: 1px solid {p['border_light']}; padding: 4px; }}
QMenu::item {{ padding: 5px 20px; border-radius: 4px; }}
QMenu::item:selected {{ background-color: {p['accent_dark']}; color: white; }}
QTextBrowser {{ background-color: {p['panel2']}; border: 1px solid {p['border']}; border-radius: 8px; padding: 8px; color: {p['text2']}; }}
"""
