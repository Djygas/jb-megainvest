# -*- coding: utf-8 -*-
"""Главное окно JB MegaInvest v6.0 MEGA."""
from __future__ import annotations

import html
import logging
import os
import time
from typing import Any

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QFont, QIcon, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import APP_NAME, APP_TAGLINE, APP_TITLE, __version__
from ..ai_engines import AIEngineService
from ..forecast import ForecastEngine, ForecastResult
from ..llm_bridge import LLMBridge, fallback_explanation
from ..formatting import fmt_money, fmt_number, fmt_pct, fmt_ratio
from ..indicators import INDICATOR_GROUPS, count_display_indicators
from ..instruments import (
    ALL_INSTRUMENTS,
    CATEGORIES,
    CATEGORY_ORDER,
    DEFAULT_TICKER,
    Instrument,
    get_instrument,
    instrument_count,
    search_instruments,
)
from ..report import export_report, indicator_value
from ..resources import asset_path
from ..storage import Storage
from .dialogs import HelpDialog, HistoryDialog
from .dialogs_ai import AISettingsDialog, ExplainDialog, ReportAnalysisDialog
from .theme import PALETTE, apply_window_titlebar, build_qss, tone_style
from .widgets import Badge, Chip, FlowLayout, ForecastChart, MetricCard, make_divider
from .workers import TaskWorker

log = logging.getLogger(__name__)

PERIOD_OPTIONS: list[tuple[int, str]] = [
    (7, "7 торговых дней"),
    (14, "14 торговых дней"),
    (30, "30 торговых дней"),
    (60, "60 торговых дней"),
    (90, "90 торговых дней"),
]
COMPARE_DAYS = 30
COMPARE_COUNT = 5

TONE_TO_DIRECTION = {"bullish": "green", "bearish": "red", "neutral": "purple"}
NEWS_TONE = {"positive": "green", "negative": "red", "neutral": "orange", "mixed": "purple", "unknown": "unknown"}


# --------------------------------------------------------------------------- #
# Вспомогательные конструкторы виджетов
# --------------------------------------------------------------------------- #
def _make_card(title: str | None = None, *, margins: tuple[int, int, int, int] = (14, 12, 14, 12),
               spacing: int = 8, object_name: str = "card") -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName(object_name)
    lay = QVBoxLayout(frame)
    lay.setContentsMargins(*margins)
    lay.setSpacing(spacing)
    if title:
        lab = QLabel(title)
        lab.setObjectName("sectionTitle")
        lay.addWidget(lab)
    return frame, lay


def _badge_like(text: str, tone: str, *, font_pt: float = 9.0, padding: str = "3px 10px") -> QLabel:
    fg, bg, border = tone_style(tone)
    lab = QLabel(text)
    lab.setStyleSheet(
        f"QLabel {{ color: {fg}; background-color: {bg}; border: 1px solid {border}; "
        f"border-radius: 9px; padding: {padding}; font-weight: 700; font-size: {font_pt}pt; }}"
    )
    return lab


def _muted(text: str = "", *, tiny: bool = False, wrap: bool = False) -> QLabel:
    lab = QLabel(text)
    lab.setObjectName("tinyMuted" if tiny else "smallMuted")
    lab.setWordWrap(wrap)
    return lab


def _styled_table(headers: list[str], *, stretch_last: bool = True, row_height: int = 30) -> QTableWidget:
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectRows)
    table.setSelectionMode(QAbstractItemView.SingleSelection)
    table.setAlternatingRowColors(True)
    table.verticalHeader().setVisible(False)
    table.verticalHeader().setDefaultSectionSize(row_height)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
    table.horizontalHeader().setStretchLastSection(stretch_last)
    table.setShowGrid(False)
    table.setFocusPolicy(Qt.NoFocus)
    return table


def _table_item(text: str, *, align_right: bool = False, color: str | None = None) -> QTableWidgetItem:
    item = QTableWidgetItem(text)
    if align_right:
        item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
    if color:
        item.setForeground(QColor(color))
    return item


class MainWindow(QMainWindow):
    def __init__(self, storage: Storage | None = None, engine: ForecastEngine | None = None,
                 auto_start: bool = True) -> None:
        super().__init__()
        self.storage = storage or Storage()
        self.ai_service = AIEngineService(self.storage)
        self.llm_bridge = LLMBridge(self.storage)
        self.engine = engine or ForecastEngine(
            storage=self.storage, ai_service=self.ai_service, llm_bridge=self.llm_bridge,
        )
        self.settings = self.storage.load_settings()
        self.current_instrument: Instrument | None = None
        self.current_result: ForecastResult | None = None
        self.comparison_results: list[ForecastResult] = []
        self.comparison_failed: list[tuple[str, str]] = []
        self._busy = False
        self._active_task: dict[str, Any] | None = None
        self._pending: dict[str, Any] | None = None
        self._worker: TaskWorker | None = None
        self._close_requested = False
        self._loading_ui = True
        self._buttons: dict[str, QPushButton] = {}
        self._category_sections: list[tuple[QLabel, list[str]]] = []

        self.setWindowTitle(APP_TITLE)
        self.setMinimumSize(1120, 700)
        self._fit_screen()
        self._set_icon()
        self._build_ui()
        self._apply_settings_to_ui()
        self._setup_shortcuts()
        self._loading_ui = False

        self._clock_timer = QTimer(self)
        self._clock_timer.timeout.connect(self._update_clock)
        self._clock_timer.start(1000)
        self._update_clock()
        apply_window_titlebar(self, True)
        if auto_start and os.environ.get("JB_MEGA_NO_AUTOSTART") != "1":
            QTimer.singleShot(350, self._autostart)

    # ------------------------------------------------------------------ #
    # Инициализация окна
    # ------------------------------------------------------------------ #
    def _fit_screen(self) -> None:
        try:
            app = QApplication.instance()
            screen = app.primaryScreen() if app is not None else None
            if screen is not None:
                geo = screen.availableGeometry()
                w = min(1500, max(1120, geo.width() - 24))
                h = min(950, max(700, geo.height() - 24))
                self.resize(w, h)
                self.move(geo.x() + max(0, (geo.width() - w) // 2), geo.y() + max(0, (geo.height() - h) // 2))
                return
        except Exception:
            pass
        self.resize(1440, 900)

    def _set_icon(self) -> None:
        try:
            ico = asset_path("mega.ico")
            if ico.exists():
                self.setWindowIcon(QIcon(str(ico)))
        except Exception:
            pass

    def _apply_settings_to_ui(self) -> None:
        days = int(self.settings.get("days") or 30)
        idx = next((i for i, (d, _) in enumerate(PERIOD_OPTIONS) if d == days), 2)
        self.period_combo.setCurrentIndex(idx)
        cat = self.settings.get("compare_category") or ""
        if cat in CATEGORY_ORDER:
            self.compare_category.setCurrentText(cat)
        ticker = str(self.settings.get("last_ticker") or DEFAULT_TICKER)
        try:
            ins = get_instrument(ticker)
        except KeyError:
            ins = get_instrument(DEFAULT_TICKER)
        self.current_instrument = ins
        self._set_selected_button(ins.ticker)
        self._show_loading_state(ins, "Выберите «Построить прогноз» или нажмите F5 — расчёт начнётся автоматически.", loading=False)

    def _setup_shortcuts(self) -> None:
        QShortcut(QKeySequence("F5"), self, activated=lambda: self._refresh(force=True))
        QShortcut(QKeySequence("Ctrl+F"), self, activated=self._focus_search)
        QShortcut(QKeySequence("Ctrl+E"), self, activated=self._export_report)
        QShortcut(QKeySequence("Ctrl+H"), self, activated=self._open_history)
        QShortcut(QKeySequence("F1"), self, activated=self._open_help)

    # ------------------------------------------------------------------ #
    # Построение интерфейса
    # ------------------------------------------------------------------ #
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 8)
        root.setSpacing(8)
        root.addWidget(self._build_header())
        body = QHBoxLayout()
        body.setSpacing(8)
        body.addWidget(self._build_sidebar())
        body.addWidget(self._build_content(), 1)
        root.addLayout(body, 1)
        root.addWidget(self._build_status_bar())

    def _build_header(self) -> QFrame:
        frame = QFrame()
        frame.setObjectName("header")
        frame.setFixedHeight(64)
        lay = QHBoxLayout(frame)
        lay.setContentsMargins(14, 8, 14, 8)
        lay.setSpacing(10)
        self.logo_label = QLabel()
        self.logo_label.setFixedSize(42, 42)
        self.logo_label.setToolTip("Официальный логотип и ярлык JB INVEST")
        try:
            logo_file = asset_path("mega_logo_64.png")
            if logo_file.exists():
                self.logo_label.setPixmap(QPixmap(str(logo_file)).scaled(42, 42, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        except Exception:
            pass
        lay.addWidget(self.logo_label)
        titles = QVBoxLayout()
        titles.setSpacing(1)
        top = QHBoxLayout()
        top.setSpacing(8)
        title = QLabel("JB MegaInvest")
        title.setObjectName("appTitle")
        top.addWidget(title)
        tag = QLabel(APP_TAGLINE)
        tag.setObjectName("appTagline")
        top.addWidget(tag)
        top.addStretch(1)
        titles.addLayout(top)
        sub = QLabel("Официальный клиент JB INVEST · прогнозы Россия и Мир · 6 ML-моделей + квантильные сценарии · 50+ индикаторов")
        sub.setObjectName("appSubtitle")
        titles.addWidget(sub)
        lay.addLayout(titles)
        lay.addStretch(1)
        self.clock_label = QLabel("")
        self.clock_label.setObjectName("clockLabel")
        lay.addWidget(self.clock_label)
        self.ai_btn = QPushButton("AI · LLM")
        self.ai_btn.setObjectName("ghostButton")
        self.ai_btn.setCursor(Qt.PointingHandCursor)
        self.ai_btn.setToolTip("AI-движки (AI Pack), LLM-аналитика, API-ключ и пороги сценариев")
        self.ai_btn.clicked.connect(self._open_ai_settings)
        lay.addWidget(self.ai_btn)
        self.help_btn = QPushButton("Как пользоваться")
        self.help_btn.setObjectName("ghostButton")
        self.help_btn.setCursor(Qt.PointingHandCursor)
        self.help_btn.setToolTip("Краткая инструкция и описание метрик (F1)")
        self.help_btn.clicked.connect(self._open_help)
        lay.addWidget(self.help_btn)
        self.history_btn = QPushButton("История")
        self.history_btn.setObjectName("ghostButton")
        self.history_btn.setCursor(Qt.PointingHandCursor)
        self.history_btn.setToolTip("Последние прогнозы (Ctrl+H)")
        self.history_btn.clicked.connect(self._open_history)
        lay.addWidget(self.history_btn)
        self.refresh_btn = QPushButton("Обновить")
        self.refresh_btn.setObjectName("accentButton")
        self.refresh_btn.setCursor(Qt.PointingHandCursor)
        self.refresh_btn.setToolTip("Загрузить свежие данные и пересчитать прогноз (F5)")
        self.refresh_btn.clicked.connect(lambda: self._refresh(force=True))
        lay.addWidget(self.refresh_btn)
        return frame

    def _build_sidebar(self) -> QFrame:
        side = QFrame()
        side.setObjectName("sidebar")
        side.setFixedWidth(286)
        lay = QVBoxLayout(side)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(7)
        head = QHBoxLayout()
        title = QLabel("Инструменты")
        title.setObjectName("sectionTitle")
        head.addWidget(title)
        head.addStretch(1)
        head.addWidget(_muted(f"{instrument_count()}"))
        lay.addLayout(head)
        self.search_input = QLineEdit()
        self.search_input.setObjectName("searchInput")
        self.search_input.setPlaceholderText("Поиск: Сбербанк, BTC, золото…")
        self.search_input.setClearButtonEnabled(True)
        self.search_input.textChanged.connect(self._filter_instruments)
        lay.addWidget(self.search_input)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll_content = QWidget()
        self.scroll_layout = QVBoxLayout(self.scroll_content)
        self.scroll_layout.setContentsMargins(0, 0, 2, 0)
        self.scroll_layout.setSpacing(2)
        self._button_group = QButtonGroup(self)
        self._button_group.setExclusive(True)
        for cat in CATEGORY_ORDER:
            cat_label = QLabel(cat.upper())
            cat_label.setStyleSheet(
                f"color: {PALETTE['accent2']}; font-size: 7.8pt; font-weight: 800; letter-spacing: 0.7px; "
                f"padding: 8px 4px 3px 4px;"
            )
            self.scroll_layout.addWidget(cat_label)
            tickers: list[str] = []
            for ins in CATEGORIES[cat]:
                btn = QPushButton(ins.name)
                btn.setObjectName("instrumentButton")
                btn.setCheckable(True)
                btn.setFixedHeight(29)
                btn.setCursor(Qt.PointingHandCursor)
                btn.setToolTip(f"{ins.name} · {ins.ticker} · {ins.category}")
                btn.clicked.connect(lambda _checked=False, tk=ins.ticker: self._on_instrument_clicked(tk))
                self.scroll_layout.addWidget(btn)
                self._buttons[ins.ticker] = btn
                self._button_group.addButton(btn)
                tickers.append(ins.ticker)
            self._category_sections.append((cat_label, tickers))
        self.scroll_layout.addStretch(1)
        self.scroll.setWidget(self.scroll_content)
        lay.addWidget(self.scroll, 1)

        quick = QFrame()
        quick.setObjectName("quickPanel")
        qlay = QVBoxLayout(quick)
        qlay.setContentsMargins(8, 7, 8, 8)
        qlay.setSpacing(6)
        qtitle = QLabel("БЫСТРЫЕ ДЕЙСТВИЯ")
        qtitle.setStyleSheet(f"color: {PALETTE['gold']}; font-size: 7.8pt; font-weight: 800; letter-spacing: 0.6px;")
        qlay.addWidget(qtitle)
        grid = QGridLayout()
        grid.setSpacing(5)
        quick_items = [
            ("МосБиржа", lambda: self._open_ticker("IMOEX")),
            ("S&P 500", lambda: self._open_ticker("^GSPC")),
            ("Сравнить топ-5", self._on_quick_compare),
            ("Экспорт отчёта", self._export_report),
        ]
        for i, (text, cmd) in enumerate(quick_items):
            b = QPushButton(text)
            b.setObjectName("quickButton")
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(cmd)
            grid.addWidget(b, i // 2, i % 2)
        qlay.addLayout(grid)
        lay.addWidget(quick)
        return side

    def _build_content(self) -> QWidget:
        content = QWidget()
        lay = QVBoxLayout(content)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        lay.addWidget(self._build_hero())
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        lay.addWidget(self.tabs, 1)
        # Вкладка 1: Прогноз
        self.tab_forecast = QWidget()
        self._build_forecast_tab()
        self.tabs.addTab(self.tab_forecast, "📊  Прогноз")
        # Вкладка 2: Теханализ
        self.tab_technical = QWidget()
        t_lay = QVBoxLayout(self.tab_technical)
        t_lay.setContentsMargins(0, 0, 0, 0)
        self.tech_scroll = QScrollArea()
        self.tech_scroll.setWidgetResizable(True)
        self.tech_scroll.setFrameShape(QFrame.NoFrame)
        t_lay.addWidget(self.tech_scroll)
        self.tabs.addTab(self.tab_technical, "📈  Теханализ")
        # Вкладка 3: Риски
        self.tab_risk = QWidget()
        r_lay = QVBoxLayout(self.tab_risk)
        r_lay.setContentsMargins(0, 0, 0, 0)
        self.risk_scroll = QScrollArea()
        self.risk_scroll.setWidgetResizable(True)
        self.risk_scroll.setFrameShape(QFrame.NoFrame)
        r_lay.addWidget(self.risk_scroll)
        self.tabs.addTab(self.tab_risk, "⚠️  Риски")
        # Вкладка 4: Сравнение
        self.tab_compare = QWidget()
        self._build_compare_tab()
        self.tabs.addTab(self.tab_compare, "📋  Сравнение")
        # Вкладка 5: Аналитика
        self.tab_analytics = QWidget()
        a_lay = QVBoxLayout(self.tab_analytics)
        a_lay.setContentsMargins(0, 0, 0, 0)
        self.analytics_scroll = QScrollArea()
        self.analytics_scroll.setWidgetResizable(True)
        self.analytics_scroll.setFrameShape(QFrame.NoFrame)
        a_lay.addWidget(self.analytics_scroll)
        self.tabs.addTab(self.tab_analytics, "📰  Аналитика")
        self.tabs.currentChanged.connect(self._on_tab_changed)
        self._populate_placeholder_panels()
        return content

    def _build_hero(self) -> QFrame:
        hero = QFrame()
        hero.setObjectName("heroCard")
        hero.setMinimumHeight(124)
        lay = QVBoxLayout(hero)
        lay.setContentsMargins(16, 10, 16, 10)
        lay.setSpacing(6)
        # Строка 1: имя, тикер, категория — цена, изменение
        row1 = QHBoxLayout()
        row1.setSpacing(8)
        self.name_label = QLabel("Выберите инструмент")
        self.name_label.setObjectName("heroName")
        row1.addWidget(self.name_label)
        self.ticker_chip = QLabel("")
        self.ticker_chip.setObjectName("heroTicker")
        row1.addWidget(self.ticker_chip)
        self.cat_label = QLabel("")
        self.cat_label.setObjectName("smallMuted")
        row1.addWidget(self.cat_label)
        row1.addStretch(1)
        self.price_label = QLabel("—")
        self.price_label.setObjectName("heroPrice")
        row1.addWidget(self.price_label)
        self.change_label = QLabel("")
        row1.addWidget(self.change_label)
        lay.addLayout(row1)
        # Строка 2: бейджи
        self.hero_row2 = QHBoxLayout()
        self.hero_row2.setSpacing(7)
        self.signal_badge = Badge("—", "info")
        self.ret_badge = Badge("—", "info")
        self.target_badge = Badge("Цель: —", "gold")
        self.conf_badge = Badge("Уверенность: —", "info")
        self.trend_badge = Badge("Тренд: —", "info")
        self.mtf_badge = Badge("MTF: —", "info")
        for w in (self.signal_badge, self.ret_badge, self.target_badge, self.conf_badge, self.trend_badge, self.mtf_badge):
            self.hero_row2.addWidget(w)
        self.hero_row2.addStretch(1)
        lay.addLayout(self.hero_row2)
        # Строка 3: источник/модели
        self.meta_label = QLabel("")
        self.meta_label.setObjectName("smallMuted")
        self.meta_label.setWordWrap(True)
        lay.addWidget(self.meta_label)
        return hero

    def _build_forecast_tab(self) -> None:
        lay = QVBoxLayout(self.tab_forecast)
        lay.setContentsMargins(10, 8, 10, 10)
        lay.setSpacing(6)
        controls = QHBoxLayout()
        controls.setSpacing(8)
        lab = QLabel("Период прогноза:")
        lab.setObjectName("mutedLabel")
        controls.addWidget(lab)
        self.period_combo = QComboBox()
        self.period_combo.addItems([label for _, label in PERIOD_OPTIONS])
        self.period_combo.setCurrentIndex(2)
        self.period_combo.setMinimumWidth(172)
        self.period_combo.setToolTip("Горизонт прогноза в торговых днях")
        self.period_combo.currentIndexChanged.connect(self._on_period_changed)
        controls.addWidget(self.period_combo)
        self.run_btn = QPushButton("🚀  Построить прогноз")
        self.run_btn.setObjectName("primaryButton")
        self.run_btn.setCursor(Qt.PointingHandCursor)
        self.run_btn.setToolTip("Пересчитать прогноз для выбранного инструмента и периода")
        self.run_btn.clicked.connect(lambda: self._run_forecast(force=False))
        controls.addWidget(self.run_btn)
        controls.addStretch(1)
        self.hint_label = QLabel("F5 — обновить данные")
        self.hint_label.setObjectName("smallMuted")
        self.hint_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        controls.addWidget(self.hint_label, 1)
        lay.addLayout(controls)
        # Прогресс
        prog_row = QHBoxLayout()
        prog_row.setSpacing(8)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(6)
        self.progress_bar.setMaximumWidth(320)
        prog_row.addWidget(self.progress_bar)
        self.progress_label = QLabel("")
        self.progress_label.setObjectName("smallMuted")
        prog_row.addWidget(self.progress_label, 1)
        lay.addLayout(prog_row)
        self.progress_bar.setVisible(False)
        # Карточка графика
        self.chart_card = QFrame()
        self.chart_card.setObjectName("card")
        c_lay = QVBoxLayout(self.chart_card)
        c_lay.setContentsMargins(6, 6, 6, 6)
        self.chart = ForecastChart()
        self.chart.setMinimumHeight(280)
        c_lay.addWidget(self.chart)
        lay.addWidget(self.chart_card, 1)
        # Панель «Сценарии и вероятности» + кнопка «Почему такой прогноз?» (v6.0)
        self.scenario_card = QFrame()
        self.scenario_card.setObjectName("card")
        sc_lay = QVBoxLayout(self.scenario_card)
        sc_lay.setContentsMargins(12, 8, 12, 8)
        sc_lay.setSpacing(6)
        sc_head = QHBoxLayout()
        sc_head.setSpacing(8)
        sc_title = QLabel("Сценарии и вероятности")
        sc_title.setObjectName("sectionTitle")
        sc_head.addWidget(sc_title)
        self.ai_status_label = QLabel("")
        self.ai_status_label.setObjectName("tinyMuted")
        sc_head.addWidget(self.ai_status_label)
        sc_head.addStretch(1)
        self.why_btn = QPushButton("Почему такой прогноз?")
        self.why_btn.setObjectName("ghostButton")
        self.why_btn.setCursor(Qt.PointingHandCursor)
        self.why_btn.setToolTip("Объяснение прогноза: через LLM (если настроен) или локальный расчётный текст")
        self.why_btn.setEnabled(False)
        self.why_btn.clicked.connect(self._on_why_clicked)
        sc_head.addWidget(self.why_btn)
        sc_lay.addLayout(sc_head)
        self.scenario_flow = FlowLayout(h_spacing=8, v_spacing=6)
        sc_lay.addLayout(self.scenario_flow)
        lay.addWidget(self.scenario_card)
        self._populate_scenarios(None)

    def _build_compare_tab(self) -> None:
        lay = QVBoxLayout(self.tab_compare)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)
        controls = QHBoxLayout()
        controls.setSpacing(8)
        lab = QLabel("Категория:")
        lab.setObjectName("mutedLabel")
        controls.addWidget(lab)
        self.compare_category = QComboBox()
        self.compare_category.addItems(CATEGORY_ORDER)
        self.compare_category.setMinimumWidth(200)
        self.compare_category.currentIndexChanged.connect(self._on_compare_category_changed)
        controls.addWidget(self.compare_category)
        self.compare_btn = QPushButton("📊  Сравнить топ-5")
        self.compare_btn.setObjectName("purpleButton")
        self.compare_btn.setCursor(Qt.PointingHandCursor)
        self.compare_btn.setToolTip("Построить прогноз на 30 торговых дней для первых 5 активов категории")
        self.compare_btn.clicked.connect(self._start_comparison)
        controls.addWidget(self.compare_btn)
        self.compare_hint = QLabel(f"Горизонт {COMPARE_DAYS} торг. дней · облегчённый режим · ~20–30 с")
        self.compare_hint.setObjectName("smallMuted")
        self.compare_hint.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.compare_hint.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.compare_hint.setMinimumWidth(0)
        controls.addWidget(self.compare_hint, 1)
        lay.addLayout(controls)
        prog_row = QHBoxLayout()
        self.compare_progress = QProgressBar()
        self.compare_progress.setRange(0, 100)
        self.compare_progress.setTextVisible(False)
        self.compare_progress.setFixedHeight(6)
        self.compare_progress.setMaximumWidth(320)
        self.compare_progress.setVisible(False)
        prog_row.addWidget(self.compare_progress)
        self.compare_status = QLabel("")
        self.compare_status.setObjectName("smallMuted")
        prog_row.addWidget(self.compare_status, 1)
        lay.addLayout(prog_row)
        self.compare_scroll = QScrollArea()
        self.compare_scroll.setWidgetResizable(True)
        self.compare_scroll.setFrameShape(QFrame.NoFrame)
        lay.addWidget(self.compare_scroll, 1)
        self._set_compare_placeholder("Выберите категорию и нажмите «Сравнить топ-5».\n"
                                      "Программа оценит первые 5 активов категории и построит рейтинг по прогнозу.")

    def _build_status_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("statusBar")
        bar.setFixedHeight(30)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(12, 3, 12, 3)
        self.status_label = QLabel("✅ Готов к работе. Выберите инструмент слева — прогноз построится автоматически.")
        self.status_label.setObjectName("smallMuted")
        self.status_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.status_label.setMinimumWidth(0)
        lay.addWidget(self.status_label, 1)
        self.ml_label = QLabel("ML: ожидание")
        self.ml_label.setStyleSheet(f"color: {PALETTE['accent2']}; font-size: 8pt;")
        lay.addWidget(self.ml_label)
        return bar

    # ------------------------------------------------------------------ #
    # Часы, поиск, выбор инструмента
    # ------------------------------------------------------------------ #
    def _update_clock(self) -> None:
        self.clock_label.setText(time.strftime("%d.%m.%Y  %H:%M:%S"))

    def _focus_search(self) -> None:
        self.search_input.setFocus()
        self.search_input.selectAll()

    def _filter_instruments(self, text: str) -> None:
        q = text.strip().lower()
        if not q:
            matched = None
        else:
            matched = {ins.ticker for ins in search_instruments(q)}
        for ticker, btn in self._buttons.items():
            btn.setVisible(True if matched is None else ticker in matched)
        for label, tickers in self._category_sections:
            label.setVisible(True if matched is None else any(t in matched for t in tickers))

    def _set_selected_button(self, ticker: str) -> None:
        btn = self._buttons.get(ticker)
        if btn is not None:
            btn.setChecked(True)
            try:
                self.scroll.ensureWidgetVisible(btn, 0, 60)
            except Exception:
                pass

    def _selected_days(self) -> int:
        idx = self.period_combo.currentIndex()
        return PERIOD_OPTIONS[idx][0] if 0 <= idx < len(PERIOD_OPTIONS) else 30

    def _on_instrument_clicked(self, ticker: str) -> None:
        self._open_ticker(ticker)

    def _open_ticker(self, ticker: str) -> None:
        try:
            ins = get_instrument(ticker)
        except KeyError:
            return
        self.tabs.setCurrentIndex(0)
        self._select_instrument(ins, force=False, manual=True)

    def _select_instrument(self, ins: Instrument, *, force: bool = False, manual: bool = True) -> None:
        same = bool(self.current_instrument and self.current_instrument.ticker == ins.ticker)
        self.current_instrument = ins
        self._set_selected_button(ins.ticker)
        self.settings = self.storage.save_settings({"last_ticker": ins.ticker, "days": self._selected_days()})
        if ins.category in CATEGORY_ORDER:
            self.compare_category.setCurrentText(ins.category)
        if manual or not same:
            self.current_result = None
            self._populate_placeholder_panels()
        days = self._selected_days()
        self._show_loading_state(ins, "Обновление данных и пересчёт прогноза…" if force else "Загрузка данных, индикаторов и обучение 6 ML-моделей…")
        title = f"{APP_NAME} {APP_TAGLINE} — {ins.name} ({ins.ticker})"
        self.setWindowTitle(title)
        self._start_forecast(ins, days=days, force=force)

    def _on_period_changed(self, _index: int) -> None:
        if self._loading_ui:
            return
        days = self._selected_days()
        self.settings = self.storage.save_settings({"days": days})
        if self.current_instrument is not None:
            self._run_forecast(force=False)

    def _run_forecast(self, *, force: bool = False) -> None:
        ins = self.current_instrument
        if ins is None:
            self.status_label.setText("⚠️ Сначала выберите инструмент слева.")
            return
        days = self._selected_days()
        self.current_result = None
        self._show_loading_state(ins, f"Пересчёт прогноза на {days} торговых дней…")
        self._start_forecast(ins, days=days, force=force)

    def _refresh(self, *, force: bool = True) -> None:
        ins = self.current_instrument
        if ins is None:
            return
        self._select_instrument(ins, force=force, manual=False)

    # ------------------------------------------------------------------ #
    # Фоновые задачи
    # ------------------------------------------------------------------ #
    def _set_busy_ui(self, busy: bool) -> None:
        self.run_btn.setEnabled(not busy)
        self.compare_btn.setEnabled(not busy)
        self.refresh_btn.setEnabled(not busy)
        self.period_combo.setEnabled(not busy)
        self.ai_btn.setEnabled(not busy)
        if hasattr(self, "why_btn"):
            self.why_btn.setEnabled((not busy) and self.current_result is not None)

    def _start_forecast(self, ins: Instrument, *, days: int, force: bool) -> None:
        include_news = bool(self.settings.get("load_news", True))

        def job(progress_cb) -> ForecastResult:
            return self.engine.forecast(
                ins, days=days, include_news=include_news, force_refresh=force, progress=progress_cb,
            )

        self._submit_task({"kind": "forecast", "instrument": ins, "days": days}, job)

    def _start_comparison(self) -> None:
        category = self.compare_category.currentText()
        if category not in CATEGORIES:
            return
        self.compare_progress.setVisible(True)
        self.compare_progress.setValue(0)
        self.compare_status.setStyleSheet("")
        self.compare_status.setText("Подготовка сравнения…")
        self._set_compare_placeholder("⏳ Сравнение активов… Это может занять 15–25 секунд.")

        def job(progress_cb) -> dict[str, Any]:
            items = CATEGORIES[category][:COMPARE_COUNT]
            results: list[ForecastResult] = []
            failed: list[tuple[str, str]] = []
            n = max(1, len(items))
            for i, ins in enumerate(items):
                progress_cb(f"Сравнение {i + 1}/{len(items)}: {ins.name}…", int(3 + 92 * i / n))
                try:
                    res = self.engine.forecast(ins, days=COMPARE_DAYS, fast=True, include_news=False,
                                               include_backtest=False, force_refresh=False, include_ai=False)
                    results.append(res)
                except Exception as exc:  # noqa: BLE001
                    log.warning("Сравнение: %s не оценён: %s", ins.ticker, exc)
                    failed.append((ins.name, str(exc)[:100]))
            if not results:
                detail = "; ".join(f"{n}: {e}" for n, e in failed[:2]) or "нет данных"
                raise RuntimeError(f"Не удалось построить сравнение: {detail}")
            results.sort(key=lambda r: r.total_return_pct, reverse=True)
            return {"category": category, "results": results, "failed": failed}

        self._submit_task({"kind": "compare", "category": category}, job)

    def _submit_task(self, meta: dict[str, Any], fn) -> None:
        if self._busy:
            self._pending = {"meta": meta, "fn": fn}
            target = meta.get("instrument")
            if target is not None:
                self.status_label.setText(f"⏳ Завершается текущий расчёт — затем будет запущен анализ: {target.name}…")
            else:
                self.status_label.setText(f"⏳ Завершается текущий расчёт — затем сравнение категории «{meta.get('category')}»…")
            return
        self._begin_task(meta, fn)

    def _begin_task(self, meta: dict[str, Any], fn) -> None:
        self._busy = True
        self._active_task = meta
        self._set_busy_ui(True)
        kind = meta.get("kind")
        if kind == "forecast":
            ins: Instrument = meta["instrument"]
            self.progress_bar.setVisible(True)
            self.progress_bar.setValue(2)
            self.progress_label.setStyleSheet(f"color: {PALETTE['text2']}; font-size: 8pt;")
            self.progress_label.setText("Подготовка…")
            self.chart.set_loading(f"Подготовка: {ins.name}…", 2)
            self.status_label.setText(f"⏳ {ins.name}: подготовка к расчёту…")
            self.ml_label.setText("ML: вычисление…")
            self.ml_label.setStyleSheet(f"color: {PALETTE['orange']}; font-size: 8pt;")
        elif kind == "explain":
            self.status_label.setText("⏳ LLM готовит объяснение прогноза…")
            self.ml_label.setText("LLM: объяснение…")
            self.ml_label.setStyleSheet(f"color: {PALETTE['orange']}; font-size: 8pt;")
        else:
            self.compare_progress.setVisible(True)
            self.compare_progress.setValue(2)
            self.compare_status.setText("Запуск сравнения…")
            self.status_label.setText(f"⏳ Сравнение активов: {meta.get('category')}…")
            self.ml_label.setText("ML: сравнение…")
            self.ml_label.setStyleSheet(f"color: {PALETTE['orange']}; font-size: 8pt;")

        worker = TaskWorker(fn, self)
        worker.progress.connect(self._on_progress)
        worker.succeeded.connect(lambda result, m=meta, w=worker: self._on_task_success(w, m, result))
        worker.failed.connect(lambda message, m=meta, w=worker: self._on_task_failed(w, m, message))
        worker.finished.connect(worker.deleteLater)
        self._worker = worker
        worker.start()

    def _on_progress(self, message: str, pct: int) -> None:
        meta = self._active_task or {}
        if meta.get("kind") == "compare":
            self.compare_progress.setValue(int(pct))
            self.compare_status.setText(f"{pct}% · {message}")
        else:
            self.progress_bar.setValue(int(pct))
            self.progress_label.setText(f"{pct}% · {message}")
            self.chart.set_progress(message, pct)
        self.status_label.setText(f"⏳ {message}")

    def _finish_task_common(self) -> None:
        self._busy = False
        self._active_task = None
        self._worker = None
        self._set_busy_ui(False)

    def _on_task_success(self, worker: TaskWorker, meta: dict[str, Any], result: Any) -> None:
        self._finish_task_common()
        kind = meta.get("kind")
        if kind == "forecast":
            ins: Instrument = meta["instrument"]
            self.progress_bar.setVisible(False)
            # Показываем результат, только если пользователь всё ещё ожидает этот инструмент.
            if self.current_instrument is not None and self.current_instrument.ticker == ins.ticker:
                self._apply_result(result)
        elif kind == "compare":
            self.compare_progress.setVisible(False)
            self.compare_status.setText("")
            self._apply_comparison(result)
        elif kind == "explain":
            self.ml_label.setText("LLM: готово")
            self.ml_label.setStyleSheet(f"color: {PALETTE['green']}; font-size: 8pt;")
            payload = result if isinstance(result, dict) else {"ok": False, "source": "fallback", "text": str(result)}
            ExplainDialog(payload, self).exec()
            if self.current_result is not None:
                self.status_label.setText(
                    f"✅ {self.current_result.name}: {self.current_result.signal} · {fmt_pct(self.current_result.total_return_pct)}"
                )
        self._continue_pending()

    def _on_task_failed(self, worker: TaskWorker, meta: dict[str, Any], message: str) -> None:
        self._finish_task_common()
        kind = meta.get("kind")
        if kind == "forecast":
            ins: Instrument = meta["instrument"]
            self.progress_bar.setVisible(False)
            if self.current_instrument is not None and self.current_instrument.ticker == ins.ticker:
                self._show_error_state(ins, message)
        elif kind == "compare":
            self.compare_progress.setVisible(False)
            self.compare_status.setText("")
            self.compare_status.setStyleSheet(f"color: {PALETTE['red']}; font-size: 8pt;")
            self.compare_status.setText(f"Ошибка: {message[:140]}")
            self._set_compare_placeholder(f"❌ Не удалось построить сравнение.\n\n{message}")
            self.status_label.setText(f"❌ Сравнение не выполнено: {message[:160]}")
        elif kind == "explain":
            r = meta.get("result") or self.current_result
            fallback_text = fallback_explanation(r) if r is not None else "Объяснение недоступно: прогноз не найден."
            payload = {"ok": False, "source": "fallback", "reason": "llm_unavailable",
                       "error": message[:160], "text": fallback_text}
            self.ml_label.setText("LLM: недоступен — расчётное объяснение")
            self.ml_label.setStyleSheet(f"color: {PALETTE['orange']}; font-size: 8pt;")
            ExplainDialog(payload, self).exec()
        self._continue_pending()

    def _continue_pending(self) -> None:
        if self._close_requested:
            QTimer.singleShot(0, self.close)
            return
        if self._pending is not None:
            nxt = self._pending
            self._pending = None
            QTimer.singleShot(0, lambda: self._begin_task(nxt["meta"], nxt["fn"]))

    # ------------------------------------------------------------------ #
    # Состояния Hero-карточки
    # ------------------------------------------------------------------ #
    def _show_loading_state(self, ins: Instrument, meta_text: str, *, loading: bool = True) -> None:
        if loading:
            self.chart.set_loading("Подготовка к расчёту…", 0)
        else:
            self.chart.set_idle()
        self.name_label.setText(ins.name)
        self.ticker_chip.setText(ins.ticker)
        self.cat_label.setText(f"·  {ins.category}")
        self.price_label.setText("…")
        self.change_label.setText("")
        self.signal_badge.setVisible(True)
        self.signal_badge.set_badge("РАСЧЁТ…", "info")
        self.ret_badge.setVisible(False)
        self.target_badge.setVisible(False)
        self.conf_badge.setVisible(False)
        self.trend_badge.setVisible(False)
        self.mtf_badge.setVisible(False)
        self.meta_label.setStyleSheet("")
        self.meta_label.setText(meta_text)
        self.hint_label.setText("Загрузка и расчёт…")
        self._populate_scenarios(None, "Сценарии и вероятности появятся после расчёта.")

    def _show_error_state(self, ins: Instrument, message: str) -> None:
        log.warning("Ошибка прогноза для %s (%s): %s", ins.name, ins.ticker, message)
        self.current_result = None
        self.chart.set_error(message)
        self.name_label.setText(ins.name)
        self.ticker_chip.setText(ins.ticker)
        self.cat_label.setText(f"·  {ins.category}")
        self.price_label.setText("—")
        self.change_label.setText("")
        self.signal_badge.setVisible(True)
        self.signal_badge.set_badge("НЕТ ДАННЫХ", "red")
        for w in (self.ret_badge, self.target_badge, self.conf_badge, self.trend_badge, self.mtf_badge):
            w.setVisible(False)
        self.meta_label.setStyleSheet(f"color: {PALETTE['red']};")
        self.meta_label.setText(f"❌ {message}")
        self.progress_label.setStyleSheet(f"color: {PALETTE['red']}; font-size: 8pt;")
        self.progress_label.setText("Ошибка расчёта · подробности на графике")
        self.hint_label.setText("F5 — повторить")
        self.status_label.setText(f"❌ {message[:200]}")
        self.ml_label.setText("ML: ошибка")
        self.ml_label.setStyleSheet(f"color: {PALETTE['red']}; font-size: 8pt;")
        self._populate_scenarios(None, "Сценарии и вероятности недоступны: прогноз не построен.")
        self._populate_error_panels(ins, message)

    def _apply_result(self, r: ForecastResult) -> None:
        self.current_result = r
        cur = r.currency
        self.name_label.setText(r.name)
        self.ticker_chip.setText(r.ticker)
        self.cat_label.setText(f"·  {r.instrument.category}")
        hero_digits = 2 if r.current_price >= 100 else (4 if r.current_price >= 0.01 else 6)
        self.price_label.setText(fmt_money(r.current_price, cur, hero_digits))
        self.change_label.setObjectName("heroChangeUp" if r.change_pct >= 0 else "heroChangeDown")
        self.change_label.style().unpolish(self.change_label)
        self.change_label.style().polish(self.change_label)
        self.change_label.setText(f"{fmt_pct(r.change_pct)} за день")

        self.signal_badge.setVisible(True)
        self.signal_badge.set_badge(r.signal, r.signal_key)
        for w in (self.ret_badge, self.target_badge, self.conf_badge, self.trend_badge, self.mtf_badge):
            w.setVisible(True)
        self.ret_badge.set_badge(f"{fmt_pct(r.total_return_pct)} · {r.horizon} торг. дн.", "green" if r.total_return_pct >= 0 else "red")
        self.target_badge.set_badge(f"p50: {fmt_money(r.target_price, cur)}", "gold")
        conf_tone = "teal" if r.confidence >= 70 else ("neutral_info" if r.confidence >= 45 else "orange")
        self.conf_badge.set_badge(f"Уверенность: {r.confidence:.0f}%", conf_tone)
        trend_tone = "teal" if r.trend_label == "Восходящий" else ("red" if r.trend_label == "Нисходящий" else "neutral_info")
        self.trend_badge.set_badge(f"Тренд: {r.trend_label}", trend_tone)
        self.mtf_badge.set_badge(f"MTF: {r.mtf.get('verdict', '—')}", r.mtf.get("color_key", "orange"))

        bt_acc = (r.backtest or {}).get("direction_accuracy")
        bt_text = f" · Бэктест: {bt_acc:.0f}%" if bt_acc is not None else ""
        base_ok = sum(1 for m in r.models if m.get("ok") and not m.get("external"))
        ai_ok_n = sum(1 for m in r.models if m.get("ok") and m.get("external"))
        ai_meta = f" + AI: {ai_ok_n}" if ai_ok_n else ""
        stale_text = " · ⚠ данные из кэша" if r.stale else ""
        self.meta_label.setStyleSheet("")
        self.meta_label.setText(
            f"Источник: {r.source} · данные на {r.data_date}{stale_text} · моделей: {base_ok}{ai_meta} + квантильная · "
            f"признаков: {r.feature_count}{bt_text} · обновлено {r.generated_at[11:16]}"
        )
        self.hint_label.setText(f"Расчёт: {r.elapsed_sec:.1f} с")

        self.chart.set_result(r)
        self._populate_technical(r)
        self._populate_risk(r)
        self._populate_analytics(r)
        self._populate_scenarios(r)
        self.progress_label.setStyleSheet(f"color: {PALETTE['muted']}; font-size: 8pt;")
        self.progress_label.setText(
            f"Готово за {r.elapsed_sec:.1f} с · прогноз на {r.horizon} торговых дней · наведите курсор на график для деталей по дням"
        )
        prob_up_val = ((r.scenarios or {}).get("probabilities") or {}).get("prob_up")
        prob_txt = f" · P(рост) ≈ {float(prob_up_val):.0f}%" if prob_up_val is not None else ""
        self.status_label.setText(
            f"✅ {r.name}: {r.signal} · {fmt_pct(r.total_return_pct)} за {r.horizon} торг. дн. · уверенность {r.confidence:.0f}%{prob_txt}"
        )
        self.ml_label.setText(f"ML: {base_ok} моделей{ai_meta} + сценарии · {r.feature_count} признаков · {r.elapsed_sec:.1f} с")
        self.ml_label.setStyleSheet(f"color: {PALETTE['green']}; font-size: 8pt;")
        try:
            self.storage.append_history(r.history_entry())
        except Exception:
            pass
        self.settings = self.storage.save_settings({"last_ticker": r.ticker, "days": r.horizon})
        self.setWindowTitle(f"{APP_NAME} {APP_TAGLINE} — {r.name} ({r.ticker})")
        log.info("Прогноз готов: %s (%s), %s дн., %s, %+.2f%%, уверенность %.0f%%, источник %s, %.1f с",
                 r.name, r.ticker, r.horizon, r.signal, r.total_return_pct, r.confidence, r.source, r.elapsed_sec)

    # ------------------------------------------------------------------ #
    # Сценарии, AI-статус, «Почему такой прогноз?», AI/LLM-настройки
    # ------------------------------------------------------------------ #
    @staticmethod
    def _scenario_hint(key: str, _level: float = 0.0) -> str:
        return {
            "stress": "≈5% исходов ниже этого уровня",
            "pessimistic": "≈25% исходов ниже этого уровня",
            "central": "медиана распределения",
            "optimistic": "≈25% исходов выше этого уровня",
        }.get(key, "расчётный квантиль распределения")

    def _update_ai_status_label(self, r: ForecastResult | None = None) -> None:
        if not self.ai_service.available():
            self.ai_status_label.setText("AI Pack не установлен (опционально) · 6 ML + квантильная модель")
            return
        if r is not None:
            ext = r.external_engines or []
            if ext:
                parts: list[str] = []
                for e in ext:
                    short = str(e.get("short_label") or e.get("label") or e.get("key"))
                    if e.get("ok"):
                        w = float(e.get("weight") or 0.0) * 100.0
                        parts.append(f"{short}: вес {w:.0f}%" if w > 0 else f"{short}: гейт не пройден (вес 0)")
                    else:
                        parts.append(f"{short}: недоступен")
                self.ai_status_label.setText("AI: " + " · ".join(parts))
                return
            enabled = bool(self.storage.load_settings().get("ai_engines_enabled", True))
            self.ai_status_label.setText(
                "AI Pack установлен · движки выключены в настройках" if not enabled
                else "AI Pack установлен · AI-движки не использованы для этого горизонта"
            )
            return
        self.ai_status_label.setText("AI Pack установлен · движки подключатся при расчёте")

    def _populate_scenarios(self, r: ForecastResult | None,
                            placeholder: str = "Сценарии и вероятности появятся после построения прогноза.") -> None:
        self.scenario_flow.clear()
        self.why_btn.setEnabled(r is not None and not self._busy)
        if r is None:
            lab = _muted(placeholder)
            lab.setWordWrap(True)
            self.scenario_flow.addWidget(lab)
            self.ai_status_label.setText("")
            return
        sc = r.scenarios or {}
        cur = r.currency
        digits = 2 if r.current_price >= 10 else 4 if r.current_price >= 1 else 6
        cards = sc.get("cards") or []
        for c in cards:
            tile = QFrame()
            tile.setStyleSheet(
                f"QFrame {{ background-color: {PALETTE['panel3']}; border: 1px solid {PALETTE['border']}; border-radius: 8px; }}"
            )
            tile.setMinimumWidth(152)
            tile.setMaximumWidth(195)
            tl = QVBoxLayout(tile)
            tl.setContentsMargins(9, 5, 9, 6)
            tl.setSpacing(1)
            title = QLabel(str(c.get("label", "—")))
            title.setStyleSheet(
                f"color: {PALETTE['muted']}; font-size: 7.6pt; font-weight: 700; background: transparent; border: none;"
            )
            tl.addWidget(title)
            price = QLabel(fmt_money(c.get("price"), cur, digits))
            price.setStyleSheet(
                f"color: {PALETTE['gold']}; font-size: 10.5pt; font-weight: 800; background: transparent; border: none;"
            )
            tl.addWidget(price)
            ret = float(c.get("return_pct") or 0.0)
            ret_lab = QLabel(fmt_pct(ret))
            ret_lab.setStyleSheet(
                f"color: {PALETTE['green'] if ret >= 0 else PALETTE['red']}; font-size: 9pt; font-weight: 700; "
                f"background: transparent; border: none;"
            )
            tl.addWidget(ret_lab)
            hint = QLabel(self._scenario_hint(str(c.get("key")), float(c.get("level") or 0.0)))
            hint.setStyleSheet(f"color: {PALETTE['muted']}; font-size: 7.4pt; background: transparent; border: none;")
            tl.addWidget(hint)
            self.scenario_flow.addWidget(tile)
        probs = sc.get("probabilities") or {}
        thresholds = sc.get("thresholds") or {}
        up_x = float(probs.get("up_pct", thresholds.get("up_pct", 10.0)))
        down_y = float(probs.get("down_pct", thresholds.get("down_pct", 10.0)))
        if probs:
            pu = float(probs.get("prob_up", 50.0))
            pux = float(probs.get("prob_up_threshold", 0.0))
            pdn = float(probs.get("prob_down_threshold", 0.0))
            tone_up = "green" if pu >= 55 else ("orange" if pu >= 45 else "red")
            self.scenario_flow.addWidget(_badge_like(f"P(рост) ≈ {pu:.0f}%", tone_up, font_pt=8.5, padding="3px 9px"))
            self.scenario_flow.addWidget(_badge_like(f"P(рост > +{up_x:g}%) ≈ {pux:.0f}%", "green", font_pt=8.5, padding="3px 9px"))
            self.scenario_flow.addWidget(_badge_like(f"P(снижение > {down_y:g}%) ≈ {pdn:.0f}%", "red", font_pt=8.5, padding="3px 9px"))
        dd = sc.get("drawdown") or {}
        dd_key = f"dd_{int(round(down_y))}pct"
        if dd.get(dd_key) is not None:
            self.scenario_flow.addWidget(_badge_like(
                f"P(просадка > {down_y:g}%) ≈ {float(dd[dd_key]):.0f}%", "orange", font_pt=8.5, padding="3px 9px"
            ))
        cal = sc.get("calibration") or {}
        if cal.get("available"):
            cov = float(cal.get("coverage_95") or 0.0)
            tone_cov = "blue" if abs(cov - 95.0) <= 8.0 else "orange"
            self.scenario_flow.addWidget(_badge_like(f"Покрытие 95% OOF: {cov:.1f}%", tone_cov, font_pt=8.5, padding="3px 9px"))
        self._update_ai_status_label(r)

    def _on_why_clicked(self) -> None:
        r = self.current_result
        if r is None:
            self.status_label.setText("⚠️ Сначала постройте прогноз.")
            return
        if self._busy:
            return
        if not self.llm_bridge.is_configured():
            payload = {"ok": False, "source": "fallback", "reason": "llm_not_configured",
                       "text": fallback_explanation(r)}
            ExplainDialog(payload, self).exec()
            return

        def job(progress_cb) -> dict[str, Any]:
            progress_cb("LLM: подготовка объяснения прогноза…", 30)
            return self.llm_bridge.explain_forecast(r)

        self._submit_task({"kind": "explain", "result": r}, job)

    def _open_ai_settings(self) -> None:
        if self._busy:
            self.status_label.setText("⏳ Дождитесь завершения текущего расчёта, затем откройте настройки AI · LLM.")
            return
        dlg = AISettingsDialog(self.storage, self.ai_service, self.llm_bridge, self)
        dlg.exec()
        self.settings = self.storage.load_settings()
        self._update_ai_status_label(self.current_result)
        self.status_label.setText(
            "✅ Настройки AI · LLM сохранены. Для пересчёта сценариев/движков нажмите «Построить прогноз» или F5."
        )

    def _open_report_analysis(self) -> None:
        if self._busy:
            self.status_label.setText("⏳ Дождитесь завершения текущего расчёта.")
            return
        dlg = ReportAnalysisDialog(self.llm_bridge, self)
        dlg.exec()

    # ------------------------------------------------------------------ #
    # Заглушки / ошибки для вкладок
    # ------------------------------------------------------------------ #
    def _brand_pixmap(self, name: str, size: int) -> QLabel | None:
        """Небольшой официальный логотип JB INVEST для заглушек, справки и историй."""
        try:
            path = asset_path(name)
            if not path.exists():
                return None
            pm = QPixmap(str(path))
            if pm.isNull():
                return None
            lab = QLabel()
            lab.setPixmap(pm.scaled(size, size, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            lab.setAlignment(Qt.AlignCenter)
            return lab
        except Exception:
            return None

    def _placeholder_widget(self, text: str) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(20, 30, 20, 30)
        lay.setSpacing(10)
        logo = self._brand_pixmap("jb_invest_logo_glow.png", 92)
        lab = QLabel(text)
        lab.setObjectName("mutedLabel")
        lab.setAlignment(Qt.AlignCenter)
        lab.setWordWrap(True)
        lay.addStretch(1)
        if logo is not None:
            lay.addWidget(logo, 0, Qt.AlignHCenter)
        lay.addWidget(lab)
        lay.addStretch(1)
        return w

    def _populate_placeholder_panels(self) -> None:
        self.tech_scroll.setWidget(self._placeholder_widget(
            "📈 Технический анализ появится после построения прогноза.\n\n"
            "Здесь будут вердикт по 15+ сигналам, паттерны, multi-timeframe и значения 50+ индикаторов."
        ))
        self.risk_scroll.setWidget(self._placeholder_widget(
            "⚠️ Метрики риска появятся после построения прогноза.\n\n"
            "VaR, CVaR, Sharpe, Sortino, максимальная просадка, волатильность, уровни и рекомендации."
        ))
        self.analytics_scroll.setWidget(self._placeholder_widget(
            "📰 Аналитика появится после построения прогноза.\n\n"
            "Новости и тональность, аналитический комментарий, таблица прогноза по дням, модели и бэктест."
        ))

    def _populate_error_panels(self, ins: Instrument, message: str) -> None:
        text = (f"❌ Не удалось построить прогноз для «{ins.name}» ({ins.ticker}).\n\n{message}\n\n"
                f"Проверьте подключение к интернету и нажмите «Обновить» (F5). "
                f"Если данные уже загружались ранее, программа попробует использовать кэш.")
        self.tech_scroll.setWidget(self._placeholder_widget(text))
        self.risk_scroll.setWidget(self._placeholder_widget(text))
        self.analytics_scroll.setWidget(self._placeholder_widget(text))

    # ------------------------------------------------------------------ #
    # Вкладка «Теханализ»
    # ------------------------------------------------------------------ #
    def _populate_technical(self, r: ForecastResult) -> None:
        root_w = QWidget()
        root = QVBoxLayout(root_w)
        root.setContentsMargins(12, 10, 12, 12)
        root.setSpacing(10)

        # 1. Вердикт + MTF
        top_card, top_lay = _make_card()
        row = QHBoxLayout()
        row.setSpacing(14)
        left = QVBoxLayout()
        left.setSpacing(3)
        left.addWidget(_muted("ТЕХНИЧЕСКИЙ ВЕРДИКТ", tiny=True))
        ts = r.tech_summary
        fg, bg, border = tone_style(ts.get("color_key", "orange"))
        verdict = QLabel(ts.get("verdict", "—"))
        verdict.setStyleSheet(f"color: {fg}; font-size: 16pt; font-weight: 800;")
        left.addWidget(verdict)
        left.addWidget(_muted(f"Покупка: {ts.get('buy', 0)}  ·  Продажа: {ts.get('sell', 0)}  ·  Нейтрально: {ts.get('neutral', 0)}", wrap=True))
        row.addLayout(left, 1)
        right = QVBoxLayout()
        right.setSpacing(5)
        right.addWidget(_muted("MULTI-TIMEFRAME", tiny=True))
        mtf_fg, _mtf_bg, _ = tone_style(r.mtf.get("color_key", "orange"))
        mtf_head = QLabel(f"{r.mtf.get('verdict', '—')}  ·  оценка {r.mtf.get('overall_score', 0.0):+.2f}")
        mtf_head.setStyleSheet(f"color: {mtf_fg}; font-size: 11pt; font-weight: 800;")
        right.addWidget(mtf_head)
        flow = FlowLayout(h_spacing=6, v_spacing=5)
        tfs = r.mtf.get("timeframes", {})
        if tfs:
            for key in ("daily", "weekly", "monthly"):
                tf = tfs.get(key)
                if not tf:
                    continue
                flow.addWidget(_badge_like(f"{tf.get('label', key)}: {tf.get('score', 0.0):+.2f} · {tf.get('verdict', '—')}",
                                           tf.get("color_key", "orange"), font_pt=8.3, padding="3px 9px"))
        else:
            flow.addWidget(_muted("Недостаточно данных для таймфреймов"))
        right.addLayout(flow)
        row.addLayout(right, 1)
        top_lay.addLayout(row)
        root.addWidget(top_card)

        # 2. Паттерны
        pat_card, pat_lay = _make_card("Паттерны на последнем баре")
        pat_flow = FlowLayout(h_spacing=8, v_spacing=6)
        if r.patterns:
            for p in r.patterns:
                arrow = "▲" if p["direction"] == "bullish" else ("▼" if p["direction"] == "bearish" else "◆")
                pat_flow.addWidget(Chip(f"{arrow} {p['name']} · {p['strength'] * 100:.0f}%",
                                        TONE_TO_DIRECTION.get(p["direction"], "purple")))
        else:
            pat_flow.addWidget(_muted("Выраженных свечных или графических паттернов не обнаружено."))
        pat_lay.addLayout(pat_flow)
        if r.patterns:
            pat_lay.addWidget(_muted(" · ".join(f"{p['name']}: {p['description']}" for p in r.patterns[:3]), tiny=True, wrap=True))
        root.addWidget(pat_card)

        # 3. Сигналы индикаторов
        sig_card, sig_lay = _make_card("Сигналы индикаторов")
        sig_table = _styled_table(["Индикатор", "Значение", "Сигнал", "Комментарий"], row_height=29)
        sig_table.setSelectionMode(QAbstractItemView.NoSelection)
        rows = r.tech_signals
        sig_table.setRowCount(len(rows))
        for i, s in enumerate(rows):
            stance = s.get("stance", "neutral")
            color = PALETTE["green"] if stance == "buy" else (PALETTE["red"] if stance == "sell" else PALETTE["orange"])
            sig_table.setItem(i, 0, _table_item(s["name"]))
            sig_table.setItem(i, 1, _table_item(s["value"], color=PALETTE["text2"]))
            sig_table.setItem(i, 2, _table_item(s["signal"], color=color))
            sig_table.setItem(i, 3, _table_item(s["comment"], color=PALETTE["muted"]))
        sig_table.verticalHeader().setDefaultSectionSize(29)
        sig_table.setFixedHeight(36 + 29 * max(1, len(rows)) + 6)
        sig_lay.addWidget(sig_table)
        root.addWidget(sig_card)

        # 4. Все индикаторы
        ind_card, ind_lay = _make_card(f"Все индикаторы ({count_display_indicators()}+)")
        ind_lay.addWidget(_muted("Значения рассчитаны по последнему торговому бару. Формулы: RSI/ATR/ADX — сглаживание Уайлдера; "
                                 "Ichimoku — со сдвигом облака; VWAP — 20-периодный.", tiny=True, wrap=True))
        ind_table = _styled_table(["Группа", "Индикатор", "Значение"], stretch_last=True, row_height=27)
        ind_table.setSelectionMode(QAbstractItemView.NoSelection)
        last = r.indicators_df.iloc[-1] if r.indicators_df is not None and len(r.indicators_df) else None
        flat_rows: list[tuple[str, str, str]] = []
        for group, items in INDICATOR_GROUPS:
            for j, (label, col, fmt) in enumerate(items):
                val = indicator_value(last, col, fmt) if last is not None else "—"
                flat_rows.append((group if j == 0 else "", label, val))
        ind_table.setRowCount(len(flat_rows))
        for i, (grp, label, val) in enumerate(flat_rows):
            ind_table.setItem(i, 0, _table_item(grp, color=PALETTE["accent2"]))
            ind_table.setItem(i, 1, _table_item(label))
            ind_table.setItem(i, 2, _table_item(val, align_right=True, color=PALETTE["gold"]))
        ind_table.resizeColumnsToContents()
        ind_table.horizontalHeader().setStretchLastSection(True)
        # Ширина колонок: группа ~200, индикатор ~260, значение — остальное
        try:
            ind_table.setColumnWidth(0, 210)
            ind_table.setColumnWidth(1, 280)
        except Exception:
            pass
        ind_table.setFixedHeight(36 + 27 * len(flat_rows) + 6)
        ind_lay.addWidget(ind_table)
        root.addWidget(ind_card)
        root.addStretch(1)
        self.tech_scroll.setWidget(root_w)

    # ------------------------------------------------------------------ #
    # Вкладка «Риски»
    # ------------------------------------------------------------------ #
    def _populate_risk(self, r: ForecastResult) -> None:
        root_w = QWidget()
        root = QVBoxLayout(root_w)
        root.setContentsMargins(12, 10, 12, 12)
        root.setSpacing(10)
        rk = r.risk
        cur = r.currency

        # Баннер уровня риска + шкала
        banner_card, banner_lay = _make_card()
        fg, bg, border = tone_style(rk.get("risk_key", "medium"))
        row = QHBoxLayout()
        row.setSpacing(14)
        left = QVBoxLayout()
        left.setSpacing(3)
        left.addWidget(_muted("ОБЩИЙ УРОВЕНЬ РИСКА", tiny=True))
        lvl = QLabel(f"{rk['risk_level']}  ·  {rk['risk_score']}/10")
        lvl.setStyleSheet(f"color: {fg}; font-size: 16pt; font-weight: 800;")
        left.addWidget(lvl)
        left.addWidget(_muted(f"Окно оценки: последние {rk['window_days']} торговых дней (~2 года). "
                              f"VaR 95%: {fmt_pct(rk['var_95'])} в день.", wrap=True))
        row.addLayout(left, 2)
        right = QVBoxLayout()
        right.setSpacing(6)
        right.addWidget(_muted("ШКАЛА РИСКА (0 — минимальный, 10 — высокий)", tiny=True))
        seg_row = QHBoxLayout()
        seg_row.setSpacing(4)
        for i in range(10):
            seg = QFrame()
            seg.setFixedHeight(12)
            seg.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            filled = i < int(rk["risk_score"])
            seg.setStyleSheet(
                f"background-color: {bg if filled else PALETTE['panel3']}; border: 1px solid "
                f"{border if filled else PALETTE['border']}; border-radius: 3px;"
            )
            seg_row.addWidget(seg)
        right.addLayout(seg_row)
        if rk.get("risk_factors"):
            factor_flow = FlowLayout(h_spacing=6, v_spacing=5)
            for f in rk["risk_factors"]:
                factor_flow.addWidget(Chip("• " + f, "orange"))
            right.addLayout(factor_flow)
        else:
            right.addWidget(_muted("Существенных факторов риска не выявлено."))
        row.addLayout(right, 3)
        banner_lay.addLayout(row)
        root.addWidget(banner_card)

        # Метрики
        grid = QGridLayout()
        grid.setSpacing(8)
        cards = [
            ("VaR 95% (день)", fmt_pct(rk["var_95"]), "Максимальные потери с вероятностью 95% за день", PALETTE["orange"] if rk["var_95"] > -2.5 else PALETTE["red"]),
            ("VaR 99% (день)", fmt_pct(rk["var_99"]), "Экстремальные потери (хвост 1%)", PALETTE["red"]),
            ("CVaR / ES 95%", fmt_pct(rk["cvar_95"]), "Средний убыток при превышении VaR 95%", PALETTE["red"]),
            ("Sharpe Ratio", fmt_ratio(rk["sharpe"]), "Доходность на единицу риска (без ставки)", PALETTE["green"] if rk["sharpe"] > 1 else PALETTE["orange"] if rk["sharpe"] > 0.5 else PALETTE["red"]),
            ("Sortino Ratio", fmt_ratio(rk["sortino"]), "Учитывает только нисходящую волатильность", PALETTE["green"] if rk["sortino"] > 1 else PALETTE["orange"]),
            ("Макс. просадка", fmt_pct(rk["max_drawdown"], signed=False), "Падение от максимума за 2 года", PALETTE["red"] if rk["max_drawdown"] < -25 else PALETTE["orange"]),
            ("Годовая волатильность", f"{rk['annual_volatility']:.1f}%", "Стандартное отклонение доходности", PALETTE["purple"]),
            ("CAGR (среднегодовая)", fmt_pct(rk["annual_return"]), "Сложный годовой темп за окно оценки", PALETTE["green"] if rk["annual_return"] >= 0 else PALETTE["red"]),
            ("Calmar Ratio", fmt_ratio(rk["calmar"]), "CAGR к максимальной просадке", PALETTE["green"] if rk["calmar"] > 1 else PALETTE["orange"]),
            ("Худший / лучший день", f"{fmt_pct(rk['worst_day'])} / {fmt_pct(rk['best_day'])}", "Экстремальные дневные движения", PALETTE["text2"]),
        ]
        if rk.get("corridor_width_pct") is not None:
            cw = float(rk.get("corridor_width_pct") or 0.0)
            cp = int(rk.get("corridor_risk_points") or 0)
            cards.append(("Ширина коридора p95/p50", f"+{cw:.1f}%", f"Вклад в риск: {cp} из 2 баллов; чем шире, тем выше неопределённость",
                          PALETTE["orange"] if cp >= 1 else PALETTE["accent"]))
            cards.append(("Риск без / с коридором", f"{int(rk.get('base_risk_score') or 0)} → {int(rk.get('risk_score') or 0)} / 10",
                          "Интегральная оценка 0–10: классические факторы + ширина коридора",
                          PALETTE["orange"] if cp else PALETTE["purple"]))
        for i, (title, value, desc, color) in enumerate(cards):
            card = MetricCard(title)
            card.set_value(value, color, desc)
            grid.addWidget(card, i // 4, i % 4)
        for col in range(4):
            grid.setColumnStretch(col, 1)
        root.addLayout(grid)

        # Рекомендации и уровни
        bottom = QHBoxLayout()
        bottom.setSpacing(10)
        rec_card, rec_lay = _make_card("Рекомендации по управлению риском")
        for rec in rk.get("recommendations", []):
            lab = QLabel("•  " + rec)
            lab.setWordWrap(True)
            lab.setStyleSheet(f"color: {PALETTE['text2']}; font-size: 9.3pt;")
            rec_lay.addWidget(lab)
        rec_lay.addStretch(1)
        bottom.addWidget(rec_card, 1)

        lvl_card, lvl_lay = _make_card("Ключевые ценовые уровни")
        lv = r.levels
        rows = [
            ("Текущая цена", fmt_money(r.current_price, cur), PALETTE["accent2"]),
            ("Целевая цена (прогноз)", fmt_money(lv.get("target"), cur), PALETTE["gold"]),
            ("Верхняя граница 95%", fmt_money(lv.get("upper_95"), cur), PALETTE["green"]),
            ("Нижняя граница 95%", fmt_money(lv.get("lower_95"), cur), PALETTE["red"]),
            ("Поддержка (20 торг. дней)", fmt_money(lv.get("support"), cur), PALETTE["text2"]),
            ("Сопротивление (20 торг. дней)", fmt_money(lv.get("resistance"), cur), PALETTE["text2"]),
            ("ATR (14) — дневной размах", fmt_money(lv.get("atr"), cur), PALETTE["text2"]),
            ("Стоп-лосс для лонга (1.5 ATR)", fmt_money(lv.get("stop_long"), cur), PALETTE["orange"]),
            ("Стоп-лосс для шорта (1.5 ATR)", fmt_money(lv.get("stop_short"), cur), PALETTE["orange"]),
        ]
        if lv.get("rr_long") is not None:
            rows.append(("Риск/прибыль (лонг)", fmt_ratio(lv["rr_long"]), PALETTE["green"]))
        if lv.get("rr_short") is not None:
            rows.append(("Риск/прибыль (шорт)", fmt_ratio(lv["rr_short"]), PALETTE["red"]))
        lgrid = QGridLayout()
        lgrid.setHorizontalSpacing(10)
        lgrid.setVerticalSpacing(4)
        for i, (name, val, col) in enumerate(rows):
            nl = QLabel(name)
            nl.setStyleSheet(f"color: {PALETTE['text2']}; font-size: 9pt;")
            vl = QLabel(val)
            vl.setStyleSheet(f"color: {col}; font-size: 9pt; font-weight: 700; font-family: 'Consolas','Segoe UI';")
            vl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            lgrid.addWidget(nl, i, 0)
            lgrid.addWidget(vl, i, 1)
        lgrid.setColumnStretch(0, 1)
        lvl_lay.addLayout(lgrid)
        lvl_lay.addWidget(_muted("Уровни рассчитаны механически (ATR, каналы, волатильность) и не являются торговым сигналом.", tiny=True, wrap=True))
        lvl_lay.addStretch(1)
        bottom.addWidget(lvl_card, 1)
        root.addLayout(bottom)
        root.addStretch(1)
        self.risk_scroll.setWidget(root_w)

    # ------------------------------------------------------------------ #
    # Вкладка «Аналитика»
    # ------------------------------------------------------------------ #
    def _populate_analytics(self, r: ForecastResult) -> None:
        root_w = QWidget()
        root = QVBoxLayout(root_w)
        root.setContentsMargins(12, 10, 12, 12)
        root.setSpacing(10)

        # 1. Новости и тональность
        news = r.news or {}
        ncard, nlay = _make_card()
        nhead = QHBoxLayout()
        ntitle = QLabel("Новости и тональность")
        ntitle.setObjectName("sectionTitle")
        nhead.addWidget(ntitle)
        nhead.addStretch(1)
        items = news.get("items") or []
        if items:
            tone = NEWS_TONE.get(news.get("label_key", "neutral"), "orange")
            nhead.addWidget(_badge_like(f"{str(news.get('label', '—')).capitalize()} · {float(news.get('score') or 0):+.2f}",
                                        tone, font_pt=9.3, padding="4px 12px"))
        nlay.addLayout(nhead)
        if items:
            src = ", ".join(news.get("sources") or []) or "—"
            note = f"Заголовков: {news.get('count', 0)} · ленты: {src} · загружено {news.get('fetched_at', '—')} · словарная эвристика (не LLM)"
            if news.get("general_fallback"):
                note += " · по активу совпадений мало, показан общий финансовый фон"
            nlay.addWidget(_muted(note, tiny=True, wrap=True))
            llm_news = news.get("llm") or {}
            if llm_news.get("ok"):
                avg_llm = float(llm_news.get("score") or 0.0)
                llm_line = QLabel(
                    f"<b>LLM-тональность:</b> {str(llm_news.get('label', '—')).capitalize()} ({avg_llm:+.2f}) · "
                    f"модель {html.escape(str(llm_news.get('model') or '—'))} · оценено заголовков: {llm_news.get('count', 0)}"
                    + (" · из кэша" if llm_news.get("cached") else "")
                    + ". Словарная оценка сохранена для сравнения; LLM не меняет числа прогноза."
                )
                llm_line.setWordWrap(True)
                llm_line.setTextFormat(Qt.RichText)
                llm_line.setStyleSheet(f"color: {PALETTE['text2']}; font-size: 8.5pt;")
                nlay.addWidget(llm_line)
            elif llm_news.get("error"):
                nlay.addWidget(_muted(
                    f"LLM-тональность недоступна ({str(llm_news.get('error'))[:120]}) — использована словарная эвристика.",
                    tiny=True, wrap=True,
                ))
            for it in items:
                item_frame = QFrame()
                item_frame.setObjectName("newsItem")
                il = QHBoxLayout(item_frame)
                il.setContentsMargins(10, 7, 10, 7)
                il.setSpacing(8)
                label_key = it.get("label_key", "neutral")
                fg, _bg, _border = tone_style(NEWS_TONE.get(label_key, "orange"))
                dot = QLabel("●")
                dot.setStyleSheet(f"color: {fg}; font-size: 9pt;")
                dot.setFixedWidth(14)
                dot.setAlignment(Qt.AlignTop)
                il.addWidget(dot, 0, Qt.AlignTop)
                text_col = QVBoxLayout()
                text_col.setSpacing(2)
                title = str(it.get("title") or "").strip()
                link = str(it.get("link") or "").strip()
                tlabel = QLabel()
                tlabel.setObjectName("newsTitle")
                tlabel.setWordWrap(True)
                if link.startswith("http"):
                    safe_t = html.escape(title)
                    safe_url = html.escape(link, quote=True)
                    tlabel.setTextFormat(Qt.RichText)
                    tlabel.setOpenExternalLinks(True)
                    tlabel.setTextInteractionFlags(Qt.TextBrowserInteraction)
                    tlabel.setText(f'<a href="{safe_url}" style="color:{PALETTE["text"]}; text-decoration:none;">{safe_t}</a>')
                else:
                    tlabel.setText(title)
                text_col.addWidget(tlabel)
                meta_text = f"{it.get('source', '—')} · {it.get('published', '—')} · {it.get('label', '—')}"
                if it.get("llm_label") is not None:
                    meta_text += f" · LLM: {it.get('llm_label')} ({float(it.get('llm_score') or 0.0):+.2f})"
                meta = QLabel(meta_text)
                meta.setObjectName("tinyMuted")
                meta.setWordWrap(True)
                text_col.addWidget(meta)
                if it.get("llm_reason"):
                    reason_lab = QLabel("LLM: " + str(it.get("llm_reason"))[:280])
                    reason_lab.setWordWrap(True)
                    reason_lab.setStyleSheet(f"color: {PALETTE['muted']}; font-size: 8pt;")
                    text_col.addWidget(reason_lab)
                il.addLayout(text_col, 1)
                nlay.addWidget(item_frame)
        else:
            nlay.addWidget(_muted("Новости по активу не найдены или источники временно недоступны. Прогноз построен без новостного фактора.", wrap=True))
            if news.get("errors"):
                nlay.addWidget(_muted("Ошибки источников: " + "; ".join(str(e) for e in news["errors"][:2]), tiny=True, wrap=True))
        root.addWidget(ncard)

        # 1b. Отчёты эмитента (LLM) — v6.0
        rcard, rlay = _make_card("Отчёты эмитента (LLM)")
        rlay.addWidget(_muted(
            "Разбор текста отчётности: выручка, прибыль, дивиденды, прогноз руководства и риски — только из загруженного "
            "текста, без домысливания чисел. Поддерживается вставка текста, TXT/MD и PDF с текстовым слоем. "
            "Автоматическая загрузка с e-disclosure в v6.0 не выполняется; без настроенного LLM разбор недоступен.",
            tiny=True, wrap=True,
        ))
        rrow = QHBoxLayout()
        report_btn = QPushButton("Разобрать текст отчёта…")
        report_btn.setObjectName("ghostButton")
        report_btn.setCursor(Qt.PointingHandCursor)
        report_btn.clicked.connect(self._open_report_analysis)
        rrow.addWidget(report_btn)
        llm_st = self.llm_bridge.status()
        llm_state = "LLM настроен" if llm_st.get("configured") else "LLM не настроен (доступен только просмотр/подготовка текста)"
        rrow.addWidget(_muted(llm_state, tiny=True))
        rrow.addStretch(1)
        rlay.addLayout(rrow)
        root.addWidget(rcard)

        # 2. Аналитический комментарий
        acard, alay = _make_card("Аналитический комментарий")
        for line in r.analysis:
            lab = QLabel(line)
            lab.setWordWrap(True)
            lab.setStyleSheet(f"color: {PALETTE['text2']}; font-size: 9.4pt;")
            alay.addWidget(lab)
        root.addWidget(acard)

        # 3. Таблица прогноза по дням
        tcard, tlay = _make_card("Прогноз по дням")
        tlay.addWidget(_muted("Центральная траектория p50; p25–p75 — 50%-зона, 95% — коридор p2.5–p97.5. Квантильные траектории "
                              "расширяются пропорционально sqrt(t/h); это расчётные оценки, не гарантия. Таблица прокручивается.",
                              tiny=True, wrap=True))
        headers = ["День", "Дата", "Цена (p50)", "p25", "p75", "Верх 95%", "Низ 95%", "Изм. к текущей", "За день", "Сигнал"]
        ft = _styled_table(headers, stretch_last=True, row_height=27)
        ft.setSelectionMode(QAbstractItemView.NoSelection)
        ft.setSortingEnabled(False)
        rows = r.forecast_table
        ft.setRowCount(len(rows))
        price_digits = 2 if r.current_price >= 10 else 4 if r.current_price >= 1 else 6
        for i, row in enumerate(rows):
            chg = float(row["change_pct"])
            day_chg = float(row["daily_change_pct"])
            arrow = row.get("arrow", "•")
            color = PALETTE["green"] if chg >= 0 else PALETTE["red"]
            p25 = float(row.get("p25", row["price"]))
            p75 = float(row.get("p75", row["price"]))
            ft.setItem(i, 0, _table_item(str(row["day"]), align_right=True, color=PALETTE["muted"]))
            ft.setItem(i, 1, _table_item(row["date"], color=PALETTE["text2"]))
            ft.setItem(i, 2, _table_item(fmt_number(row["price"], price_digits), align_right=True, color=PALETTE["gold"]))
            ft.setItem(i, 3, _table_item(fmt_number(p25, price_digits), align_right=True, color=PALETTE["text2"]))
            ft.setItem(i, 4, _table_item(fmt_number(p75, price_digits), align_right=True, color=PALETTE["text2"]))
            ft.setItem(i, 5, _table_item(fmt_number(row["upper"], price_digits), align_right=True, color=PALETTE["green"]))
            ft.setItem(i, 6, _table_item(fmt_number(row["lower"], price_digits), align_right=True, color=PALETTE["red"]))
            ft.setItem(i, 7, _table_item(fmt_pct(chg), align_right=True, color=color))
            ft.setItem(i, 8, _table_item(fmt_pct(day_chg, digits=3), align_right=True, color=color))
            arrow_color = PALETTE["green"] if arrow == "▲" else (PALETTE["red"] if arrow == "▼" else PALETTE["muted"])
            ft.setItem(i, 9, _table_item(arrow, align_right=True, color=arrow_color))
        ft.resizeColumnsToContents()
        ft.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        ft.horizontalHeader().setStretchLastSection(True)
        ft.setFixedHeight(min(420, 36 + 27 * max(1, len(rows)) + 8))
        tlay.addWidget(ft)
        root.addWidget(tcard)

        # 4. Модели, уверенность и бэктест
        mcard, mlay = _make_card("ML-модели, уверенность и бэктест")
        mt = _styled_table(["Модель", "Вес", "MAE (walk-forward / OOS)", "Точность направления", "Статус"], row_height=28)
        mt.setSelectionMode(QAbstractItemView.NoSelection)
        mt.setRowCount(len(r.models))
        for i, m in enumerate(r.models):
            mae = "—" if m.get("mae") is None else f"{float(m['mae']):.5f}"
            acc = "—" if m.get("dir_accuracy") is None else f"{float(m['dir_accuracy']) * 100:.1f}%"
            is_ext = bool(m.get("external"))
            if m.get("ok"):
                if is_ext:
                    status = "AI · гейт пройден" if m.get("passed_gate") else "AI · вес 0 (мнение движка)"
                    status_color = PALETTE["accent2"] if m.get("passed_gate") else PALETTE["muted"]
                else:
                    status = "OK"
                    status_color = PALETTE["green"]
            else:
                status = f"недоступна: {m.get('error', '')}"
                status_color = PALETTE["muted"]
            mt.setItem(i, 0, _table_item(m.get("label", "—")))
            mt.setItem(i, 1, _table_item(f"{float(m.get('weight') or 0) * 100:.1f}%", align_right=True, color=PALETTE["accent"]))
            mt.setItem(i, 2, _table_item(mae, align_right=True, color=PALETTE["text2"]))
            mt.setItem(i, 3, _table_item(acc, align_right=True, color=PALETTE["text2"]))
            st_item = _table_item(status, color=status_color)
            if is_ext and m.get("note"):
                st_item.setToolTip(str(m.get("note")))
            mt.setItem(i, 4, st_item)
        mt.resizeColumnsToContents()
        mt.horizontalHeader().setStretchLastSection(True)
        mt.setFixedHeight(36 + 28 * len(r.models) + 4)
        mlay.addWidget(mt)
        for e in (r.external_engines or []):
            if not isinstance(e, dict):
                continue
            etxt = f"AI-движок {e.get('label', e.get('key'))}: {e.get('note') or e.get('error') or '—'}"
            try:
                if e.get("validation_origins") and e.get("mae") is not None and e.get("zero_mae") is not None:
                    etxt += (f" · OOS-окон: {e.get('validation_origins')}; MAE {float(e['mae']):.4f} против наивного "
                             f"{float(e['zero_mae']):.4f}; skill {float(e.get('skill') or 0.0) * 100:+.1f}%; "
                             f"направление {float(e.get('dir_accuracy') or 0.0) * 100:.0f}%")
            except (TypeError, ValueError):
                pass
            mlay.addWidget(_muted(etxt, tiny=True, wrap=True))
        qinfo = r.quantile_forecast or {}
        cal = (r.scenarios or {}).get("calibration") or {}
        q_bits = f"Квантильная модель: {qinfo.get('model', '—')}"
        if cal.get("available"):
            q_bits += (f" · OOF-покрытие 95%: {float(cal.get('coverage_95') or 0.0):.1f}% (цель ~95%), "
                       f"90%: {float(cal.get('coverage_90') or 0.0):.1f}%, 50%: {float(cal.get('coverage_50') or 0.0):.1f}% · "
                       f"n={cal.get('n_oof')} · pinball {float(cal.get('pinball_loss') or 0.0):.5f}")
        if cal.get("applied"):
            q_bits += f" · изотоническая калибровка вероятностей применена (версия {cal.get('version') or '—'})"
        mlay.addWidget(_muted(q_bits + ".", tiny=True, wrap=True))
        cp = r.confidence_parts
        conf_line = QLabel(
            f"<b style='color:{PALETTE['text']}'>Уверенность {r.confidence:.0f}%</b> — эвристика: согласие моделей {cp.get('agreement', 0):.0f}% · "
            f"сила сигнала {cp.get('strength', 0):.0f}% · бэктест {cp.get('backtest', 0):.0f}% · MTF {cp.get('mtf', 0):.0f}% · "
            f"тренд {cp.get('trend', 0):.0f}%. Это не вероятность прибыли."
        )
        conf_line.setWordWrap(True)
        conf_line.setTextFormat(Qt.RichText)
        conf_line.setStyleSheet(f"color: {PALETTE['text2']}; font-size: 9pt;")
        mlay.addWidget(conf_line)
        info_line = _muted(
            f"Прямой прогноз на горизонт {r.horizon} торг. дней (direct multi-horizon) · эмбарго {r.horizon} баров в walk-forward CV · "
            f"обучающих наблюдений: {r.train_samples} · признаков: {r.feature_count} · сжатие дрейфа: {r.drift_shrink:.2f} · "
            f"ожидаемый случайный размах: ±{r.expected_move_pct:.2f}% · z-оценка: {r.z_score:+.2f}. "
            f"Классификатор тренда: {r.trend_label} (вероятность роста {r.trend_up_prob * 100:.0f}%"
            + (f", holdout accuracy {r.trend_holdout_acc * 100:.0f}%" if r.trend_holdout_acc is not None else "") + ").",
            tiny=True, wrap=True,
        )
        mlay.addWidget(info_line)
        bt = r.backtest
        if bt:
            bt_line = _muted(
                f"Walk-forward бэктест ({bt['test_days']} торг. дней, переобучение каждые {bt['retrain_every']} дн., комиссия {bt['cost_per_side_pct']:.2f}% за сторону): "
                f"точность направления {bt['direction_accuracy']:.1f}% ({bt['reliability']}) · MAE {bt['mae_pct']:.3f}% · IC {bt['ic']:+.2f} · "
                f"стратегия {fmt_pct(bt['strategy_return'])} против buy & hold {fmt_pct(bt['buy_hold_return'])} "
                f"(превышение {fmt_pct(bt['excess_return'])}) · сделок: {bt['trades']} · макс. просадка стратегии {bt['max_drawdown_strategy']:.1f}%."
                + (f" Доля прибыльных длинных дней: {bt['win_rate']:.1f}%." if bt.get("win_rate") is not None else ""),
                tiny=True, wrap=True,
            )
        else:
            bt_line = _muted("Walk-forward бэктест не рассчитывался (недостаточно данных или облегчённый режим).", tiny=True, wrap=True)
        mlay.addWidget(bt_line)
        mlay.addWidget(_muted("Прошлая точность не гарантирует будущую. Материал не является инвестиционной рекомендацией.", tiny=True, wrap=True))
        root.addWidget(mcard)
        root.addStretch(1)
        self.analytics_scroll.setWidget(root_w)

    # ------------------------------------------------------------------ #
    # Вкладка «Сравнение»
    # ------------------------------------------------------------------ #
    def _set_compare_placeholder(self, text: str) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(20, 30, 20, 40)
        lay.setSpacing(12)
        logo = self._brand_pixmap("jb_invest_logo_glow.png", 108)
        lab = QLabel(text)
        lab.setObjectName("mutedLabel")
        lab.setAlignment(Qt.AlignCenter)
        lab.setWordWrap(True)
        lay.addStretch(1)
        if logo is not None:
            lay.addWidget(logo, 0, Qt.AlignHCenter)
        lay.addWidget(lab)
        lay.addStretch(1)
        self.compare_scroll.setWidget(w)

    def _on_quick_compare(self) -> None:
        self.tabs.setCurrentIndex(3)
        self._start_comparison()

    def _on_compare_category_changed(self, _index: int) -> None:
        self.settings = self.storage.save_settings({"compare_category": self.compare_category.currentText()})

    def _apply_comparison(self, payload: dict[str, Any]) -> None:
        results: list[ForecastResult] = payload["results"]
        failed: list[tuple[str, str]] = payload.get("failed", [])
        category = payload.get("category", "")
        self.comparison_results = results
        self.comparison_failed = failed
        self.settings = self.storage.save_settings({"compare_category": category})
        root_w = QWidget()
        root = QVBoxLayout(root_w)
        root.setContentsMargins(2, 2, 2, 8)
        root.setSpacing(8)
        head = QLabel(f"Рейтинг активов · {category} · прогноз на {COMPARE_DAYS} торговых дней")
        head.setObjectName("sectionTitle")
        root.addWidget(head)
        note = (f"Оценено активов: {len(results)} из {len(results) + len(failed)}. Облегчённый режим: без новостей, классификатора тренда и бэктеста; "
                f"ранжирование по прогнозируемой доходности. Уверенность — эвристика по согласию моделей, силе сигнала и MTF.")
        if failed:
            note += " Не удалось оценить: " + "; ".join(f"{n} ({e[:50]})" for n, e in failed[:3]) + "."
        root.addWidget(_muted(note, tiny=True, wrap=True))
        max_abs = max((abs(r.total_return_pct) for r in results), default=1.0) or 1.0
        medals = ["🥇", "🥈", "🥉", "4", "5"]
        for i, r in enumerate(results):
            card = QFrame()
            card.setObjectName("compareCard")
            cl = QHBoxLayout(card)
            cl.setContentsMargins(12, 9, 12, 9)
            cl.setSpacing(10)
            rank = QLabel(medals[i] if i < len(medals) else str(i + 1))
            rank.setStyleSheet(f"color: {PALETTE['gold'] if i < 3 else PALETTE['muted']}; font-size: 14pt; font-weight: 800;")
            rank.setFixedWidth(34)
            rank.setAlignment(Qt.AlignCenter)
            cl.addWidget(rank)
            mid = QVBoxLayout()
            mid.setSpacing(3)
            top = QHBoxLayout()
            top.setSpacing(7)
            nm = QLabel(f"{r.name}")
            nm.setStyleSheet(f"color: {PALETTE['text']}; font-size: 10.5pt; font-weight: 700;")
            top.addWidget(nm)
            top.addWidget(_badge_like(r.ticker, "blue", font_pt=7.8, padding="2px 7px"))
            top.addWidget(_badge_like(r.signal, r.signal_key, font_pt=8.2, padding="2px 9px"))
            top.addStretch(1)
            mid.addLayout(top)
            ret_color = PALETTE["green"] if r.total_return_pct >= 0 else PALETTE["red"]
            info = QLabel(
                f"{fmt_money(r.current_price, r.currency)}  →  цель {fmt_money(r.target_price, r.currency)}  ·  "
                f"уверенность {r.confidence:.0f}%  ·  MTF: {r.mtf.get('verdict', '—')}"
            )
            info.setStyleSheet(f"color: {PALETTE['text2']}; font-size: 8.8pt;")
            info.setWordWrap(True)
            mid.addWidget(info)
            bar = QProgressBar()
            bar.setRange(0, 1000)
            bar.setTextVisible(False)
            bar.setFixedHeight(6)
            bar.setValue(int(min(1000, abs(r.total_return_pct) / max_abs * 1000)))
            bar.setStyleSheet(
                f"QProgressBar {{ background-color: {PALETTE['panel3']}; border: none; border-radius: 3px; }}"
                f"QProgressBar::chunk {{ background-color: {ret_color}; border-radius: 3px; }}"
            )
            mid.addWidget(bar)
            cl.addLayout(mid, 1)
            right = QVBoxLayout()
            right.setSpacing(2)
            pct = QLabel(fmt_pct(r.total_return_pct))
            pct.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            pct.setStyleSheet(f"color: {ret_color}; font-size: 15pt; font-weight: 800; font-family: 'Consolas','Segoe UI';")
            right.addWidget(pct)
            open_btn = QPushButton("Открыть анализ →")
            open_btn.setObjectName("linkButton")
            open_btn.setCursor(Qt.PointingHandCursor)
            open_btn.clicked.connect(lambda _c=False, tk=r.ticker: self._open_compare_result(tk))
            right.addWidget(open_btn, 0, Qt.AlignRight)
            cl.addLayout(right)
            root.addWidget(card)
        best, worst = results[0], results[-1]
        summary_card, slay = _make_card("Итоги сравнения")
        if len(results) > 1:
            slay.addWidget(_muted(f"🏆  Лучший прогноз: {best.name} ({fmt_pct(best.total_return_pct)}, {best.signal}).", wrap=True))
            slay.addWidget(_muted(f"⚠️  Наименьший потенциал: {worst.name} ({fmt_pct(worst.total_return_pct)}, {worst.signal}).", wrap=True))
        else:
            slay.addWidget(_muted(f"Оценён только один актив: {best.name} ({fmt_pct(best.total_return_pct)}).", wrap=True))
        slay.addWidget(_muted("Рейтинг отражает только прогноз модели на 30 торговых дней и не учитывает вашу структуру портфеля, налоги и горизонт инвестирования.", tiny=True, wrap=True))
        root.addWidget(summary_card)
        root.addStretch(1)
        self.compare_scroll.setWidget(root_w)
        self.status_label.setText(f"✅ Сравнение готово: {category} · лидер {best.name} ({fmt_pct(best.total_return_pct)})")
        log.info("Сравнение готово: %s, активов %d, лидер %s (%+.2f%%)", category, len(results), best.name, best.total_return_pct)
        self.ml_label.setText("ML: сравнение готово")
        self.ml_label.setStyleSheet(f"color: {PALETTE['green']}; font-size: 8pt;")

    def _open_compare_result(self, ticker: str) -> None:
        self.tabs.setCurrentIndex(0)
        self._open_ticker(ticker)

    def _on_tab_changed(self, index: int) -> None:
        if index == 3 and self._busy and self._active_task and self._active_task.get("kind") == "compare":
            return

    # ------------------------------------------------------------------ #
    # Экспорт, история, справка
    # ------------------------------------------------------------------ #
    def _export_report(self) -> None:
        r = self.current_result
        if r is None:
            self.status_label.setText("⚠️ Сначала постройте прогноз — затем экспортируйте отчёт.")
            return
        try:
            path = export_report(r, self.storage)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Ошибка экспорта", f"Не удалось сохранить отчёт:\n{exc}")
            return
        self.status_label.setText(f"✅ Отчёт сохранён: {path}")
        box = QMessageBox(self)
        box.setWindowTitle("Отчёт сохранён")
        box.setIcon(QMessageBox.Information)
        box.setText(f"Markdown-отчёт по «{r.name}» сохранён:")
        box.setInformativeText(str(path))
        open_btn = box.addButton("Открыть папку", QMessageBox.ActionRole)
        box.addButton("Закрыть", QMessageBox.AcceptRole)
        box.exec()
        if box.clickedButton() == open_btn:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.parent)))

    def _open_history(self) -> None:
        if self._busy:
            self.status_label.setText("⏳ Дождитесь завершения текущего расчёта, затем откройте историю.")
            return
        dlg = HistoryDialog(self.storage, self)
        dlg.instrument_requested.connect(self._on_history_open)
        dlg.exec()

    def _on_history_open(self, ticker: str) -> None:
        QTimer.singleShot(50, lambda: self._open_ticker(ticker))

    def _open_help(self) -> None:
        dlg = HelpDialog(self)
        dlg.exec()

    # ------------------------------------------------------------------ #
    # Автозапуск и закрытие
    # ------------------------------------------------------------------ #
    def _autostart(self) -> None:
        if self._close_requested:
            return
        ticker = str(self.settings.get("last_ticker") or DEFAULT_TICKER)
        try:
            ins = get_instrument(ticker)
        except KeyError:
            ins = get_instrument(DEFAULT_TICKER)
        self._select_instrument(ins, force=False, manual=True)

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._busy:
            self._close_requested = True
            self._pending = None
            self.status_label.setText("⏳ Завершаем текущий расчёт и закрываем приложение…")
            self.refresh_btn.setEnabled(False)
            self.run_btn.setEnabled(False)
            self.compare_btn.setEnabled(False)
            event.ignore()
            return
        event.accept()
