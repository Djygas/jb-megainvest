# -*- coding: utf-8 -*-
"""Диалоги JB MegaInvest: история прогнозов и справка."""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from ..formatting import fmt_money, fmt_number, fmt_pct
from ..resources import asset_path
from ..storage import Storage
from .theme import PALETTE


def fit_to_screen(widget: QWidget, width: int, height: int) -> None:
    w, h = width, height
    try:
        app = QApplication.instance()
        screen = app.primaryScreen() if app is not None else None
        if screen is not None:
            geo = screen.availableGeometry()
            w = min(w, max(640, geo.width() - 48))
            h = min(h, max(420, geo.height() - 64))
    except Exception:
        pass
    widget.resize(w, h)


class HistoryDialog(QDialog):
    """Таблица последних прогнозов (хранится в history.json)."""

    instrument_requested = Signal(str)

    def __init__(self, storage: Storage, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.storage = storage
        self._items: list[dict[str, Any]] = []
        self.setWindowTitle("История прогнозов — JB MegaInvest")
        fit_to_screen(self, 1020, 620)
        self.setMinimumSize(760, 440)
        self._build_ui()
        self._reload()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)
        title = QLabel("История прогнозов")
        title.setObjectName("cardTitle")
        lay.addWidget(title)
        sub = QLabel("Сохраняются последние 120 прогнозов. Дважды кликните по строке, чтобы открыть инструмент.")
        sub.setObjectName("mutedLabel")
        sub.setWordWrap(True)
        lay.addWidget(sub)

        headers = ["Дата и время", "Инструмент", "Тикер", "Цена", "Горизонт", "Сигнал", "Прогноз", "Уверенность", "Бэктест"]
        self.table = QTableWidget(0, len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSortingEnabled(False)
        self.table.doubleClicked.connect(lambda _idx: self._open_selected())
        self.table.itemSelectionChanged.connect(self._update_buttons)
        lay.addWidget(self.table, 1)

        self.empty_logo = QLabel()
        self.empty_logo.setAlignment(Qt.AlignCenter)
        try:
            logo_path = asset_path("jb_invest_logo_glow.png")
            if logo_path.exists():
                pm = QPixmap(str(logo_path))
                if not pm.isNull():
                    self.empty_logo.setPixmap(pm.scaled(84, 84, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        except Exception:
            pass
        lay.addWidget(self.empty_logo)
        self.empty_label = QLabel("История пока пуста — постройте первый прогноз.")
        self.empty_label.setObjectName("mutedLabel")
        self.empty_label.setAlignment(Qt.AlignCenter)
        lay.addWidget(self.empty_label)

        row = QHBoxLayout()
        self.open_btn = QPushButton("Открыть инструмент")
        self.open_btn.setObjectName("primaryButton")
        self.open_btn.clicked.connect(self._open_selected)
        row.addWidget(self.open_btn)
        self.clear_btn = QPushButton("Очистить историю")
        self.clear_btn.setObjectName("ghostButton")
        self.clear_btn.clicked.connect(self._clear)
        row.addWidget(self.clear_btn)
        row.addStretch(1)
        close_btn = QPushButton("Закрыть")
        close_btn.clicked.connect(self.accept)
        row.addWidget(close_btn)
        lay.addLayout(row)

    def _reload(self) -> None:
        self._items = list(reversed(self.storage.load_history()))
        self.table.setRowCount(len(self._items))
        for r, it in enumerate(self._items):
            ret = float(it.get("return_pct") or 0.0)
            cur = str(it.get("currency") or "")
            bt_acc = it.get("backtest_accuracy")
            cells = [
                str(it.get("ts") or "").replace("T", " ")[:16],
                str(it.get("name") or ""),
                str(it.get("ticker") or ""),
                fmt_money(it.get("price"), cur),
                f"{it.get('days', '—')} торг. дн.",
                str(it.get("signal") or "—"),
                fmt_pct(ret),
                f"{float(it.get('confidence') or 0):.0f}%",
                "—" if bt_acc is None else f"{float(bt_acc):.1f}%",
            ]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if c in (3, 4, 6, 7, 8):
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if c == 6:
                    item.setForeground(QColor(PALETTE["green"] if ret >= 0 else PALETTE["red"]))
                elif c == 5:
                    key = str(it.get("signal_key") or "")
                    color = PALETTE["green"] if "buy" in key else PALETTE["red"] if "sell" in key else PALETTE["orange"]
                    item.setForeground(QColor(color))
                self.table.setItem(r, c, item)
        has = len(self._items) > 0
        self.table.setVisible(has)
        self.empty_logo.setVisible(not has)
        self.empty_label.setVisible(not has)
        self.clear_btn.setEnabled(has)
        self._update_buttons()

    def _selected_item(self) -> dict[str, Any] | None:
        row = self.table.currentRow()
        if 0 <= row < len(self._items):
            return self._items[row]
        return None

    def _update_buttons(self) -> None:
        self.open_btn.setEnabled(self._selected_item() is not None)

    def _open_selected(self) -> None:
        it = self._selected_item()
        if it and it.get("ticker"):
            self.instrument_requested.emit(str(it["ticker"]))
            self.accept()

    def _clear(self) -> None:
        ans = QMessageBox.question(self, "Очистить историю", "Удалить все сохранённые прогнозы?",
                                   QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if ans == QMessageBox.Yes:
            self.storage.clear_history()
            self._reload()


class HelpDialog(QDialog):
    """Краткая справка «Как пользоваться»."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Как пользоваться — JB MegaInvest v5.0 MEGA")
        fit_to_screen(self, 860, 660)
        self.setMinimumSize(640, 460)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)
        # Официальный бренд JB INVEST в шапке справки
        head = QHBoxLayout()
        head.setSpacing(14)
        logo = QLabel()
        logo.setAlignment(Qt.AlignCenter)
        try:
            logo_path = asset_path("jb_invest_logo_glow.png")
            if logo_path.exists():
                pm = QPixmap(str(logo_path))
                if not pm.isNull():
                    logo.setPixmap(pm.scaled(96, 96, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        except Exception:
            pass
        head.addWidget(logo)
        titles = QVBoxLayout()
        titles.setSpacing(2)
        t1 = QLabel("JB MegaInvest v5.0 MEGA")
        t1.setObjectName("cardTitle")
        t2 = QLabel("Официальный клиент JB INVEST · справка и описание метрик")
        t2.setObjectName("mutedLabel")
        t2.setWordWrap(True)
        titles.addStretch(1)
        titles.addWidget(t1)
        titles.addWidget(t2)
        titles.addStretch(1)
        head.addLayout(titles, 1)
        lay.addLayout(head)
        browser = QTextBrowser()
        browser.setOpenExternalLinks(True)
        browser.setHtml(self._html())
        lay.addWidget(browser, 1)
        row = QHBoxLayout()
        row.addStretch(1)
        close_btn = QPushButton("Понятно")
        close_btn.setObjectName("primaryButton")
        close_btn.clicked.connect(self.accept)
        row.addWidget(close_btn)
        lay.addLayout(row)

    @staticmethod
    def _html() -> str:
        p = PALETTE
        return f"""
        <html><body style="font-family:'Segoe UI'; color:{p['text']}; font-size:10pt; line-height:1.45;">
        <h2 style="color:{p['accent']}; margin-bottom:4px;">Как пользоваться программой</h2>
        <p style="color:{p['text2']};">Настольный клиент <b>JB INVEST</b> для прогнозирования инвестиций в России и мире.
        Работает автоматически: выбрали инструмент — через несколько секунд готов полный разбор.</p>

        <h3 style="color:{p['gold']};">Быстрый старт</h3>
        <ol>
          <li>Найдите инструмент в списке слева (или введите название/тикер в поиск).</li>
          <li>Прогноз запустится автоматически. Период меняется вверху вкладки «Прогноз»: 7, 14, 30, 60 или 90 торговых дней.</li>
          <li>Изучите вкладки: «Прогноз», «Теханализ», «Риски», «Сравнение», «Аналитика».</li>
          <li>Кнопка «Экспорт отчёта» сохраняет полный Markdown-отчёт в папку отчётов.</li>
        </ol>

        <h3 style="color:{p['gold']};">Как читать результат</h3>
        <ul>
          <li><b>Сигнал</b> («Покупать», «Держать», «Продавать» и т.д.) — направление и сила прогноза относительно
          ожидаемого случайного разброса цены за горизонт. Сильные сигналы смягчаются, если старшие таймфреймы против.</li>
          <li><b>Целевая цена</b> — средняя оценка ансамбля из 6 ML-моделей на выбранный горизонт.</li>
          <li><b>95%-диапазон</b> — вероятностный коридор (блочный бутстрэп исторической волатильности), а не гарантия.</li>
          <li><b>Уверенность модели</b> — эвристическая оценка 20–92%, объединяющая согласие 6 моделей, силу сигнала,
          точность walk-forward бэктеста, согласованность таймфреймов и классификатор тренда. Это не вероятность прибыли.</li>
          <li><b>Walk-forward бэктест</b> — проверка модели на последних 90 торговых днях с переобучением и комиссией.
          Точность около 50% означает отсутствие устойчивого преимущества.</li>
          <li><b>Multi-timeframe</b> — согласованность дневного, недельного и месячного трендов.</li>
          <li><b>Новости и тональность</b> — заголовки из открытых RSS-лент и словарная оценка тональности (эвристика).</li>
        </ul>

        <h3 style="color:{p['gold']};">Горячие клавиши</h3>
        <p><b>F5</b> — обновить данные и прогноз · <b>Ctrl+F</b> — поиск инструмента · <b>Ctrl+E</b> — экспорт отчёта ·
        <b>Ctrl+H</b> — история · <b>F1</b> — эта справка.</p>

        <h3 style="color:{p['gold']};">Источники данных</h3>
        <p>MOEX ISS (российские акции и индекс МосБиржи), Yahoo Finance (мировые рынки, крипто, сырьё, ETF),
        Банк России (официальный курс CNY/RUB), RSS РБК / Коммерсанта / BFM / Интерфакса / Ведомостей / Yahoo Finance.
        Если связь пропала, используются последние сохранённые данные (с пометкой «кэш»).</p>

        <p style="color:{p['muted']}; border-top:1px solid {p['border']}; padding-top:8px;">
        <b>Важно.</b> Программа не является индивидуальной инвестиционной рекомендацией. Рынок стохастичен,
        прошлые закономерности не гарантируют будущую доходность. Решения и риски — за пользователем.</p>
        </body></html>
        """
