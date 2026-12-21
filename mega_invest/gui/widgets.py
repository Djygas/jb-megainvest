# -*- coding: utf-8 -*-
"""Кастомные виджеты JB MegaInvest: график прогноза, карточки метрик, бейджи, FlowLayout."""
from __future__ import annotations

import math
from typing import Any

from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (
    QFrame,
    QLabel,
    QLayout,
    QLayoutItem,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..formatting import fmt_money, fmt_number, fmt_pct
from .theme import PALETTE, tone_style


# --------------------------------------------------------------------------- #
# Бейджи и карточки
# --------------------------------------------------------------------------- #
class Badge(QLabel):
    """Компактный цветной бейдж (сигнал, вердикт, статус)."""

    def __init__(self, text: str = "", tone: str = "info", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        self.set_tone(tone)

    def set_tone(self, tone: str) -> None:
        fg, bg, border = tone_style(tone)
        self.setStyleSheet(
            f"QLabel {{ color: {fg}; background-color: {bg}; border: 1px solid {border}; "
            f"border-radius: 10px; padding: 3px 11px; font-weight: 700; font-size: 8.8pt; }}"
        )

    def set_badge(self, text: str, tone: str | None = None) -> None:
        self.setText(text)
        if tone:
            self.set_tone(tone)


class Chip(QLabel):
    """Небольшая плашка для паттернов/тегов."""

    def __init__(self, text: str, tone: str = "info", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        fg, bg, border = tone_style(tone)
        self.setStyleSheet(
            f"QLabel {{ color: {fg}; background-color: {bg}; border: 1px solid {border}; "
            f"border-radius: 8px; padding: 3px 9px; font-size: 8.5pt; font-weight: 600; }}"
        )
        self.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)


class MetricCard(QFrame):
    """Карточка метрики: заголовок, крупное значение, пояснение."""

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("metricCard")
        self.setMinimumHeight(96)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(2)
        self.title_label = QLabel(title)
        self.title_label.setObjectName("smallMuted")
        self.value_label = QLabel("—")
        self.value_label.setStyleSheet(f"color: {PALETTE['text']}; font-size: 15pt; font-weight: 800; font-family: 'Consolas','Segoe UI';")
        self.desc_label = QLabel("")
        self.desc_label.setObjectName("tinyMuted")
        self.desc_label.setWordWrap(True)
        lay.addWidget(self.title_label)
        lay.addWidget(self.value_label)
        lay.addWidget(self.desc_label)

    def set_value(self, value: str, color: str | None = None, desc: str | None = None) -> None:
        self.value_label.setText(value)
        self.value_label.setStyleSheet(
            f"color: {color or PALETTE['text']}; font-size: 15pt; font-weight: 800; font-family: 'Consolas','Segoe UI';"
        )
        if desc is not None:
            self.desc_label.setText(desc)


def make_divider() -> QFrame:
    line = QFrame()
    line.setFixedHeight(1)
    line.setStyleSheet(f"background-color: {PALETTE['border']}; border: none;")
    return line


# --------------------------------------------------------------------------- #
# FlowLayout (перенос чипов по строкам)
# --------------------------------------------------------------------------- #
class FlowLayout(QLayout):
    def __init__(self, parent: QWidget | None = None, margin: int = 0, h_spacing: int = 8, v_spacing: int = 6) -> None:
        super().__init__(parent)
        self._items: list[QLayoutItem] = []
        self._h = h_spacing
        self._v = v_spacing
        self.setContentsMargins(margin, margin, margin, margin)

    def __del__(self) -> None:
        while self._items:
            self.takeAt(0)

    def addItem(self, item: QLayoutItem) -> None:  # noqa: N802
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int) -> QLayoutItem | None:  # noqa: N802
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int) -> QLayoutItem | None:  # noqa: N802
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self) -> Qt.Orientations:  # noqa: N802
        return Qt.Orientations(Qt.Orientation(0))

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self._do_layout(QRect(0, 0, width, 0), True)

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802
        super().setGeometry(rect)
        self._do_layout(rect, False)

    def sizeHint(self) -> QSize:  # noqa: N802
        return self.minimumSize()

    def minimumSize(self) -> QSize:  # noqa: N802
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        m = self.contentsMargins()
        return size + QSize(m.left() + m.right(), m.top() + m.bottom())

    def clear(self) -> None:
        while self._items:
            item = self.takeAt(0)
            if item is not None and item.widget() is not None:
                item.widget().deleteLater()

    def _do_layout(self, rect: QRect, test_only: bool) -> int:
        m = self.contentsMargins()
        effective = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        x, y = effective.x(), effective.y()
        line_height = 0
        for item in self._items:
            w = item.sizeHint()
            next_x = x + w.width() + self._h
            if next_x - self._h > effective.right() and line_height > 0:
                x = effective.x()
                y = y + line_height + self._v
                next_x = x + w.width() + self._h
                line_height = 0
            if not test_only:
                item.setGeometry(QRect(QPoint(x, y), w))
            x = next_x
            line_height = max(line_height, w.height())
        return y + line_height - rect.y() + m.bottom()


# --------------------------------------------------------------------------- #
# График прогноза
# --------------------------------------------------------------------------- #
class ForecastChart(QWidget):
    """Кастомный график: история, прогнозная линия, 95%-диапазон, интерактивный crosshair."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._result: Any = None
        self._hover_pos: QPointF | None = None
        self.setMouseTracking(True)
        self.setMinimumHeight(340)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_result(self, result: Any) -> None:
        self._result = result
        self._hover_pos = None
        self.update()

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(760, 430)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        self._hover_pos = event.position()
        self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hover_pos = None
        self.update()
        super().leaveEvent(event)

    # ------------------------------------------------------------------ #
    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.TextAntialiasing, True)
        w, h = float(self.width()), float(self.height())
        r = self._result
        if r is None or not getattr(r, "prices", None):
            self._draw_placeholder(p, w, h)
            p.end()
            return
        c = PALETTE
        hist = list(r.history or [])[-90:]
        hn = len(hist)
        fn = len(r.prices)
        total = hn + fn
        if total < 2:
            self._draw_placeholder(p, w, h)
            p.end()
            return

        # Геометрия
        ml, mr, mt, mb = 16.0, 86.0, 74.0, 36.0
        plot = QRectF(ml, mt, max(50.0, w - ml - mr), max(60.0, h - mt - mb))
        values: list[float] = [float(x["close"]) for x in hist] + [float(x) for x in r.upper] + \
                              [float(x) for x in r.lower] + [float(x) for x in r.prices] + [float(r.current_price)]
        vmin, vmax = min(values), max(values)
        span = vmax - vmin
        if span <= 1e-12:
            pad = abs(vmax) * 0.02 or 1.0
        else:
            pad = span * 0.06
        vmin -= pad
        vmax += pad
        vspan = max(vmax - vmin, 1e-12)

        def xp(i: float) -> float:
            return plot.left() + (i / (total - 1)) * plot.width()

        def yp(v: float) -> float:
            return plot.bottom() - ((v - vmin) / vspan) * plot.height()

        # Фон области построения
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(c["chart_bg"]))
        p.drawRoundedRect(plot.adjusted(-2, -2, 2, 2), 8, 8)

        x_sep = (xp(hn - 1) + xp(hn)) / 2.0 if hn > 0 else xp(0)
        if hn > 0:
            p.save()
            clip = QPainterPath()
            clip.addRoundedRect(plot.adjusted(-2, -2, 2, 2), 8, 8)
            p.setClipPath(clip)
            p.fillRect(QRectF(x_sep, plot.top() - 2, plot.right() - x_sep + 2, plot.height() + 4),
                       QColor(56, 189, 248, 9))
            p.restore()

        # Заголовок
        f_title = QFont("Segoe UI", 11)
        f_title.setBold(True)
        p.setFont(f_title)
        p.setPen(QColor(c["text"]))
        title = f"Прогноз цены · {r.name} · {r.horizon} торг. дней"
        p.drawText(QRectF(ml, 6, w - ml - mr, 24), Qt.AlignLeft | Qt.AlignVCenter, title)
        f_sub = QFont("Segoe UI", 8)
        p.setFont(f_sub)
        p.setPen(QColor(c["muted"]))
        p.drawText(QRectF(ml, 27, w - ml - mr, 18), Qt.AlignLeft | Qt.AlignVCenter,
                   "6 ML-моделей · прямой прогноз на горизонт · 95%-диапазон (блочный бутстрэп)")

        # Легенда
        ly = 55.0
        lx = ml
        legend_items = [
            ("line", c["chart_hist"], "История"),
            ("line", c["chart_forecast"], "Прогноз"),
            ("box", "#1f8f84", "Диапазон 95%"),
            ("dot", c["chart_hist"], "Текущая цена"),
            ("dot", c["chart_forecast"], "Цель"),
        ]
        f_leg = QFont("Segoe UI", 8)
        p.setFont(f_leg)
        fm = QFontMetricsF(f_leg)
        for kind, col, text in legend_items:
            pen = QPen(QColor(col), 2.2)
            if kind == "line":
                p.setPen(pen)
                p.drawLine(QPointF(lx, ly + 7), QPointF(lx + 16, ly + 7))
            elif kind == "box":
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(col))
                p.drawRoundedRect(QRectF(lx, ly + 2, 16, 10), 2, 2)
            else:
                p.setPen(QPen(QColor(c["chart_bg"]), 1.5))
                p.setBrush(QColor(col))
                p.drawEllipse(QPointF(lx + 8, ly + 7), 4.2, 4.2)
            p.setPen(QColor(c["text2"]))
            p.drawText(QPointF(lx + 21, ly + 11), text)
            lx += 21 + fm.horizontalAdvance(text) + 18
            if lx > w - 150:
                break

        # Сетка и подписи Y
        decimals = 5 if vspan < 0.05 else 4 if vspan < 0.5 else 3 if vspan < 5 else 2 if vspan < 50 else 0
        f_axis = QFont("Consolas", 8)
        p.setFont(f_axis)
        for i in range(5):
            frac = i / 4.0
            y = plot.top() + frac * plot.height()
            val = vmax - frac * vspan
            p.setPen(QPen(QColor(c["chart_grid"]), 1, Qt.SolidLine if i in (0, 4) else Qt.DashLine))
            # пунктир вручную не нужен — Qt.DashLine с тонким пером
            p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            p.setPen(QColor(c["muted"]))
            p.drawText(QRectF(plot.right() + 8, y - 8, mr - 12, 16), Qt.AlignLeft | Qt.AlignVCenter,
                       fmt_number(val, decimals))

        # Вертикальная сетка
        for i in range(7):
            idx = round(i * (total - 1) / 6.0)
            x = xp(idx)
            if abs(x - x_sep) < 18:
                continue
            p.setPen(QPen(QColor(c["chart_grid"]), 1, Qt.DotLine))
            p.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))

        # Разделитель «сегодня»
        p.setPen(QPen(QColor(c["border_light"]), 1.2, Qt.DashLine))
        p.drawLine(QPointF(x_sep, plot.top()), QPointF(x_sep, plot.bottom()))
        label = "сегодня"
        f_tiny = QFont("Segoe UI", 7)
        f_tiny.setBold(True)
        p.setFont(f_tiny)
        fm_tiny = QFontMetricsF(f_tiny)
        tw = fm_tiny.horizontalAdvance(label) + 12
        tx = min(max(x_sep - tw / 2, plot.left() + 4), plot.right() - tw - 4)
        tag = QRectF(tx, plot.top() + 6, tw, 16)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(c["panel3"]))
        p.drawRoundedRect(tag, 5, 5)
        p.setPen(QColor(c["text2"]))
        p.drawText(tag, Qt.AlignCenter, label)

        # 95%-диапазон
        if fn >= 1:
            upper_pts = [QPointF(xp(hn + i), yp(float(r.upper[i]))) for i in range(fn)]
            lower_pts = [QPointF(xp(hn + i), yp(float(r.lower[i]))) for i in range(fn)]
            if fn >= 2:
                poly = QPolygonF(upper_pts + list(reversed(lower_pts)))
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(45, 212, 191, 30))
                p.drawPolygon(poly)
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(QColor(45, 212, 191, 125), 1.1))
                p.drawPolyline(QPolygonF(upper_pts))
                p.drawPolyline(QPolygonF(lower_pts))

        # Линия истории
        if hn >= 2:
            path_h = QPainterPath()
            path_h.moveTo(xp(0), yp(float(hist[0]["close"])))
            for i in range(1, hn):
                path_h.lineTo(xp(i), yp(float(hist[i]["close"])))
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(56, 189, 248, 45), 6.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.drawPath(path_h)
            p.setPen(QPen(QColor(c["chart_hist"]), 2.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.drawPath(path_h)

        # Линия прогноза (от последней исторической точки)
        path_f = QPainterPath()
        start_val = float(hist[-1]["close"]) if hn >= 1 else float(r.current_price)
        start_x = xp(hn - 1) if hn >= 1 else xp(0)
        path_f.moveTo(start_x, yp(start_val))
        for i in range(fn):
            path_f.lineTo(xp(hn + i), yp(float(r.prices[i])))
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(246, 196, 83, 48), 6.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawPath(path_f)
        p.setPen(QPen(QColor(c["chart_forecast"]), 2.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawPath(path_f)

        # Точки: текущая и целевая
        if hn >= 1:
            cx, cy = start_x, yp(start_val)
            p.setPen(QPen(QColor(c["chart_bg"]), 2.0))
            p.setBrush(QColor(c["chart_hist"]))
            p.drawEllipse(QPointF(cx, cy), 5.0, 5.0)
        txp, typ = xp(total - 1), yp(float(r.prices[-1]))
        p.setPen(QPen(QColor(c["chart_bg"]), 2.0))
        p.setBrush(QColor(c["chart_forecast"]))
        p.drawEllipse(QPointF(txp, typ), 5.2, 5.2)

        # Ценовые метки на правой оси (текущая и целевая)
        self._draw_axis_tag(p, plot.right() + 6, yp(start_val), fmt_money(start_val, r.currency),
                            fg="#06222a", bg=c["accent"], max_w=mr - 10)
        if abs(typ - yp(start_val)) > 20:
            self._draw_axis_tag(p, plot.right() + 6, typ, fmt_money(float(r.prices[-1]), r.currency),
                                fg="#2a1d02", bg=c["gold"], max_w=mr - 10)
        else:
            # Метка цели рядом с точкой, если она близка к текущей цене
            label_t = f"Цель {fmt_pct(r.total_return_pct)}"
            self._draw_point_label(p, txp, typ, label_t, c["gold"], c["chart_bg"])

        # Подписи X
        p.setFont(f_axis)
        fm_axis = QFontMetricsF(f_axis)
        tick_positions: list[tuple[float, str]] = []
        if hn >= 1:
            for frac in (0.0, 0.5, 1.0):
                idx = min(hn - 1, int(round(frac * (hn - 1))))
                tick_positions.append((xp(idx), hist[idx]["date"][:5]))
        elif hn == 1:
            tick_positions.append((xp(0), hist[0]["date"][:5]))
        for frac in (0.0, 0.5, 1.0):
            idx = min(fn - 1, int(round(frac * (fn - 1))))
            tick_positions.append((xp(hn + idx), r.dates[idx][:5]))
        # сортировка и прореживание по перекрытию
        tick_positions.sort(key=lambda t: t[0])
        last_right = -1e9
        for x, text in tick_positions:
            tw = fm_axis.horizontalAdvance(text)
            if x - tw / 2 < last_right + 10:
                continue
            if x - tw / 2 < 2 or x + tw / 2 > w - 2:
                continue
            p.setPen(QColor(c["muted"]))
            p.drawText(QRectF(x - tw / 2 - 2, plot.bottom() + 8, tw + 4, 18), Qt.AlignCenter, text)
            last_right = x + tw / 2

        # Crosshair и всплывающая подсказка
        if self._hover_pos is not None and plot.contains(self._hover_pos):
            hx = self._hover_pos.x()
            frac = (hx - plot.left()) / max(plot.width(), 1.0)
            idx = int(round(min(1.0, max(0.0, frac)) * (total - 1)))
            x = xp(idx)
            p.setPen(QPen(QColor(c["text2"]), 1.0, Qt.DashLine))
            p.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
            lines: list[tuple[str, str]]
            if idx < hn:
                val = float(hist[idx]["close"])
                dot_col = c["chart_hist"]
                lines = [(str(hist[idx]["date"]), c["text2"]), (fmt_money(val, r.currency), c["text"])]
            else:
                fi = min(fn - 1, idx - hn)
                val = float(r.prices[fi])
                dot_col = c["chart_forecast"]
                lines = [
                    (f"День {fi + 1} · {r.dates[fi]}", c["text2"]),
                    (f"Прогноз: {fmt_money(val, r.currency)}", c["text"]),
                    (f"95%-диапазон: {fmt_money(float(r.lower[fi]), r.currency)} — {fmt_money(float(r.upper[fi]), r.currency)}", c["text2"]),
                    (f"Изменение: {fmt_pct(float(r.forecast_table[fi]['change_pct']))}", c["chart_forecast"]),
                ]
            p.setPen(QPen(QColor(c["chart_bg"]), 1.8))
            p.setBrush(QColor(dot_col))
            p.drawEllipse(QPointF(x, yp(val)), 4.6, 4.6)

            f_tip = QFont("Segoe UI", 8)
            p.setFont(f_tip)
            fm_tip = QFontMetricsF(f_tip)
            box_w = max(fm_tip.horizontalAdvance(t) for t, _ in lines) + 20
            box_h = len(lines) * 17 + 12
            bx = x + 14
            if bx + box_w > w - 8:
                bx = x - 14 - box_w
            bx = max(6.0, min(bx, w - box_w - 6))
            by = self._hover_pos.y() - box_h - 12
            if by < 6:
                by = self._hover_pos.y() + 16
            by = max(6.0, min(by, h - box_h - 6))
            box = QRectF(bx, by, box_w, box_h)
            p.setPen(QPen(QColor(c["border_light"]), 1))
            p.setBrush(QColor(19, 31, 49, 245))
            p.drawRoundedRect(box, 7, 7)
            ty = by + 8
            for text, col in lines:
                p.setPen(QColor(col))
                p.drawText(QRectF(bx + 10, ty, box_w - 20, 16), Qt.AlignLeft | Qt.AlignVCenter, text)
                ty += 17

        p.end()

    # ------------------------------------------------------------------ #
    def _draw_placeholder(self, p: QPainter, w: float, h: float) -> None:
        c = PALETTE
        cx, cy = w / 2, h / 2
        # Декоративная «свеча/график» из линий
        p.setPen(QPen(QColor(c["border_light"]), 2))
        p.setBrush(Qt.NoBrush)
        pts = [QPointF(cx - 120, cy - 52), QPointF(cx - 75, cy - 72), QPointF(cx - 30, cy - 44),
               QPointF(cx + 15, cy - 62), QPointF(cx + 60, cy - 30), QPointF(cx + 110, cy - 48)]
        path = QPainterPath()
        path.moveTo(pts[0])
        for pt in pts[1:]:
            path.lineTo(pt)
        p.setPen(QPen(QColor(c["accent_dark"]), 2.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawPath(path)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(c["gold"]))
        p.drawEllipse(pts[-1], 5, 5)
        p.setPen(QColor(c["text"]))
        f = QFont("Segoe UI", 14)
        f.setBold(True)
        p.setFont(f)
        p.drawText(QRectF(0, cy - 12, w, 30), Qt.AlignHCenter | Qt.AlignVCenter, "График прогноза появится здесь")
        p.setPen(QColor(c["text2"]))
        f2 = QFont("Segoe UI", 9.5)
        p.setFont(f2)
        p.drawText(QRectF(0, cy + 22, w, 24), Qt.AlignHCenter | Qt.AlignVCenter,
                   "Выберите инструмент слева — прогноз построится автоматически")
        p.setPen(QColor(c["muted"]))
        f3 = QFont("Segoe UI", 8.5)
        p.setFont(f3)
        p.drawText(QRectF(0, cy + 46, w, 22), Qt.AlignHCenter | Qt.AlignVCenter,
                   "50+ индикаторов · 6 ML-моделей · multi-timeframe · риски · новости · бэктест")

    @staticmethod
    def _draw_axis_tag(p: QPainter, x: float, y: float, text: str, *, fg: str, bg: str, max_w: float) -> None:
        f = QFont("Consolas", 7)
        f.setBold(True)
        p.setFont(f)
        fm = QFontMetricsF(f)
        tw = min(fm.horizontalAdvance(text) + 10, max_w)
        rect = QRectF(x, y - 9, tw, 18)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(bg))
        p.drawRoundedRect(rect, 4, 4)
        p.setPen(QColor(fg))
        p.drawText(rect, Qt.AlignCenter, text)

    @staticmethod
    def _draw_point_label(p: QPainter, x: float, y: float, text: str, fg: str, bg: str) -> None:
        f = QFont("Segoe UI", 7)
        f.setBold(True)
        p.setFont(f)
        fm = QFontMetricsF(f)
        tw = fm.horizontalAdvance(text) + 14
        rect = QRectF(min(x - tw / 2, x + 8), y - 28, tw, 18)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(bg))
        p.drawRoundedRect(rect, 5, 5)
        p.setPen(QColor(fg))
        p.drawText(rect, Qt.AlignCenter, text)
