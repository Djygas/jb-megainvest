# -*- coding: utf-8 -*-
"""Кастомные виджеты JB MegaInvest: анимированный график прогноза, карточки, бейджи, FlowLayout.

Официальный бренд JB INVEST (assets/jb_invest_logo_glow.png) используется:
  • в анимации построения прогноза (пульсирующий логотип, орбитальные частицы, кольцо прогресса);
  • в заглушке пустого графика и экране ошибки;
  • как деликатный водяной знак в углу готового графика.
"""
from __future__ import annotations

import math
from typing import Any

from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetricsF,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QRadialGradient,
)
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
from ..resources import asset_path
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
# График прогноза с анимацией официального логотипа JB INVEST
# --------------------------------------------------------------------------- #
class ForecastChart(QWidget):
    """Кастомный график: история, прогноз, 95%-диапазон, crosshair.

    Режимы:
      ``empty``   — приглашение выбрать инструмент (с официальным логотипом);
      ``loading`` — анимация построения прогноза: пульсирующий логотип JB INVEST,
                    вращающиеся кольца и частицы, прогресс-бар с бегущим бликом и стадия расчёта;
      ``result``  — готовый интерактивный график с водяным знаком бренда;
      ``error``   — аккуратный экран ошибки с логотипом и подсказкой.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._result: Any = None
        self._mode = "empty"
        self._hover_pos: QPointF | None = None
        self._load_message = ""
        self._load_pct = 0
        self._error_message = ""
        self._phase = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)
        self._pix_cache: dict[str, QPixmap | None] = {}
        self.setMouseTracking(True)
        self.setMinimumHeight(340)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    # ---- публичный API ---------------------------------------------------- #
    @property
    def mode(self) -> str:
        return self._mode

    def set_result(self, result: Any) -> None:
        self._result = result
        self._mode = "result" if result is not None and getattr(result, "prices", None) else "empty"
        self._hover_pos = None
        self._timer.stop()
        self.update()

    def set_idle(self) -> None:
        self._result = None
        self._mode = "empty"
        self._hover_pos = None
        self._timer.stop()
        self.update()

    def set_loading(self, message: str = "Подготовка к расчёту…", pct: int = 0) -> None:
        self._result = None
        self._mode = "loading"
        self._load_message = str(message or "Подготовка к расчёту…")
        self._load_pct = max(0, min(100, int(pct)))
        self._hover_pos = None
        if not self._timer.isActive():
            self._timer.start()
        self.update()

    def set_progress(self, message: str, pct: int) -> None:
        if self._mode != "loading":
            return
        self._load_message = str(message or "")
        self._load_pct = max(0, min(100, int(pct)))
        if self._load_pct >= 100:
            self._load_message = "Готово! Открываем график…"
        self.update()

    def set_error(self, message: str = "") -> None:
        self._result = None
        self._mode = "error"
        self._error_message = str(message or "Неизвестная ошибка")
        self._hover_pos = None
        self._timer.stop()
        self.update()

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(760, 430)

    def _tick(self) -> None:
        if self._mode != "loading":
            self._timer.stop()
            return
        self._phase += 0.06
        if self._phase > 1e6:
            self._phase = 0.0
        self.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._mode == "result":
            self._hover_pos = event.position()
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hover_pos = None
        self.update()
        super().leaveEvent(event)

    def _pixmap(self, name: str) -> QPixmap | None:
        if name not in self._pix_cache:
            path = asset_path(name)
            pm = QPixmap(str(path)) if path.exists() else QPixmap()
            self._pix_cache[name] = pm if not pm.isNull() else None
        return self._pix_cache[name]

    # ---- отрисовка -------------------------------------------------------- #
    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        p.setRenderHint(QPainter.TextAntialiasing, True)
        w, h = float(self.width()), float(self.height())
        if self._mode == "loading":
            self._draw_loading(p, w, h)
            p.end()
            return
        if self._mode == "error":
            self._draw_error(p, w, h)
            p.end()
            return
        r = self._result
        if self._mode != "result" or r is None or not getattr(r, "prices", None):
            self._draw_placeholder(p, w, h)
            p.end()
            return
        self._draw_result(p, w, h, r)
        p.end()

    # ------------------------------------------------------------------ #
    def _draw_result(self, p: QPainter, w: float, h: float, r: Any) -> None:
        c = PALETTE
        hist = list(r.history or [])[-90:]
        hn = len(hist)
        fn = len(r.prices)
        total = hn + fn
        if total < 2:
            self._draw_placeholder(p, w, h)
            return

        # Геометрия
        ml, mr, mt, mb = 16.0, 86.0, 74.0, 36.0
        plot = QRectF(ml, mt, max(50.0, w - ml - mr), max(60.0, h - mt - mb))
        sp = getattr(r, "scenario_paths", None) or {}
        band_50_lo = list(sp.get("p25") or r.prices)
        band_50_hi = list(sp.get("p75") or r.prices)
        band_90_lo = list(sp.get("p05") or r.lower)
        band_90_hi = list(sp.get("p95") or r.upper)
        values: list[float] = [float(x["close"]) for x in hist] + [float(x) for x in r.upper] + \
                              [float(x) for x in r.lower] + [float(x) for x in r.prices] + [float(r.current_price)] + \
                              [float(x) for x in band_50_lo] + [float(x) for x in band_50_hi] + \
                              [float(x) for x in band_90_lo] + [float(x) for x in band_90_hi]
        vmin, vmax = min(values), max(values)
        span = vmax - vmin
        pad = (abs(vmax) * 0.02 or 1.0) if span <= 1e-12 else span * 0.06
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

        # Деликатный водяной знак официального бренда в углу графика
        wm = self._pixmap("mega_logo_64.png")
        if wm is not None and plot.width() > 380 and plot.height() > 160:
            p.save()
            p.setOpacity(0.11)
            p.drawPixmap(QRectF(plot.right() - 68, plot.bottom() - 68, 54, 54), wm, QRectF(wm.rect()))
            p.restore()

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
        ok_models = sum(1 for m in (getattr(r, "models", None) or []) if m.get("ok"))
        model_word = "моделей" if ok_models % 10 == 0 or 11 <= ok_models % 100 <= 14 or ok_models % 10 >= 5 else (
            "модель" if ok_models % 10 == 1 else "модели")
        subtitle = (f"{ok_models} {model_word} · прямой прогноз на горизонт · "
                    f"сценарии p05–p95 и p25–p75 · 95%-коридор p2.5–p97.5")
        p.drawText(QRectF(ml, 27, w - ml - mr, 18), Qt.AlignLeft | Qt.AlignVCenter, subtitle)

        # Легенда
        ly = 55.0
        lx = ml
        legend_items = [
            ("line", c["chart_hist"], "История"),
            ("line", c["chart_forecast"], "Прогноз (p50)"),
            ("box", "#f6c453", "50%: p25–p75"),
            ("box", "#2dd4bf", "90%: p05–p95"),
            ("box", "#1f8f84", "95%: p2.5–p97.5"),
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

        # Квантильные диапазоны: 95% (p2.5–p97.5), 90% (p05–p95), 50% (p25–p75)
        def _draw_band(lo_vals: list[float], hi_vals: list[float], fill: QColor, line: QColor,
                       line_w: float = 1.0) -> None:
            if fn < 1 or len(lo_vals) < fn or len(hi_vals) < fn:
                return
            up_pts = [QPointF(xp(hn + i), yp(float(hi_vals[i]))) for i in range(fn)]
            lo_pts = [QPointF(xp(hn + i), yp(float(lo_vals[i]))) for i in range(fn)]
            if fn >= 2:
                poly = QPolygonF(up_pts + list(reversed(lo_pts)))
                p.setPen(Qt.NoPen)
                p.setBrush(fill)
                p.drawPolygon(poly)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(line, line_w))
            if fn >= 2:
                p.drawPolyline(QPolygonF(up_pts))
                p.drawPolyline(QPolygonF(lo_pts))

        if fn >= 1:
            _draw_band(list(r.lower), list(r.upper), QColor(31, 143, 132, 26), QColor(31, 143, 132, 120), 1.0)
            _draw_band(band_90_lo, band_90_hi, QColor(45, 212, 191, 34), QColor(45, 212, 191, 110), 1.0)
            _draw_band(band_50_lo, band_50_hi, QColor(246, 196, 83, 46), QColor(246, 196, 83, 150), 1.1)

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
        for frac in (0.0, 0.5, 1.0):
            idx = min(fn - 1, int(round(frac * (fn - 1))))
            tick_positions.append((xp(hn + idx), r.dates[idx][:5]))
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
                    (f"Прогноз (p50): {fmt_money(val, r.currency)}", c["text"]),
                    (f"50%: {fmt_money(float(band_50_lo[fi]), r.currency)} — {fmt_money(float(band_50_hi[fi]), r.currency)}", c["text2"]),
                    (f"90%: {fmt_money(float(band_90_lo[fi]), r.currency)} — {fmt_money(float(band_90_hi[fi]), r.currency)}", c["text2"]),
                    (f"95%: {fmt_money(float(r.lower[fi]), r.currency)} — {fmt_money(float(r.upper[fi]), r.currency)}", c["text2"]),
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

    # ------------------------------------------------------------------ #
    def _draw_loading(self, p: QPainter, w: float, h: float) -> None:
        """Анимация построения прогноза с официальным логотипом JB INVEST."""
        c = PALETTE
        ph = self._phase
        # Фон и лёгкая сетка
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(c["chart_bg"]))
        p.drawRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), 10, 10)
        p.setPen(QPen(QColor(c["chart_grid"]), 1, Qt.DotLine))
        for i in range(1, 6):
            x = 16 + (w - 32) * i / 6.0
            p.drawLine(QPointF(x, 64), QPointF(x, h - 14))
        for i in range(1, 4):
            y = 64 + (h - 78) * i / 4.0
            p.drawLine(QPointF(16, y), QPointF(w - 16, y))

        # Заголовок
        f_title = QFont("Segoe UI", 11)
        f_title.setBold(True)
        p.setFont(f_title)
        p.setPen(QColor(c["text"]))
        p.drawText(QRectF(18, 8, w - 36, 24), Qt.AlignLeft | Qt.AlignVCenter, "Построение прогноза · JB MegaInvest")
        f_sub = QFont("Segoe UI", 8)
        p.setFont(f_sub)
        p.setPen(QColor(c["muted"]))
        p.drawText(QRectF(18, 29, w - 36, 18), Qt.AlignLeft | Qt.AlignVCenter,
                   "6 ML-моделей · 50+ индикаторов · walk-forward валидация · multi-timeframe · 95%-диапазон")

        # Геометрия сцены
        top, bottom_res = 62.0, 92.0
        zone = max(120.0, h - top - bottom_res)
        ring_r = max(68.0, min(110.0, zone * 0.52, w * 0.15))
        cx = w / 2.0
        cy = top + zone * 0.5
        bar_w = max(280.0, min(500.0, w * 0.62))
        bar_x = cx - bar_w / 2.0
        bar_y = cy + ring_r + 48.0
        bar_h = 6.0

        # Мягкое пульсирующее свечение за логотипом (золото + синий)
        pulse = 0.5 + 0.5 * math.sin(ph * 1.6)
        glow_r = ring_r * 2.35
        grad = QRadialGradient(QPointF(cx, cy), glow_r)
        grad.setColorAt(0.0, QColor(246, 196, 83, int(34 + 16 * pulse)))
        grad.setColorAt(0.42, QColor(56, 150, 235, int(22 + 12 * pulse)))
        grad.setColorAt(1.0, QColor(10, 18, 32, 0))
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(grad))
        p.drawEllipse(QPointF(cx, cy), glow_r, glow_r)

        # Радарные деления вокруг кольца
        p.save()
        for k in range(48):
            ang = math.radians(k * 7.5) + ph * 0.15
            r1 = ring_r + 7.0
            r2 = ring_r + (13.0 if k % 4 == 0 else 10.0)
            alpha = 95 if k % 4 == 0 else 45
            p.setPen(QPen(QColor(148, 180, 214, alpha), 1.1))
            p.drawLine(QPointF(cx + r1 * math.cos(ang), cy + r1 * math.sin(ang)),
                       QPointF(cx + r2 * math.cos(ang), cy + r2 * math.sin(ang)))
        p.restore()

        # Орбитальные частицы (золотые и голубые «искры»)
        for k in range(5):
            ang = ph * (0.85 + 0.3 * k) + k * 1.31
            rr = ring_r + 19.0 + 6.0 * math.sin(ph * 1.1 + k * 1.7)
            px, py = cx + rr * math.cos(ang), cy + rr * math.sin(ang)
            if k % 2 == 0:
                col = (246, 196, 83)
            else:
                col = (56, 189, 248)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(col[0], col[1], col[2], 30))
            p.drawEllipse(QPointF(px, py), 8.5, 8.5)
            p.setBrush(QColor(col[0], col[1], col[2], 225))
            p.drawEllipse(QPointF(px, py), 2.7, 2.7)
            # короткий шлейф
            ang2 = ang - 0.085
            p.setBrush(QColor(col[0], col[1], col[2], 80))
            p.drawEllipse(QPointF(cx + rr * math.cos(ang2), cy + rr * math.sin(ang2)), 1.5, 1.5)

        # Базовое кольцо и заполненная дуга прогресса
        ring_rect = QRectF(cx - ring_r, cy - ring_r, 2.0 * ring_r, 2.0 * ring_r)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(47, 72, 104, 180), 2.2))
        p.drawEllipse(ring_rect)
        frac = max(0.0, min(1.0, self._load_pct / 100.0))
        if frac > 0.001:
            p.setPen(QPen(QColor(c["gold"]), 4.0, Qt.SolidLine, Qt.RoundCap))
            p.drawArc(ring_rect, 90 * 16, int(-frac * 360 * 16))
        # «Комета» активности, бегущая по кольцу
        start_deg = 90.0 - (ph * 95.0) % 360.0
        p.setPen(QPen(QColor(45, 212, 191, 55), 3.0, Qt.SolidLine, Qt.RoundCap))
        p.drawArc(ring_rect, int((start_deg + 34.0) * 16), int(-96.0 * 16))
        p.setPen(QPen(QColor(56, 189, 248, 235), 3.2, Qt.SolidLine, Qt.RoundCap))
        p.drawArc(ring_rect, int(start_deg * 16), int(-62.0 * 16))

        # Официальный логотип JB INVEST: «дыхание», лёгкое покачивание и парение
        has_glow = self._pixmap("jb_invest_logo_glow.png") is not None
        pm = self._pixmap("jb_invest_logo_glow.png") if has_glow else self._pixmap("jb_invest_logo_dark.png")
        if pm is not None:
            scale_pulse = 1.0 + 0.04 * math.sin(ph * 2.0)
            opacity = 0.88 + 0.12 * (0.5 + 0.5 * math.sin(ph * 1.7))
            if has_glow:
                # В glow-версии 56 px полей вокруг логотипа 512 px: видимая часть ≈ 0.82 коробки
                logo_size = ring_r * 1.34 * scale_pulse
                draw_size = logo_size * 1.22
            else:
                logo_size = ring_r * 1.12 * scale_pulse
                draw_size = logo_size
            p.save()
            p.setOpacity(opacity)
            p.translate(cx, cy + 2.5 * math.sin(ph * 1.25))
            p.rotate(2.0 * math.sin(ph * 0.9))
            target = QRectF(-draw_size / 2.0, -draw_size / 2.0, draw_size, draw_size)
            p.drawPixmap(target, pm, QRectF(pm.rect()))
            p.restore()

        # Стадия расчёта
        f_stage = QFont("Segoe UI", 10)
        f_stage.setBold(True)
        p.setFont(f_stage)
        fm_stage = QFontMetricsF(f_stage)
        msg = self._load_message or "Подготовка к расчёту…"
        msg = fm_stage.elidedText(msg, Qt.ElideRight, bar_w)
        p.setPen(QColor(c["text"]))
        p.drawText(QRectF(bar_x, bar_y - 28.0, bar_w, 20.0), Qt.AlignCenter, msg)

        # Прогресс-бар с градиентом и бегущим бликом
        bar_rect = QRectF(bar_x, bar_y, bar_w, bar_h)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(c["panel3"]))
        p.drawRoundedRect(bar_rect, bar_h / 2.0, bar_h / 2.0)
        if frac > 0.004:
            p.save()
            clip = QPainterPath()
            clip.addRoundedRect(QRectF(bar_x, bar_y, bar_w * frac, bar_h), bar_h / 2.0, bar_h / 2.0)
            p.setClipPath(clip)
            lg = QLinearGradient(bar_x, 0.0, bar_x + max(1.0, bar_w * frac), 0.0)
            lg.setColorAt(0.0, QColor("#f6c453"))
            lg.setColorAt(0.5, QColor("#2dd4bf"))
            lg.setColorAt(1.0, QColor("#38bdf8"))
            p.setBrush(QBrush(lg))
            p.drawRoundedRect(bar_rect, bar_h / 2.0, bar_h / 2.0)
            # бегущий блик (два прохода)
            for off in (0.0, 0.55):
                sh_x = bar_x + ((ph * 0.21 + off) % 1.0) * (bar_w + 90.0) - 70.0
                p.setBrush(QColor(255, 255, 255, 60))
                p.drawRoundedRect(QRectF(sh_x, bar_y, 52.0, bar_h), bar_h / 2.0, bar_h / 2.0)
            p.restore()
        else:
            # неопределённый прогресс: мягко скользящий сегмент
            t = 0.5 + 0.5 * math.sin(ph * 2.2)
            seg_w = 48.0
            sx = bar_x + (bar_w - seg_w) * t
            p.setBrush(QColor(c["accent"]))
            p.drawRoundedRect(QRectF(sx, bar_y, seg_w, bar_h), bar_h / 2.0, bar_h / 2.0)

        # Подписи под прогресс-баром
        info_y = bar_y + 11.0
        f_small = QFont("Segoe UI", 8)
        p.setFont(f_small)
        fm_small = QFontMetricsF(f_small)
        info = fm_small.elidedText("6 ML-моделей · 50+ индикаторов · риск-метрики · новости", Qt.ElideRight, bar_w - 58.0)
        p.setPen(QColor(c["muted"]))
        p.drawText(QRectF(bar_x, info_y, bar_w - 54.0, 16.0), Qt.AlignLeft | Qt.AlignVCenter, info)
        f_pct = QFont("Consolas", 10)
        f_pct.setBold(True)
        p.setFont(f_pct)
        p.setPen(QColor(c["gold"]))
        p.drawText(QRectF(bar_x, info_y, bar_w, 16.0), Qt.AlignRight | Qt.AlignVCenter, f"{self._load_pct}%")

    # ------------------------------------------------------------------ #
    def _draw_placeholder(self, p: QPainter, w: float, h: float) -> None:
        c = PALETTE
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(c["chart_bg"]))
        p.drawRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), 10, 10)
        cx, cy = w / 2.0, h * 0.53
        pm = self._pixmap("jb_invest_logo_glow.png")
        if pm is not None:
            size = min(142.0, max(88.0, h * 0.35))
            p.save()
            p.setOpacity(0.95)
            p.drawPixmap(QRectF(cx - size / 2.0, cy - size * 1.04, size, size), pm, QRectF(pm.rect()))
            p.restore()
        p.setPen(QColor(c["text"]))
        f = QFont("Segoe UI", 14)
        f.setBold(True)
        p.setFont(f)
        p.drawText(QRectF(0, cy - 2, w, 30), Qt.AlignHCenter | Qt.AlignVCenter, "График прогноза появится здесь")
        p.setPen(QColor(c["text2"]))
        f2 = QFont("Segoe UI", 9.5)
        p.setFont(f2)
        p.drawText(QRectF(0, cy + 30, w, 24), Qt.AlignHCenter | Qt.AlignVCenter,
                   "Выберите инструмент слева — прогноз построится автоматически и оживёт на этом графике")
        p.setPen(QColor(c["muted"]))
        f3 = QFont("Segoe UI", 8.5)
        p.setFont(f3)
        p.drawText(QRectF(0, cy + 54, w, 22), Qt.AlignHCenter | Qt.AlignVCenter,
                   "JB INVEST · 6 ML-моделей · 50+ индикаторов · multi-timeframe · риски · новости · бэктест")

    # ------------------------------------------------------------------ #
    def _draw_error(self, p: QPainter, w: float, h: float) -> None:
        c = PALETTE
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(c["chart_bg"]))
        p.drawRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), 10, 10)
        cx = w / 2.0
        top = 16.0
        pm = self._pixmap("jb_invest_logo_glow.png")
        if pm is not None:
            size = min(86.0, max(60.0, h * 0.2))
            p.save()
            p.setOpacity(0.66)
            p.drawPixmap(QRectF(cx - size / 2.0, top, size, size), pm, QRectF(pm.rect()))
            p.restore()
            top += size + 4.0
        # Красный значок предупреждения
        ic_r = 14.0
        icy = top + ic_r + 2.0
        p.setBrush(QColor(58, 24, 32, 220))
        p.setPen(QPen(QColor(c["red"]), 2.0))
        p.drawEllipse(QPointF(cx, icy), ic_r, ic_r)
        f_ic = QFont("Segoe UI", 12)
        f_ic.setBold(True)
        p.setFont(f_ic)
        p.setPen(QColor(c["red"]))
        p.drawText(QRectF(cx - ic_r, icy - ic_r, 2 * ic_r, 2 * ic_r), Qt.AlignCenter, "!")
        # Заголовок
        f_title = QFont("Segoe UI", 13)
        f_title.setBold(True)
        p.setFont(f_title)
        p.setPen(QColor(c["text"]))
        title_y = icy + ic_r + 8.0
        p.drawText(QRectF(0, title_y, w, 28), Qt.AlignHCenter | Qt.AlignVCenter, "Не удалось построить прогноз")
        # Текст ошибки с переносом
        f_msg = QFont("Segoe UI", 9)
        p.setFont(f_msg)
        fm = QFontMetricsF(f_msg)
        msg = self._error_message or "Неизвестная ошибка"
        text_w = min(max(260.0, w - 120.0), 760.0)
        rect = fm.boundingRect(QRectF(cx - text_w / 2.0, 0, text_w, 200.0), Qt.TextWordWrap | Qt.AlignHCenter, msg)
        msg_y = title_y + 36.0
        p.setPen(QColor(c["text2"]))
        p.drawText(QRectF(cx - text_w / 2.0, msg_y, text_w, max(24.0, rect.height() + 6.0)),
                   Qt.TextWordWrap | Qt.AlignHCenter | Qt.AlignTop, msg)
        hint_y = msg_y + max(24.0, rect.height() + 6.0) + 10.0
        if hint_y < h - 24.0:
            f_hint = QFont("Segoe UI", 8.5)
            p.setFont(f_hint)
            p.setPen(QColor(c["muted"]))
            p.drawText(QRectF(0, hint_y, w, 22.0), Qt.AlignHCenter | Qt.AlignVCenter,
                       "Нажмите «Обновить» (F5) или выберите другой инструмент. При наличии кэша данные будут взяты из него.")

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
