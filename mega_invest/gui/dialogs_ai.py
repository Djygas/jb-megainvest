# -*- coding: utf-8 -*-
"""Диалоги AI-слоя JB MegaInvest v6.0 MEGA: AI Pack, LLM, «Почему?», разбор отчёта."""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from .. import APP_TAGLINE
from ..ai_engines import ENGINE_ORDER, ENGINE_SPECS, AIEngineService
from ..credentials import DEFAULT_CREDENTIAL_NAME, CredentialError, CredentialStore
from ..llm_bridge import DISCLAIMER, LLMBridge
from ..storage import Storage
from .dialogs import fit_to_screen
from .theme import PALETTE
from .workers import TaskWorker


def _section_card() -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName("card")
    lay = QVBoxLayout(frame)
    lay.setContentsMargins(14, 12, 14, 12)
    lay.setSpacing(8)
    return frame, lay


def _title_label(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setObjectName("sectionTitle")
    return lab


def _badge_label(text: str, tone: str = "teal") -> QLabel:
    colors = {
        "teal": (PALETTE["accent"], "#123b3a", "#1f8f84"),
        "orange": (PALETTE["orange"], "#3a2a12", "#8a6420"),
        "muted": (PALETTE["muted"], PALETTE["panel3"], PALETTE["border"]),
    }
    fg, bg, border = colors.get(tone, colors["teal"])
    lab = QLabel(text)
    lab.setStyleSheet(
        f"QLabel {{ color: {fg}; background-color: {bg}; border: 1px solid {border}; "
        f"border-radius: 9px; padding: 4px 11px; font-weight: 700; font-size: 8.8pt; }}"
    )
    return lab


class ExplainDialog(QDialog):
    """Окно «Почему такой прогноз?» — LLM-объяснение или локальный расчётный текст."""

    def __init__(self, payload: dict[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.payload = payload or {}
        self.setWindowTitle("Почему такой прогноз? — JB MegaInvest")
        fit_to_screen(self, 740, 580)
        self.setMinimumSize(560, 420)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)
        top = QHBoxLayout()
        top.setSpacing(10)
        top.addWidget(_title_label("Почему такой прогноз?"))
        top.addStretch(1)
        ok = bool(self.payload.get("ok"))
        source = str(self.payload.get("source") or "fallback")
        if ok and source == "llm":
            badge = _badge_label(
                f"LLM: {self.payload.get('model') or '—'} · {self.payload.get('elapsed', '—')} с", "teal"
            )
        elif self.payload.get("reason") == "llm_not_configured":
            badge = _badge_label("Расчётное объяснение · LLM не настроен", "orange")
        else:
            badge = _badge_label("Расчётное объяснение · LLM недоступен", "orange")
        top.addWidget(badge)
        lay.addLayout(top)
        if not ok:
            if self.payload.get("reason") == "llm_not_configured":
                note = ("LLM не настроен (или выключен) — показано локальное объяснение по числам прогноза. "
                        "Чтобы получать развёрнутый ответ LLM, откройте «AI · LLM» и укажите endpoint, модель и ключ.")
            else:
                err = str(self.payload.get("error") or "сервис не ответил")
                note = (f"LLM недоступен ({err[:140]}). Показано локальное расчётное объяснение; "
                        "прогноз и числа не изменились. Проверьте подключение или настройки LLM.")
            nl = QLabel(note)
            nl.setObjectName("smallMuted")
            nl.setWordWrap(True)
            lay.addWidget(nl)
        browser = QTextBrowser()
        browser.setOpenExternalLinks(True)
        browser.setStyleSheet(
            f"QTextBrowser {{ background-color: {PALETTE['panel3']}; color: {PALETTE['text']}; "
            f"border: 1px solid {PALETTE['border']}; border-radius: 8px; padding: 8px; font-size: 10pt; }}"
        )
        text = str(self.payload.get("text") or "")
        try:
            browser.setMarkdown(text)
        except Exception:
            browser.setPlainText(text)
        lay.addWidget(browser, 1)
        foot = QLabel("Числа прогноза рассчитаны программой; LLM не изменяет их. " + DISCLAIMER)
        foot.setObjectName("tinyMuted")
        foot.setWordWrap(True)
        lay.addWidget(foot)
        row = QHBoxLayout()
        copy_btn = QPushButton("Копировать текст")
        copy_btn.setObjectName("ghostButton")
        copy_btn.clicked.connect(lambda: QApplication.clipboard().setText(text))
        row.addWidget(copy_btn)
        row.addStretch(1)
        close_btn = QPushButton("Закрыть")
        close_btn.setObjectName("primaryButton")
        close_btn.clicked.connect(self.accept)
        row.addWidget(close_btn)
        lay.addLayout(row)


class ReportAnalysisDialog(QDialog):
    """Разбор текста отчётности (вставка текста / TXT / PDF) через LLM."""

    def __init__(self, llm_bridge: LLMBridge, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.llm_bridge = llm_bridge
        self._worker: TaskWorker | None = None
        self._busy = False
        self.setWindowTitle("Разбор отчёта (LLM) — JB MegaInvest")
        fit_to_screen(self, 900, 700)
        self.setMinimumSize(640, 480)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(8)
        lay.addWidget(_title_label("Разбор отчёта эмитента (LLM)"))
        info = QLabel(
            "Вставьте текст отчётности (или загрузите TXT/MD/PDF). LLM выделит только то, что прямо написано в тексте: "
            "выручка, прибыль, дивиденды, прогноз руководства, риски; показатели «не указано» не додумываются. "
            "Текст отчёта уходит на указанный вами LLM-endpoint. Автоматическая загрузка с e-disclosure в v6.0 не выполняется."
        )
        info.setObjectName("smallMuted")
        info.setWordWrap(True)
        lay.addWidget(info)
        row = QHBoxLayout()
        load_txt = QPushButton("Загрузить TXT/MD…")
        load_txt.setObjectName("ghostButton")
        load_txt.clicked.connect(lambda: self._load_file(pdf=False))
        row.addWidget(load_txt)
        load_pdf = QPushButton("Загрузить PDF…")
        load_pdf.setObjectName("ghostButton")
        load_pdf.clicked.connect(lambda: self._load_file(pdf=True))
        row.addWidget(load_pdf)
        row.addStretch(1)
        self.run_btn = QPushButton("Разобрать с LLM")
        self.run_btn.setObjectName("primaryButton")
        self.run_btn.clicked.connect(self._run)
        row.addWidget(self.run_btn)
        lay.addLayout(row)
        self.input_edit = QPlainTextEdit()
        self.input_edit.setPlaceholderText("Вставьте сюда текст отчёта (например, из PDF или e-disclosure)…")
        self.input_edit.setFixedHeight(190)
        self.input_edit.textChanged.connect(self._update_buttons)
        lay.addWidget(self.input_edit)
        self.status_label = QLabel("")
        self.status_label.setObjectName("smallMuted")
        self.status_label.setWordWrap(True)
        lay.addWidget(self.status_label)
        self.result_view = QTextBrowser()
        self.result_view.setOpenExternalLinks(True)
        self.result_view.setPlaceholderText("Результат разбора появится здесь.")
        lay.addWidget(self.result_view, 1)
        foot = QHBoxLayout()
        self.note_label = QLabel("")
        self.note_label.setObjectName("tinyMuted")
        self.note_label.setWordWrap(True)
        foot.addWidget(self.note_label, 1)
        close_btn = QPushButton("Закрыть")
        close_btn.clicked.connect(self.accept)
        foot.addWidget(close_btn)
        lay.addLayout(foot)
        self._refresh_status()
        self._update_buttons()

    def _refresh_status(self) -> None:
        st = self.llm_bridge.status()
        if st.get("configured"):
            self.note_label.setText(f"LLM готов: {st.get('model')} @ {st.get('base_url')} · ключ в Credential Manager.")
        elif not st.get("enabled"):
            self.note_label.setText("LLM выключен. Включите его в окне «AI · LLM» и сохраните API-ключ.")
        elif not st.get("has_key"):
            self.note_label.setText("Не задан API-ключ. Сохраните ключ в окне «AI · LLM» (Windows Credential Manager).")
        else:
            self.note_label.setText("LLM не настроен полностью: проверьте Base URL и модель в окне «AI · LLM».")

    def _update_buttons(self) -> None:
        configured = self.llm_bridge.is_configured()
        long_enough = len(self.input_edit.toPlainText().strip()) >= 40
        self.run_btn.setEnabled(bool(configured and long_enough and not self._busy))

    def _load_file(self, *, pdf: bool) -> None:
        filt = "PDF (*.pdf)" if pdf else "Тексты (*.txt *.md);;Все файлы (*.*)"
        path, _ = QFileDialog.getOpenFileName(self, "Выберите файл отчёта", "", filt)
        if not path:
            return
        try:
            if pdf:
                try:
                    from pypdf import PdfReader
                except Exception as exc:  # noqa: BLE001
                    raise RuntimeError("Библиотека pypdf не установлена") from exc
                reader = PdfReader(path)
                chunks: list[str] = []
                for page in reader.pages[:60]:
                    try:
                        chunks.append(page.extract_text() or "")
                    except Exception:
                        continue
                text = "\n".join(chunks).strip()
                if not text:
                    raise RuntimeError("В PDF не найден текстовый слой (возможно, это скан)")
            else:
                with open(path, "r", encoding="utf-8", errors="replace") as f:
                    text = f.read()
            self.input_edit.setPlainText(text[:60000])
            self.status_label.setText(f"Загружен файл: {path} ({len(text)} символов; для LLM будет передано до 18 000).")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Не удалось загрузить файл", str(exc)[:300])

    def _run(self) -> None:
        if self._busy or not self.llm_bridge.is_configured():
            return
        text = self.input_edit.toPlainText().strip()
        if len(text) < 40:
            return
        self._busy = True
        self.result_view.setPlainText("")
        self.status_label.setText("LLM анализирует текст отчёта…")
        self._update_buttons()
        bridge = self.llm_bridge

        def job(progress_cb) -> dict[str, Any]:
            progress_cb("LLM: разбор текста отчёта…", 40)
            return bridge.analyze_report_text(text)

        worker = TaskWorker(job, self)
        worker.progress.connect(lambda m, _p: self.status_label.setText(str(m)))
        worker.succeeded.connect(self._done)
        worker.failed.connect(self._failed)
        worker.finished.connect(worker.deleteLater)
        self._worker = worker
        worker.start()

    def _done(self, result: Any) -> None:
        self._busy = False
        self._update_buttons()
        res = result if isinstance(result, dict) else {}
        if res.get("ok"):
            self.status_label.setText(f"Готово: LLM {res.get('model', '—')} · {res.get('elapsed', '—')} с")
            try:
                self.result_view.setMarkdown(str(res.get("text") or ""))
            except Exception:
                self.result_view.setPlainText(str(res.get("text") or ""))
        else:
            self.status_label.setText(f"Ошибка LLM: {res.get('error', 'неизвестная ошибка')}")

    def _failed(self, message: str) -> None:
        self._busy = False
        self._update_buttons()
        self.status_label.setText(f"Ошибка: {message[:200]}")


class AISettingsDialog(QDialog):
    """Настройки AI-движков (AI Pack), LLM-слоя, порогов сценариев и API-ключа."""

    def __init__(self, storage: Storage, ai_service: AIEngineService, llm_bridge: LLMBridge,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.storage = storage
        self.ai_service = ai_service
        self.llm_bridge = llm_bridge
        self.settings = storage.load_settings()
        self.cred_name = str(self.settings.get("llm_credential_name") or DEFAULT_CREDENTIAL_NAME).strip() or DEFAULT_CREDENTIAL_NAME
        self._ai_worker: TaskWorker | None = None
        self._llm_worker: TaskWorker | None = None
        self._ai_busy = False
        self._llm_busy = False
        self.engine_cbs: dict[str, QCheckBox] = {}
        self.setWindowTitle("AI-движки и LLM — JB MegaInvest " + APP_TAGLINE)
        fit_to_screen(self, 820, 760)
        self.setMinimumSize(660, 520)
        self._build_ui()
        self._refresh_ai_status()
        self._refresh_llm_status()
        self._update_ai_buttons()
        self._update_llm_buttons()

    # ---- построение ------------------------------------------------------ #
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 10, 12, 10)
        outer.setSpacing(8)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        body = QWidget()
        root = QVBoxLayout(body)
        root.setContentsMargins(2, 2, 6, 6)
        root.setSpacing(10)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

        # --- AI Pack --------------------------------------------------------
        card, lay = _section_card()
        lay.addWidget(_title_label("AI-движки (опциональный AI Pack)"))
        self.ai_status_label = QLabel("")
        self.ai_status_label.setObjectName("smallMuted")
        self.ai_status_label.setWordWrap(True)
        lay.addWidget(self.ai_status_label)
        self.use_ai_cb = QCheckBox("Использовать AI-движки в ансамбле (только после прохождения OOS-гейта; без гейта — вес 0)")
        self.use_ai_cb.setChecked(bool(self.settings.get("ai_engines_enabled", True)))
        lay.addWidget(self.use_ai_cb)
        for key in ENGINE_ORDER:
            spec = ENGINE_SPECS[key]
            horizons = ", ".join(str(h) for h in spec["horizons"])
            cb = QCheckBox(
                f"{spec['full_label']} — веса {spec['weights_mb']} МБ; горизонты {horizons} дн. "
                f"({spec['license']})"
            )
            cb.setToolTip(str(spec["note"]))
            cb.setChecked(bool(self.settings.get(f"ai_engine_{key}", True)))
            self.engine_cbs[key] = cb
            lay.addWidget(cb)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.pack_btn = QPushButton("Скачать AI Pack")
        self.pack_btn.setObjectName("primaryButton")
        self.pack_btn.setCursor(Qt.PointingHandCursor)
        self.pack_btn.clicked.connect(self._download_pack)
        row.addWidget(self.pack_btn)
        self.models_btn = QPushButton("Скачать модели (~126 МБ)")
        self.models_btn.setObjectName("ghostButton")
        self.models_btn.setCursor(Qt.PointingHandCursor)
        self.models_btn.setToolTip("Chronos-3-mini (93 МБ) и Kronos-mini + Tokenizer-2k (33 МБ) с Hugging Face")
        self.models_btn.clicked.connect(self._download_models)
        row.addWidget(self.models_btn)
        self.remove_pack_btn = QPushButton("Удалить AI Pack")
        self.remove_pack_btn.setObjectName("ghostButton")
        self.remove_pack_btn.setCursor(Qt.PointingHandCursor)
        self.remove_pack_btn.clicked.connect(self._remove_pack)
        row.addWidget(self.remove_pack_btn)
        row.addStretch(1)
        lay.addLayout(row)
        self.ai_progress = QProgressBar()
        self.ai_progress.setRange(0, 100)
        self.ai_progress.setTextVisible(False)
        self.ai_progress.setFixedHeight(8)
        self.ai_progress.setVisible(False)
        lay.addWidget(self.ai_progress)
        self.ai_work_label = QLabel("")
        self.ai_work_label.setObjectName("tinyMuted")
        self.ai_work_label.setWordWrap(True)
        lay.addWidget(self.ai_work_label)
        lic = QLabel(
            "Лицензии: Chronos-3-mini — Apache-2.0 (amazon/chronos-3-mini); Kronos-mini и Kronos-Tokenizer-2k — MIT "
            "(NeoQuasar, код вендорен с GitHub); PyTorch — BSD-3; chronos-forecasting — Apache-2.0. AI Pack скачивается "
            "только с GitHub Releases этого репозитория, веса моделей — с huggingface.co. Базовый установщик (≈74 МБ) "
            "не содержит PyTorch; без AI Pack программа полностью работоспособна."
        )
        lic.setObjectName("tinyMuted")
        lic.setWordWrap(True)
        lay.addWidget(lic)
        root.addWidget(card)

        # --- LLM ------------------------------------------------------------
        card2, lay2 = _section_card()
        lay2.addWidget(_title_label("LLM-аналитика (опционально, OpenAI-совместимый API)"))
        self.llm_enabled_cb = QCheckBox("Включить LLM-аналитику: «Почему такой прогноз?», тональность новостей, разбор отчётов")
        self.llm_enabled_cb.setChecked(bool(self.settings.get("llm_enabled", False)))
        self.llm_enabled_cb.toggled.connect(self._update_llm_buttons)
        lay2.addWidget(self.llm_enabled_cb)
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(7)
        self.base_url_edit = QLineEdit(str(self.settings.get("llm_base_url") or ""))
        self.base_url_edit.setPlaceholderText("https://api.openai.com/v1 (или другой OpenAI-совместимый base_url)")
        self.base_url_edit.textChanged.connect(self._update_llm_buttons)
        form.addRow("Base URL:", self.base_url_edit)
        self.model_edit = QLineEdit(str(self.settings.get("llm_model") or ""))
        self.model_edit.setPlaceholderText("например, gpt-4o-mini / deepseek-chat / локальная модель")
        self.model_edit.textChanged.connect(self._update_llm_buttons)
        form.addRow("Модель:", self.model_edit)
        self.key_edit = QLineEdit("")
        self.key_edit.setEchoMode(QLineEdit.Password)
        self.key_edit.setPlaceholderText("Введите API-ключ и нажмите «Сохранить ключ»")
        form.addRow("API-ключ:", self.key_edit)
        lay2.addLayout(form)
        krow = QHBoxLayout()
        krow.setSpacing(8)
        self.save_key_btn = QPushButton("Сохранить ключ")
        self.save_key_btn.setObjectName("ghostButton")
        self.save_key_btn.setCursor(Qt.PointingHandCursor)
        self.save_key_btn.clicked.connect(self._save_key)
        krow.addWidget(self.save_key_btn)
        self.del_key_btn = QPushButton("Удалить ключ")
        self.del_key_btn.setObjectName("ghostButton")
        self.del_key_btn.setCursor(Qt.PointingHandCursor)
        self.del_key_btn.clicked.connect(self._delete_key)
        krow.addWidget(self.del_key_btn)
        self.test_llm_btn = QPushButton("Проверить подключение")
        self.test_llm_btn.setObjectName("ghostButton")
        self.test_llm_btn.setCursor(Qt.PointingHandCursor)
        self.test_llm_btn.clicked.connect(self._test_llm)
        krow.addWidget(self.test_llm_btn)
        krow.addStretch(1)
        lay2.addLayout(krow)
        self.key_status_label = QLabel("")
        self.key_status_label.setObjectName("smallMuted")
        self.key_status_label.setWordWrap(True)
        lay2.addWidget(self.key_status_label)
        privacy = QLabel(
            "Безопасность и приватность: API-ключ хранится ТОЛЬКО в Windows Credential Manager и никогда не пишется "
            "в settings.json, историю, отчёты или логи. Без включённого LLM сетевые запросы к LLM не выполняются. "
            "С включённым LLM на указанный вами endpoint уходят только введённый вами текст отчёта, заголовки/фрагменты "
            "новостей (до 300 символов) и компактный JSON прогноза (≤ 4 КБ); персональные данные не отправляются. "
            "LLM не меняет числа прогноза; при ошибке — тихий откат на расчётный текст и словарную тональность."
        )
        privacy.setObjectName("tinyMuted")
        privacy.setWordWrap(True)
        lay2.addWidget(privacy)
        root.addWidget(card2)

        # --- Пороги сценариев ------------------------------------------------
        card3, lay3 = _section_card()
        lay3.addWidget(_title_label("Пороги сценариев и вероятностей"))
        srow = QHBoxLayout()
        srow.setSpacing(12)
        srow.addWidget(QLabel("X — порог роста:"))
        self.up_spin = QDoubleSpinBox()
        self.up_spin.setRange(1.0, 90.0)
        self.up_spin.setDecimals(1)
        self.up_spin.setSingleStep(1.0)
        self.up_spin.setSuffix(" %")
        self.up_spin.setValue(float(self.settings.get("scenario_up_pct", 10.0) or 10.0))
        srow.addWidget(self.up_spin)
        srow.addWidget(QLabel("Y — порог снижения:"))
        self.down_spin = QDoubleSpinBox()
        self.down_spin.setRange(1.0, 90.0)
        self.down_spin.setDecimals(1)
        self.down_spin.setSingleStep(1.0)
        self.down_spin.setSuffix(" %")
        self.down_spin.setValue(float(self.settings.get("scenario_down_pct", 10.0) or 10.0))
        srow.addWidget(self.down_spin)
        srow.addStretch(1)
        lay3.addLayout(srow)
        note = QLabel("Используются для P(рост > +X%), P(снижение > Y%) и плашек сценариев на вкладке «Прогноз» и в отчёте.")
        note.setObjectName("tinyMuted")
        note.setWordWrap(True)
        lay3.addWidget(note)
        root.addWidget(card3)
        root.addStretch(1)

        # --- нижняя панель ---------------------------------------------------
        bottom = QHBoxLayout()
        bottom.addStretch(1)
        cancel_btn = QPushButton("Отмена")
        cancel_btn.setObjectName("ghostButton")
        cancel_btn.clicked.connect(self.reject)
        bottom.addWidget(cancel_btn)
        self.save_btn = QPushButton("Сохранить настройки")
        self.save_btn.setObjectName("primaryButton")
        self.save_btn.clicked.connect(self._save_settings)
        bottom.addWidget(self.save_btn)
        outer.addLayout(bottom)

    # ---- AI Pack --------------------------------------------------------- #
    def _refresh_ai_status(self) -> None:
        info = self.ai_service.info()
        lines: list[str] = []
        if not info.get("installed"):
            lines.append(
                "Статус: AI Pack не установлен. Базовый прогноз работает без него (6 ML-моделей + квантильная модель "
                "OOF-остатков + сценарии). AI Pack (≈200–400 МБ) содержит переносимый Python, CPU-PyTorch и код движков; "
                "веса моделей Chronos-3-mini (93 МБ) и Kronos-mini + Tokenizer-2k (33 МБ) докачиваются в папку models."
            )
        else:
            lines.append(f"Статус: AI Pack установлен (версия {info.get('version') or '—'}). Папка: {info.get('pack_dir')}")
            for eng in info.get("engines") or []:
                m = (info.get("models") or {}).get(eng.get("key"), {})
                ready = m.get("ready")
                size = m.get("size_mb") or 0
                lines.append(
                    f"• {eng.get('full_label')}: веса {'готовы' if ready else 'не скачаны'}"
                    + (f" ({float(size):.1f} МБ)" if ready else f" (≈{eng.get('weights_mb')} МБ)")
                    + f"; горизонты {', '.join(str(h) for h in eng.get('horizons', []))} дн."
                )
            if info.get("models_ready"):
                lines.append("Все веса моделей готовы — AI-движки можно использовать в прогнозе.")
            else:
                lines.append("Веса моделей можно скачать кнопкой «Скачать модели» (или они загрузятся при первом прогнозе).")
        self.ai_status_label.setText("\n".join(lines))

    def _update_ai_buttons(self) -> None:
        installed = self.ai_service.available()
        self.pack_btn.setText("Переустановить AI Pack" if installed else "Скачать AI Pack")
        self.pack_btn.setEnabled(not self._ai_busy)
        self.models_btn.setEnabled(bool(installed and not self._ai_busy))
        self.remove_pack_btn.setEnabled(bool(installed and not self._ai_busy))
        self.use_ai_cb.setEnabled(not self._ai_busy)
        for cb in self.engine_cbs.values():
            cb.setEnabled(not self._ai_busy)
        self.save_btn.setEnabled(not self._ai_busy)

    def _set_ai_busy(self, busy: bool) -> None:
        self._ai_busy = busy
        self.ai_progress.setVisible(busy)
        if busy:
            self.ai_progress.setRange(0, 100)
            self.ai_progress.setValue(0)
        self._update_ai_buttons()

    def _on_ai_progress(self, message: str, pct: int) -> None:
        self.ai_work_label.setText(str(message))
        if pct and pct > 0:
            self.ai_progress.setValue(min(100, int(pct)))

    def _run_ai_worker(self, job, success_text: str) -> None:
        if self._ai_busy:
            return
        self.ai_work_label.setText("Подготовка…")
        self._set_ai_busy(True)

        def wrapped(progress_cb):
            return job(progress_cb)

        worker = TaskWorker(wrapped, self)
        worker.progress.connect(self._on_ai_progress)
        worker.succeeded.connect(lambda result, txt=success_text: self._ai_done(result, txt))
        worker.failed.connect(self._ai_failed)
        worker.finished.connect(worker.deleteLater)
        self._ai_worker = worker
        worker.start()

    def _ai_done(self, result: Any, success_text: str) -> None:
        self._set_ai_busy(False)
        self._refresh_ai_status()
        msg = success_text
        if isinstance(result, dict) and result.get("errors"):
            msg += " Ошибки: " + "; ".join(f"{k}: {v}" for k, v in result["errors"].items())
        self.ai_work_label.setText(msg)

    def _ai_failed(self, message: str) -> None:
        self._set_ai_busy(False)
        self.ai_work_label.setText(f"Ошибка: {message[:240]}")
        QMessageBox.warning(self, "AI Pack", f"Операция не выполнена:\n{message[:400]}")

    def _download_pack(self) -> None:
        if self._ai_busy:
            return
        ans = QMessageBox.question(
            self, "Скачать AI Pack",
            "Будет скачан архив AI Pack (≈200–400 МБ) с GitHub Releases этого репозитория, проверен SHA-256 и "
            "распакован в папку данных JB MegaInvest. Продолжить?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes,
        )
        if ans != QMessageBox.Yes:
            return
        manager = self.ai_service.pack

        def job(pcb):
            return manager.download_and_install(
                progress=lambda msg, pct: pcb(msg, 0 if pct is None else int(pct)), timeout=180.0
            )

        self._run_ai_worker(job, "AI Pack установлен. Теперь можно скачать веса моделей (кнопка «Скачать модели»).")

    def _download_models(self) -> None:
        if self._ai_busy or not self.ai_service.available():
            return
        svc = self.ai_service

        def job(pcb):
            res = svc.prepare_models(on_line=lambda msg: pcb(msg, 0), timeout=900.0)
            if not res.get("ok"):
                errs = res.get("errors") or {}
                raise RuntimeError("; ".join(f"{k}: {v}" for k, v in errs.items()) or res.get("error", "не удалось скачать модели"))
            return res

        self._run_ai_worker(job, "Веса моделей загружены в папку models. AI-движки готовы к OOS-проверке в прогнозе.")

    def _remove_pack(self) -> None:
        if self._ai_busy or not self.ai_service.available():
            return
        ans = QMessageBox.question(self, "Удалить AI Pack",
                                   "Удалить AI Pack (рантайм и код движков)? Веса моделей в папке models останутся.",
                                   QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if ans == QMessageBox.Yes:
            self.ai_service.pack.remove()
            self.ai_work_label.setText("AI Pack удалён. Базовый прогноз продолжает работать без него.")
            self._refresh_ai_status()
            self._update_ai_buttons()

    # ---- LLM ------------------------------------------------------------- #
    def _refresh_llm_status(self) -> None:
        try:
            has_key = bool(CredentialStore(self.cred_name).has())
        except CredentialError as exc:
            has_key = False
            self.key_status_label.setText(f"Credential Manager недоступен: {exc}")
            self.key_edit.setPlaceholderText("Введите API-ключ")
            self.del_key_btn.setEnabled(False)
            return
        if has_key:
            self.key_status_label.setText(
                f"Ключ сохранён в Windows Credential Manager (запись «{self.cred_name}»). В settings.json ключ не хранится."
            )
            self.key_edit.setPlaceholderText("•••••••• (ключ сохранён; введите новый, чтобы заменить)")
        else:
            self.key_status_label.setText("Ключ не сохранён. Без ключа LLM-функции отключены, программа работает в базовом режиме.")
            self.key_edit.setPlaceholderText("Введите API-ключ и нажмите «Сохранить ключ»")
        self.del_key_btn.setEnabled(bool(has_key and not self._llm_busy))
        self.save_key_btn.setEnabled(not self._llm_busy)

    def _update_llm_buttons(self, *_args) -> None:
        try:
            has_key = bool(CredentialStore(self.cred_name).has())
        except CredentialError:
            has_key = False
        configured_fields = bool(self.base_url_edit.text().strip() and self.model_edit.text().strip())
        self.test_llm_btn.setEnabled(bool(has_key and configured_fields and self.llm_enabled_cb.isChecked() and not self._llm_busy))
        self.del_key_btn.setEnabled(bool(has_key and not self._llm_busy))
        self.save_key_btn.setEnabled(not self._llm_busy)
        if not self._llm_busy:
            self.save_btn.setEnabled(not self._ai_busy)

    def _save_key(self) -> None:
        secret = self.key_edit.text().strip()
        if not secret:
            QMessageBox.information(self, "API-ключ", "Введите API-ключ в поле выше.")
            return
        if len(secret) < 8:
            QMessageBox.warning(self, "API-ключ", "Ключ слишком короткий — проверьте, что скопировали его полностью.")
            return
        try:
            CredentialStore(self.cred_name).set(secret)
        except CredentialError as exc:
            QMessageBox.warning(self, "API-ключ", f"Не удалось сохранить ключ:\n{exc}")
            return
        self.key_edit.clear()
        self._refresh_llm_status()
        self._update_llm_buttons()
        QMessageBox.information(self, "API-ключ", "Ключ сохранён в Windows Credential Manager. В settings.json и логи он не записывается.")

    def _delete_key(self) -> None:
        ans = QMessageBox.question(self, "Удалить ключ", "Удалить API-ключ из Windows Credential Manager?",
                                   QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if ans != QMessageBox.Yes:
            return
        try:
            CredentialStore(self.cred_name).delete()
        except CredentialError as exc:
            QMessageBox.warning(self, "API-ключ", f"Не удалось удалить ключ:\n{exc}")
        self._refresh_llm_status()
        self._update_llm_buttons()

    def _test_llm(self) -> None:
        if self._llm_busy:
            return
        base_url = self.base_url_edit.text().strip()
        model = self.model_edit.text().strip()
        if not (base_url and model):
            QMessageBox.information(self, "Проверка LLM", "Укажите Base URL и модель.")
            return
        if not base_url.lower().startswith(("http://", "https://")):
            QMessageBox.warning(self, "Проверка LLM", "Base URL должен начинаться с http:// или https://")
            return
        temp_settings = {
            "llm_enabled": True,
            "llm_base_url": base_url,
            "llm_model": model,
            "llm_credential_name": self.cred_name,
        }
        bridge = LLMBridge(self.storage, credential_store=CredentialStore(self.cred_name), settings=temp_settings, timeout=15.0)
        self._llm_busy = True
        self.key_status_label.setText("Проверка подключения к LLM…")
        self._update_llm_buttons()

        def job(progress_cb):
            progress_cb("LLM: проверка подключения…", 50)
            return bridge.ping(timeout=15.0)

        worker = TaskWorker(job, self)
        worker.succeeded.connect(self._test_done)
        worker.failed.connect(lambda m: self._test_done({"ok": False, "error": str(m)[:200]}))
        worker.finished.connect(worker.deleteLater)
        self._llm_worker = worker
        worker.start()

    def _test_done(self, result: Any) -> None:
        self._llm_busy = False
        self._refresh_llm_status()
        self._update_llm_buttons()
        res = result if isinstance(result, dict) else {"ok": False, "error": "неизвестный ответ"}
        if res.get("ok"):
            self.key_status_label.setText(
                f"Подключение успешно: модель {res.get('model') or self.model_edit.text().strip()} ответила за {res.get('elapsed', '—')} с."
            )
        else:
            self.key_status_label.setText(f"Проверка не удалась: {res.get('error', '—')}")
            QMessageBox.warning(self, "Проверка LLM", f"LLM недоступен:\n{res.get('error', '—')}")

    def _save_settings(self) -> None:
        if self._ai_busy or self._llm_busy:
            return
        base_url = self.base_url_edit.text().strip()
        model = self.model_edit.text().strip()
        if self.llm_enabled_cb.isChecked() and base_url and not base_url.lower().startswith(("http://", "https://")):
            QMessageBox.warning(self, "LLM", "Base URL должен начинаться с http:// или https://")
            return
        patch: dict[str, Any] = {
            "ai_engines_enabled": bool(self.use_ai_cb.isChecked()),
            "llm_enabled": bool(self.llm_enabled_cb.isChecked()),
            "llm_base_url": base_url,
            "llm_model": model,
            "llm_credential_name": self.cred_name,
            "scenario_up_pct": float(self.up_spin.value()),
            "scenario_down_pct": float(self.down_spin.value()),
        }
        for key in ENGINE_ORDER:
            patch[f"ai_engine_{key}"] = bool(self.engine_cbs[key].isChecked())
        self.storage.save_settings(patch)
        self.accept()
