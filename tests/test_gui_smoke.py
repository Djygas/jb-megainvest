# -*- coding: utf-8 -*-
"""Headless smoke-тест GUI v6.0 (offscreen Qt): главное окно, сценарии, AI/LLM-диалоги."""
from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("JB_MEGA_NO_AUTOSTART", "1")

pytest.importorskip("PySide6")

from mega_invest.data import MarketData  # noqa: E402
from mega_invest.forecast import ForecastEngine  # noqa: E402
from mega_invest.instruments import get_instrument  # noqa: E402
from mega_invest.storage import Storage  # noqa: E402
from tests.conftest import make_ohlcv  # noqa: E402


class _Data:
    def get(self, ins, *, force=False, progress=None):
        df = make_ohlcv(480, seed=6)
        return MarketData(instrument=ins, df=df, source="GUI smoke", live_price=float(df["Close"].iloc[-1]),
                          prev_close=float(df["Close"].iloc[-2]), currency="RUB")


class _News:
    def get_news(self, ins, *, force=False):
        return {"items": [{"title": "Сбербанк увеличил прибыль", "source": "Тест", "published": "23.12.2026 10:00",
                           "score": 0.7, "label": "позитивная", "label_key": "positive", "excerpt": "Прибыль выросла",
                           "link": ""}],
                "score": 0.7, "label": "позитивный", "label_key": "positive", "count": 1,
                "sources": ["Тест"], "errors": [], "general_fallback": False, "fetched_at": "23.12.2026 10:05",
                "heuristic": True}


@pytest.fixture(scope="module")
def qt_app():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


def test_main_window_applies_result_and_opens_dialogs(qt_app, tmp_path):
    from mega_invest.gui.dialogs import HelpDialog, HistoryDialog
    from mega_invest.gui.dialogs_ai import AISettingsDialog, ExplainDialog, ReportAnalysisDialog
    from mega_invest.gui.main_window import MainWindow
    from mega_invest.llm_bridge import LLMBridge, fallback_explanation

    storage = Storage(tmp_path / "data")
    eng = ForecastEngine(storage=storage, data_service=_Data(), news_service=_News(), mc_paths=250)
    r = eng.forecast(get_instrument("SBER"), days=14, fast=True, include_backtest=False, include_news=True)
    fake_engine = SimpleNamespace(forecast=lambda *a, **k: r)
    window = MainWindow(storage=storage, engine=fake_engine, auto_start=False)
    try:
        window._apply_result(r)
        qt_app.processEvents()
        assert window.current_result is r
        assert window.chart.mode == "result"
        assert window.scenario_flow.count() >= 4  # 4 сценарные плашки + вероятности
        assert window.why_btn.isEnabled() is True
        assert "P(рост" in window.status_label.text()
        assert window.ai_status_label.text() != ""
        # переключение вкладок не должно падать
        for i in range(window.tabs.count()):
            window.tabs.setCurrentIndex(i)
            qt_app.processEvents()
        # заглушки/ошибки
        window._populate_scenarios(None)
        assert window.why_btn.isEnabled() is False
        window._populate_scenarios(r)
        assert "residual" not in window.ai_status_label.text().lower()
        # «Почему такой прогноз?» при настроенном LLM — фоновый TaskWorker и окно с ответом LLM
        import time as _time

        class _FakeReadyBridge:
            def is_configured(self):
                return True

            def explain_forecast(self, result):
                return {"ok": True, "source": "llm", "model": "test-model", "elapsed": 0.1,
                        "text": "LLM-объяснение прогноза без изменения чисел."}

        real_bridge = window.llm_bridge
        window.llm_bridge = _FakeReadyBridge()
        opened_llm: list[dict] = []
        orig_exec = ExplainDialog.exec
        ExplainDialog.exec = lambda self: (opened_llm.append(dict(self.payload)), 0)[1]  # type: ignore[assignment]
        try:
            window._on_why_clicked()
            deadline = _time.time() + 15.0
            while _time.time() < deadline and not opened_llm:
                qt_app.processEvents()
                _time.sleep(0.02)
        finally:
            ExplainDialog.exec = orig_exec  # type: ignore[assignment]
            window.llm_bridge = real_bridge
        assert opened_llm and opened_llm[0]["ok"] is True and opened_llm[0]["source"] == "llm"
        assert "LLM-объяснение" in opened_llm[0]["text"]
        assert window._busy is False
        # диалоги создаются без ошибок
        payload = {"ok": False, "source": "fallback", "reason": "llm_not_configured", "text": fallback_explanation(r)}
        dlg = ExplainDialog(payload, window)
        assert dlg.windowTitle().startswith("Почему такой прогноз?")
        dlg.close()
        ai_dlg = AISettingsDialog(storage, window.ai_service, window.llm_bridge, window)
        assert len(ai_dlg.engine_cbs) == 2
        assert ai_dlg.up_spin.value() == 10.0 and ai_dlg.down_spin.value() == 10.0
        assert not ai_dlg.models_btn.isEnabled()  # AI Pack не установлен в tmp-хранилище
        assert "AI Pack не установлен" in ai_dlg.ai_status_label.text()
        ai_dlg.close()
        rep = ReportAnalysisDialog(window.llm_bridge, window)
        assert rep.run_btn.isEnabled() is False  # LLM не настроен
        rep.close()
        hist = HistoryDialog(storage, window)
        assert hist.table.rowCount() >= 1
        hist.close()
        help_dlg = HelpDialog(window)
        assert "v6.0" in help_dlg.windowTitle() or "6.0" in help_dlg.windowTitle()
        help_dlg.close()
    finally:
        window.close()


def test_settings_dialog_saves_thresholds_and_no_key_in_settings(qt_app, tmp_path):
    from mega_invest.ai_engines import AIEngineService
    from mega_invest.gui.dialogs_ai import AISettingsDialog
    from mega_invest.llm_bridge import LLMBridge

    storage = Storage(tmp_path / "data")
    svc = AIEngineService(storage)
    bridge = LLMBridge(storage)
    dlg = AISettingsDialog(storage, svc, bridge)
    dlg.up_spin.setValue(15.0)
    dlg.down_spin.setValue(7.5)
    dlg.base_url_edit.setText("https://api.example.test/v1")
    dlg.model_edit.setText("demo-model")
    dlg.llm_enabled_cb.setChecked(True)
    dlg.use_ai_cb.setChecked(False)
    dlg._save_settings()
    saved = storage.load_settings()
    assert saved["scenario_up_pct"] == 15.0 and saved["scenario_down_pct"] == 7.5
    assert saved["llm_enabled"] is True and saved["llm_base_url"] == "https://api.example.test/v1"
    assert saved["llm_model"] == "demo-model" and saved["ai_engines_enabled"] is False
    import json as _json

    raw = (storage.root / "settings.json").read_text(encoding="utf-8")
    saved_raw = _json.loads(raw)
    # ключа/секрета среди настроек нет — только имя credential-записи
    assert "llm_api_key" not in saved_raw and "api_key" not in saved_raw and "secret" not in raw.lower()
    assert "sk-" not in raw and "demo-key" not in raw
    assert saved_raw["llm_credential_name"].startswith("jb_megainvest")
    dlg.close()
