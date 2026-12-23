# -*- coding: utf-8 -*-
"""Формирование Markdown-отчёта о прогнозе."""
from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

from . import APP_NAME, APP_TAGLINE, __version__
from .formatting import fmt_money, fmt_number, fmt_pct, fmt_ratio
from .indicators import INDICATOR_GROUPS
from .resources import asset_path
from .storage import Storage


def _indicator_value(last, col: str, fmt: str) -> str:
    if col not in last.index:
        return "—"
    try:
        v = float(last[col])
    except (TypeError, ValueError):
        return "—"
    if v != v:  # NaN
        return "—"
    if fmt == "price":
        return fmt_money(v, "", 2 if abs(v) >= 1000 else 3 if abs(v) >= 1 else 4)
    if fmt == "ratio":
        return fmt_ratio(v, 3 if abs(v) < 10 else 2)
    if fmt == "ratio2":
        return f"×{v:.2f}"
    if fmt == "pct":
        return fmt_pct(v, digits=2)
    if fmt == "pct2":
        return f"{v * 100:.2f}%"
    if fmt == "num0":
        return f"{v:.0f}"
    if fmt == "num1":
        return f"{v:.1f}"
    if fmt == "num2":
        return f"{v:.2f}"
    if fmt == "num3":
        return f"{v:.3f}"
    if fmt == "num4":
        return f"{v:.4f}"
    if fmt == "big":
        return fmt_number(v, 0)
    return fmt_number(v, 2)


def indicator_value(last, col: str, fmt: str) -> str:
    """Публичный помощник форматирования значения индикатора (используется в GUI и отчёте)."""
    return _indicator_value(last, col, fmt)


def build_markdown_report(r, *, creator: str = "") -> str:
    ins = r.instrument
    cur = r.currency
    md: list[str] = []
    md.append('<p align="center"><img src="jb_invest_logo.png" width="132" alt="JB Invest"></p>')
    md.append("")
    md.append(f"# {APP_NAME} {APP_TAGLINE} — инвестиционный прогноз")
    md.append("")
    md.append("*Официальный клиент JB INVEST*")
    md.append("")
    md.append(f"**Инструмент:** {ins.name} ({ins.ticker})  ")
    md.append(f"**Категория:** {ins.category}  ")
    md.append(f"**Сформировано:** {datetime.now().strftime('%d.%m.%Y %H:%M:%S')}  ")
    md.append(f"**Источник данных:** {r.source}, данные на {r.data_date}" + (" (кэш)" if r.stale else "") + "  ")
    if creator:
        md.append(f"**Пользователь:** {creator}  ")
    md.append("")
    sc = r.scenarios or {}
    probs = sc.get("probabilities") or {}
    sp = r.scenario_paths or {}
    qinfo = r.quantile_forecast or {}
    md.append("## 1. Резюме")
    md.append("")
    md.append("| Показатель | Значение |")
    md.append("|---|---|")
    md.append(f"| Текущая цена | {fmt_money(r.current_price, cur)} |")
    md.append(f"| Изменение за день | {fmt_pct(r.change_pct)} |")
    md.append(f"| Горизонт прогноза | {r.horizon} торговых дней |")
    md.append(f"| Прогноз изменения цены | **{fmt_pct(r.total_return_pct)}** |")
    md.append(f"| Центральная оценка (p50) | {fmt_money(r.target_price, cur)} |")
    md.append(f"| 95%-диапазон (p2.5–p97.5) | {fmt_money(r.lower[-1], cur)} — {fmt_money(r.upper[-1], cur)} |")
    if sp.get("p05") and sp.get("p95"):
        md.append(f"| 90%-диапазон (p05–p95) | {fmt_money(sp['p05'][-1], cur)} — {fmt_money(sp['p95'][-1], cur)} |")
    if probs:
        up_x = float(probs.get("up_pct", 10.0))
        down_y = float(probs.get("down_pct", 10.0))
        md.append(f"| P(рост) по квантильной модели | {float(probs.get('prob_up', 50.0)):.1f}% |")
        md.append(f"| P(рост > +{up_x:g}%) | {float(probs.get('prob_up_threshold', 0.0)):.1f}% |")
        md.append(f"| P(снижение > {down_y:g}%) | {float(probs.get('prob_down_threshold', 0.0)):.1f}% |")
    if sc.get("corridor_width_pct") is not None:
        md.append(f"| Ширина коридора p95/p50 | +{float(sc.get('corridor_width_pct') or 0.0):.1f}% |")
    md.append(f"| Квантильная модель | {sc.get('quantile_model') or qinfo.get('model', '—')} |")
    md.append(f"| Сигнал | **{r.signal}** |")
    md.append(f"| Уверенность модели (эвристика) | {r.confidence:.0f}% |")
    md.append(f"| Тренд (классификатор) | {r.trend_label} (вероятность роста {r.trend_up_prob * 100:.0f}%) |")
    md.append(f"| Multi-timeframe | {r.mtf.get('verdict', '—')} ({r.mtf.get('overall_score', 0.0):+.2f}) |")
    md.append(f"| Технический вердикт | {r.tech_summary.get('verdict', '—')} |")
    md.append(f"| Риск | {r.risk['risk_level']} ({r.risk['risk_score']}/10) |")
    md.append("")
    md.append("### Сценарии и вероятности")
    md.append("")
    cards = sc.get("cards") or []
    if cards:
        md.append("| Сценарий | Уровень | Цена на конце горизонта | Доходность | Интерпретация |")
        md.append("|---|---:|---:|---:|---|")
        for c in cards:
            md.append(
                f"| {c.get('label', '—')} | p{int(round(float(c.get('level', 0.0)) * 100)):02d} | "
                f"{fmt_money(c.get('price'), cur)} | {fmt_pct(c.get('return_pct'))} | {c.get('prob_text', '')} |"
            )
        md.append("")
    if probs:
        up_x = float(probs.get("up_pct", 10.0))
        down_y = float(probs.get("down_pct", 10.0))
        md.append(
            f"Расчётные вероятности (квантильная модель): P(рост) ≈ {float(probs.get('prob_up', 50.0)):.1f}%; "
            f"P(рост > +{up_x:g}%) ≈ {float(probs.get('prob_up_threshold', 0.0)):.1f}%; "
            f"P(снижение > {down_y:g}%) ≈ {float(probs.get('prob_down_threshold', 0.0)):.1f}%."
        )
        md.append("")
    dd = sc.get("drawdown") or {}
    if any(dd.get(k) is not None for k in ("dd_5pct", "dd_10pct", "dd_20pct")):
        dd_bits = [f"P(просадка > {t:g}%) ≈ {float(dd.get(f'dd_{int(t)}pct')):.1f}%"
                   for t in (5, 10, 20) if dd.get(f"dd_{int(t)}pct") is not None]
        md.append("Внутри горизонта (блочный бутстрэп, откалиброванный по ширине квантилей): " + "; ".join(dd_bits) + ".")
        md.append("")
    cal = sc.get("calibration") or {}
    if cal.get("available"):
        md.append(
            f"Калибровка OOF (n={int(cal.get('n_oof') or 0)}): покрытие 95%-коридора {float(cal.get('coverage_95') or 0.0):.1f}% "
            f"(цель ~95%), 90%-коридора {float(cal.get('coverage_90') or 0.0):.1f}% (цель ~90%), 50%-коридора "
            f"{float(cal.get('coverage_50') or 0.0):.1f}%; pinball-loss {float(cal.get('pinball_loss') or 0.0):.5f}. "
            f"Изотоническая калибровка вероятностей: {'применена (версия ' + str(cal.get('version') or '—') + ')' if cal.get('applied') else 'не применялась'}."
        )
        md.append("")
    md.append("> Числа — расчётные оценки моделей; вероятности не являются гарантией исхода. "
              "Квантильные траектории по дням используют масштаб sqrt(t/h); просадка оценивается отдельным блочным бутстрэпом.")
    md.append("")
    md.append("## 2. Аналитический комментарий")
    md.append("")
    for line in r.analysis:
        md.append(line)
        md.append("")
    md.append("## 3. Прогноз по дням")
    md.append("")
    md.append("Колонки: p25/p75 — 50%-диапазон, p2.5/p97.5 — 95%-диапазон (расчётные квантили, не гарантия).")
    md.append("")
    md.append("| День | Дата | Цена (p50) | p25 | p75 | Нижняя 95% (p2.5) | Верхняя 95% (p97.5) | Изм. к текущей | За день |")
    md.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    p_dec = 4 if r.current_price < 10 else 2
    for row in r.forecast_table:
        p25 = row.get("p25", row["price"])
        p75 = row.get("p75", row["price"])
        md.append(
            f"| {row['day']} | {row['date']} | {fmt_money(row['price'], '', p_dec)} | "
            f"{fmt_money(p25, '', p_dec)} | {fmt_money(p75, '', p_dec)} | "
            f"{fmt_money(row['lower'], '', p_dec)} | {fmt_money(row['upper'], '', p_dec)} | "
            f"{fmt_pct(row['change_pct'])} | {fmt_pct(row['daily_change_pct'], digits=3)} {row['arrow']} |"
        )
    md.append("")
    md.append("## 4. Технический анализ")
    md.append("")
    md.append(f"**Вердикт:** {r.tech_summary.get('verdict', '—')} — покупка: {r.tech_summary.get('buy', 0)}, "
              f"продажа: {r.tech_summary.get('sell', 0)}, нейтрально: {r.tech_summary.get('neutral', 0)}.")
    md.append("")
    md.append("| Индикатор | Значение | Сигнал | Комментарий |")
    md.append("|---|---|---|---|")
    for s in r.tech_signals:
        md.append(f"| {s['name']} | {s['value']} | {s['signal']} | {s['comment']} |")
    md.append("")
    md.append("### Детальные значения индикаторов")
    md.append("")
    if r.indicators_df is not None and len(r.indicators_df):
        last = r.indicators_df.iloc[-1]
        for group, items in INDICATOR_GROUPS:
            md.append(f"**{group}**")
            md.append("")
            md.append("| Индикатор | Значение |")
            md.append("|---|---:|")
            for label, col, fmt in items:
                md.append(f"| {label} | {_indicator_value(last, col, fmt)} |")
            md.append("")
    md.append("### Multi-timeframe")
    md.append("")
    md.append("| Таймфрейм | Оценка | Вердикт |")
    md.append("|---|---:|---|")
    for key, tf in r.mtf.get("timeframes", {}).items():
        md.append(f"| {tf.get('label', key)} | {tf.get('score', 0.0):+.2f} | {tf.get('verdict', '—')} |")
    md.append("")
    md.append("### Паттерны")
    md.append("")
    if r.patterns:
        for p in r.patterns:
            md.append(f"- **{p['name']}** — {p['direction_ru']}, выраженность {p['strength'] * 100:.0f}%. {p['description']}")
    else:
        md.append("Выраженных паттернов не обнаружено.")
    md.append("")
    md.append("## 5. Риски и ключевые уровни")
    md.append("")
    rk = r.risk
    md.append("| Метрика | Значение |")
    md.append("|---|---:|")
    md.append(f"| VaR 95% (дневной) | {fmt_pct(rk['var_95'])} |")
    md.append(f"| VaR 99% (дневной) | {fmt_pct(rk['var_99'])} |")
    md.append(f"| CVaR 95% (дневной) | {fmt_pct(rk['cvar_95'])} |")
    md.append(f"| Годовая волатильность | {rk['annual_volatility']:.2f}% |")
    md.append(f"| Sharpe Ratio | {fmt_ratio(rk['sharpe'])} |")
    md.append(f"| Sortino Ratio | {fmt_ratio(rk['sortino'])} |")
    md.append(f"| Максимальная просадка (2 года) | {rk['max_drawdown']:.2f}% |")
    md.append(f"| Среднегодовая доходность (CAGR) | {fmt_pct(rk['annual_return'])} |")
    md.append(f"| Calmar Ratio | {fmt_ratio(rk['calmar'])} |")
    if rk.get("corridor_width_pct") is not None:
        md.append(f"| Ширина прогнозного коридора p95/p50 | +{float(rk.get('corridor_width_pct') or 0.0):.2f}% |")
        md.append(f"| Вклад ширины коридора в риск (0–2) | {int(rk.get('corridor_risk_points') or 0)} |")
        md.append(f"| Оценка риска без коридора | {int(rk.get('base_risk_score') or 0)}/10 |")
    md.append("")
    if rk.get("risk_factors"):
        md.append("**Факторы риска:**")
        for f in rk["risk_factors"]:
            md.append(f"- {f}")
        md.append("")
    md.append("**Рекомендации по управлению риском:**")
    md.append("")
    for rec in rk.get("recommendations", []):
        md.append(f"- {rec}")
    md.append("")
    lv = r.levels
    md.append("| Уровень | Значение |")
    md.append("|---|---:|")
    for label, key in [
        ("Текущая цена", None), ("Целевая цена", "target"), ("Верхняя граница 95%", "upper_95"),
        ("Нижняя граница 95%", "lower_95"), ("Поддержка (20 торг. дней)", "support"),
        ("Сопротивление (20 торг. дней)", "resistance"), ("ATR (14)", "atr"),
        ("Стоп-лосс для лонга (1.5 ATR)", "stop_long"), ("Стоп-лосс для шорта (1.5 ATR)", "stop_short"),
    ]:
        val = r.current_price if key is None else lv.get(key)
        md.append(f"| {label} | {fmt_money(val, cur)} |")
    if lv.get("rr_long") is not None:
        md.append(f"| Риск/прибыль (лонг) | {lv['rr_long']:.2f} |")
    if lv.get("rr_short") is not None:
        md.append(f"| Риск/прибыль (шорт) | {lv['rr_short']:.2f} |")
    md.append("")
    md.append("## 6. Новости и тональность")
    md.append("")
    nw = r.news
    if nw.get("items"):
        md.append(f"**Словарная оценка:** {nw.get('label', '—')} ({nw.get('score', 0.0):+.2f}); заголовков: {nw.get('count', 0)}; "
                  f"источники: {', '.join(nw.get('sources', [])) or '—'}. Метод: словарная эвристика (не LLM).")
        llm_n = nw.get("llm")
        if isinstance(llm_n, dict) and llm_n.get("ok"):
            md.append("")
            md.append(f"**LLM-оценка:** {llm_n.get('label', '—')} ({float(llm_n.get('score') or 0.0):+.2f}), модель {llm_n.get('model', '—')}; "
                      f"заголовков оценено: {llm_n.get('count', 0)}. {llm_n.get('note', '')}")
        elif isinstance(llm_n, dict) and llm_n.get("error"):
            md.append("")
            md.append(f"**LLM-оценка:** недоступна ({str(llm_n.get('error'))[:120]}) — использована словарная эвристика.")
        if nw.get("general_fallback"):
            md.append("")
            md.append("> По активу найдено мало новостей — показан общий новостной фон.")
        md.append("")
        for it in nw["items"]:
            link = f" — [ссылка]({it['link']})" if it.get("link") else ""
            llm_bit = ""
            if it.get("llm_label") is not None:
                llm_bit = f" · LLM: {it.get('llm_label')} ({float(it.get('llm_score') or 0.0):+.2f})"
                if it.get("llm_reason"):
                    llm_bit += f" — {it['llm_reason']}"
            md.append(f"- [{it.get('label', '—')}] **{it['title']}** — {it.get('source', '')}, {it.get('published', '')}{link}{llm_bit}")
    else:
        md.append("Новости недоступны или не загружались.")
    md.append("")
    md.append("## 7. ML-модели и бэктест")
    md.append("")
    md.append(f"- Признаков: {r.feature_count}; обучающих наблюдений: {r.train_samples}; горизонт: {r.horizon} торг. дней.")
    md.append(f"- Сжатие дневного дрейфа: {r.drift_shrink:.2f}; ожидаемый случайный размах за горизонт: ±{r.expected_move_pct:.2f}%.")
    md.append(f"- Компоненты уверенности: согласие моделей {r.confidence_parts['agreement']:.0f}%, сила сигнала "
              f"{r.confidence_parts['strength']:.0f}%, бэктест {r.confidence_parts['backtest']:.0f}%, MTF {r.confidence_parts['mtf']:.0f}%, "
              f"тренд {r.confidence_parts['trend']:.0f}%.")
    md.append("")
    md.append("| Модель | Вес | MAE (walk-forward / OOS) | Точность направления | Статус |")
    md.append("|---|---:|---:|---:|---|")
    for m in r.models:
        mae = "—" if m.get("mae") is None else f"{m['mae']:.6f}"
        acc = "—" if m.get("dir_accuracy") is None else f"{float(m['dir_accuracy']) * 100:.1f}%"
        if m.get("ok"):
            status = "OK"
            if m.get("external"):
                status = "AI-движок" + (" · гейт пройден" if m.get("passed_gate") else " · вес 0")
                if m.get("note"):
                    status += f": {m['note']}"
        else:
            status = f"недоступна: {m.get('error', '')}"
        md.append(f"| {m['label']} | {float(m.get('weight') or 0.0) * 100:.1f}% | {mae} | {acc} | {status} |")
    md.append("")
    if qinfo:
        cal = (r.scenarios or {}).get("calibration") or {}
        md.append(
            f"- Квантильная модель: {qinfo.get('model', '—')} (резерв: {'да' if qinfo.get('fallback') else 'нет'})."
        )
        if cal.get("available"):
            md.append(
                f"- OOF-калибровка (n={int(cal.get('n_oof') or 0)}): покрытие 95%-коридора {float(cal.get('coverage_95') or 0.0):.1f}%, "
                f"90%-коридора {float(cal.get('coverage_90') or 0.0):.1f}%, 50%-коридора {float(cal.get('coverage_50') or 0.0):.1f}%, "
                f"pinball-loss {float(cal.get('pinball_loss') or 0.0):.5f}."
            )
        md.append("")
    ai_rows = [m for m in r.models if m.get("external")]
    if ai_rows:
        md.append("### AI-движки (AI Pack, опционально)")
        md.append("")
        for m in ai_rows:
            orig = next((e for e in (r.external_engines or []) if f"ai_{e.get('key')}" == m.get("key")), {})
            val = orig.get("validation") or {}
            md.append(f"- **{m.get('label')}** — {'доступен' if m.get('ok') else 'недоступен'}: {m.get('note') or m.get('error') or '—'}")
            if val.get("origins"):
                md.append(f"  - OOS-окон: {val.get('n_origins', 0)}; MAE {val.get('mae')}; наивный MAE {val.get('zero_mae')}; "
                          f"skill {val.get('skill')}; направление {val.get('dir_accuracy')}%.")
        md.append("")
    bt = r.backtest
    if bt:
        md.append("**Walk-forward бэктест:**")
        md.append("")
        md.append(f"- Модель бэктеста: {bt['model']}; тестовых дней: {bt['test_days']}; переобучение каждые {bt['retrain_every']} дн.")
        md.append(f"- Точность направления: {bt['direction_accuracy']:.1f}% ({bt['reliability']}).")
        md.append(f"- MAE: {bt['mae_pct']:.3f}%; RMSE: {bt['rmse_pct']:.3f}%; IC (Spearman): {bt['ic']:.3f}.")
        md.append(f"- Стратегия: {fmt_pct(bt['strategy_return'])}; buy & hold: {fmt_pct(bt['buy_hold_return'])}; "
                  f"превышение: {fmt_pct(bt['excess_return'])}; сделок: {bt['trades']}; издержки: {bt['cost_per_side_pct']:.2f}% за сторону.")
        if bt.get("win_rate") is not None:
            md.append(f"- Доля прибыльных длинных дней: {bt['win_rate']:.1f}%; макс. просадка стратегии: {bt['max_drawdown_strategy']:.2f}%.")
    else:
        md.append("Бэктест не рассчитан.")
    md.append("")
    md.append("## 8. Важная информация")
    md.append("")
    md.append("Материал подготовлен автоматически программой JB MegaInvest и носит исключительно информационный характер. "
              "Он не является индивидуальной инвестиционной рекомендацией, офертой или гарантией доходности. "
              "Прогнозы основаны на исторических данных и вероятностных моделях; фактический результат может существенно отличаться. "
              "Решения и риски — за пользователем.")
    md.append("")
    if r.warnings:
        md.append("**Предупреждения:**")
        for w in r.warnings:
            md.append(f"- {w}")
        md.append("")
    md.append(f"*{APP_NAME} {APP_TAGLINE} ({__version__})*")
    return "\n".join(md) + "\n"


def export_report(r, storage: Storage, *, creator: str = "") -> Path:
    # Кладём официальный логотип рядом с отчётом, чтобы картинка открывалась по относительной ссылке.
    try:
        src_logo = asset_path("jb_invest_logo_512.png")
        if src_logo.exists():
            storage.reports_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src_logo, storage.reports_dir / "jb_invest_logo.png")
    except Exception:
        pass
    text = build_markdown_report(r, creator=creator)
    return storage.save_report(r.ticker, text, extension="md")
