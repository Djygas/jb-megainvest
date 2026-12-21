# -*- coding: utf-8 -*-
"""Форматирование чисел, цен, процентов и дат для интерфейса и отчётов."""
from __future__ import annotations

import math

NBSP = "\u00a0"

PREFIX_SYMBOLS = {"USD": "$", "EUR": "€", "GBP": "£", "JPY": "¥", "HKD": "HK$", "CAD": "C$", "AUD": "A$", "INR": "₹", "CNY": "¥", "CHF": "₣"}
SUFFIX_SYMBOLS = {"RUB": "₽"}


def fmt_number(value: float | int | None, digits: int = 2) -> str:
    try:
        v = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(v):
        return "—"
    if abs(v) < 0.5 * 10 ** (-digits):
        v = 0.0
    s = f"{v:,.{digits}f}".replace(",", NBSP)
    return s


def auto_decimals(value: float) -> int:
    a = abs(float(value))
    if a >= 1000:
        return 2
    if a >= 50:
        return 2
    if a >= 1:
        return 3
    if a >= 0.01:
        return 4
    return 6


def fmt_money(value: float | None, currency: str = "", decimals: int | None = None) -> str:
    try:
        v = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(v):
        return "—"
    d = decimals if decimals is not None else (2 if abs(v) >= 100 else 4 if abs(v) >= 1 else 6)
    num = fmt_number(v, d)
    cur = (currency or "").upper()
    if cur == "%":
        return f"{num}%"
    if cur in PREFIX_SYMBOLS:
        return f"{PREFIX_SYMBOLS[cur]}{num}"
    if cur in SUFFIX_SYMBOLS:
        return f"{num}{NBSP}{SUFFIX_SYMBOLS[cur]}"
    if cur:
        return f"{num}{NBSP}{cur}"
    return num


def currency_symbol(currency: str) -> str:
    cur = (currency or "").upper()
    return PREFIX_SYMBOLS.get(cur) or SUFFIX_SYMBOLS.get(cur) or cur


def fmt_pct(value: float | None, *, signed: bool = True, digits: int = 2) -> str:
    try:
        v = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(v):
        return "—"
    if abs(v) < 0.5 * 10 ** (-digits):
        v = 0.0
    if signed:
        return f"{v:+.{digits}f}%".replace("-", "−")
    return f"{v:.{digits}f}%".replace("-", "−")


def fmt_ratio(value: float | None, digits: int = 2) -> str:
    try:
        v = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(v):
        return "—"
    s = f"{v:.{digits}f}".replace("-", "−")
    return s
