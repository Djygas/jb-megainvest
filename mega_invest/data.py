# -*- coding: utf-8 -*-
"""Загрузка рыночных данных: MOEX ISS, Yahoo Finance, Банк России + дисковый кэш.

Все источники бесплатные и не требуют API-ключей. Данные носят справочный характер.
"""
from __future__ import annotations

import logging
import math
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

from .instruments import Instrument

try:  # urllib3 2.x
    from urllib3.util.retry import Retry
except Exception:  # pragma: no cover
    Retry = None  # type: ignore

log = logging.getLogger(__name__)

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36 JB-MegaInvest/5.0"
)
YAHOO_BASES = (
    "https://query1.finance.yahoo.com",
    "https://query2.finance.yahoo.com",
)
MOEX_BASES = ("https://iss.moex.com", "http://iss.moex.com")
CBR_URL = "https://www.cbr.ru/scripts/XML_dynamic.asp"
OHLCV_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


class DataError(RuntimeError):
    """Ошибка загрузки или разбора рыночных данных."""


# --------------------------------------------------------------------------- #
# Модели данных
# --------------------------------------------------------------------------- #
@dataclass
class MarketData:
    instrument: Instrument
    df: pd.DataFrame
    source: str
    live_price: float
    prev_close: float
    currency: str
    fetched_at: datetime = field(default_factory=datetime.now)
    stale: bool = False
    warnings: list[str] = field(default_factory=list)
    exchange: str = ""

    @property
    def last_bar(self) -> datetime:
        return self.df.index[-1].to_pydatetime()

    @property
    def change_abs(self) -> float:
        return self.live_price - self.prev_close

    @property
    def change_pct(self) -> float:
        if not self.prev_close:
            return 0.0
        return (self.live_price - self.prev_close) / self.prev_close * 100.0


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #
class HttpClient:
    """Тонкая обёртка над requests с ретраями и таймаутами."""

    def __init__(self, timeout: tuple[float, float] = (6.0, 16.0), retries: int = 2) -> None:
        self.timeout = timeout
        self.last_url_used = ""
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": UA, "Accept": "*/*"})
        if Retry is not None:
            retry = Retry(
                total=retries,
                connect=retries,
                read=retries,
                status=retries,
                backoff_factor=0.35,
                status_forcelist=(429, 500, 502, 503, 504),
                allowed_methods=frozenset(["GET"]),
                raise_on_status=False,
            )
            adapter = HTTPAdapter(max_retries=retry, pool_connections=8, pool_maxsize=8)
            self.session.mount("https://", adapter)
            self.session.mount("http://", adapter)

    def get(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        timeout: tuple[float, float] | None = None,
        allow_http_fallback: bool = False,
    ) -> requests.Response:
        candidates = [url]
        if allow_http_fallback and url.startswith("https://"):
            candidates.append("http://" + url[len("https://"):])
        last_exc: Exception | None = None
        for i, candidate in enumerate(candidates):
            try:
                resp = self.session.get(candidate, params=params, timeout=timeout or self.timeout)
                if resp.status_code >= 400:
                    raise DataError(f"HTTP {resp.status_code}: {candidate.split('?')[0]}")
                self.last_url_used = candidate
                return resp
            except (requests.exceptions.SSLError, requests.exceptions.ConnectionError) as exc:
                last_exc = exc
                if i + 1 < len(candidates):
                    log.info("HTTPS недоступен для %s, пробуем HTTP: %s", candidate, exc)
                    continue
                raise DataError(f"Нет соединения: {_short_exc(exc)}") from exc
            except requests.exceptions.Timeout as exc:
                last_exc = exc
                raise DataError("Превышен таймаут запроса") from exc
            except requests.exceptions.RequestException as exc:
                last_exc = exc
                raise DataError(f"Ошибка сети: {_short_exc(exc)}") from exc
        raise DataError(f"Ошибка сети: {_short_exc(last_exc)}")

    def get_json(self, url: str, *, params: dict[str, Any] | None = None, timeout: tuple[float, float] | None = None,
                 allow_http_fallback: bool = False) -> dict[str, Any]:
        resp = self.get(url, params=params, timeout=timeout, allow_http_fallback=allow_http_fallback)
        try:
            data = resp.json()
        except ValueError as exc:
            raise DataError("Источник вернул некорректный JSON") from exc
        if not isinstance(data, dict):
            raise DataError("Неожиданный формат ответа источника")
        return data

    def get_text(self, url: str, *, params: dict[str, Any] | None = None, timeout: tuple[float, float] | None = None,
                 allow_http_fallback: bool = False, encoding: str | None = None) -> str:
        resp = self.get(url, params=params, timeout=timeout, allow_http_fallback=allow_http_fallback)
        if encoding:
            return resp.content.decode(encoding, errors="replace")
        # requests угадывает кодировку по заголовкам; RSS обычно UTF-8
        try:
            return resp.content.decode(resp.encoding or "utf-8", errors="replace")
        except LookupError:
            return resp.content.decode("utf-8", errors="replace")


def _short_exc(exc: Exception | None) -> str:
    if exc is None:
        return "неизвестная ошибка"
    text = str(exc) or exc.__class__.__name__
    return text[:180]


def _safe_float(value: Any) -> float | None:
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- #
# Разбор и очистка
# --------------------------------------------------------------------------- #
def clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Приводит таблицу к каноническому виду: DatetimeIndex + Open/High/Low/Close/Volume."""
    if df is None or len(df) == 0:
        raise DataError("Пустые данные")
    out = df.copy()
    for col in OHLCV_COLUMNS:
        if col not in out.columns:
            out[col] = 0.0 if col == "Volume" else np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.index, errors="coerce")
    else:
        out.index = pd.to_datetime(out.index)
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_localize(None)
    out.index = out.index.normalize()
    out = out[~out.index.isna()]
    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.dropna(subset=["Open", "High", "Low", "Close"])
    for col in ("Open", "High", "Low", "Close"):
        out = out[out[col] > 0]
    out["Volume"] = out["Volume"].fillna(0.0).clip(lower=0.0)
    # согласованность OHLC
    out["High"] = out[["High", "Open", "Close"]].max(axis=1)
    out["Low"] = out[["Low", "Open", "Close"]].min(axis=1)
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    out = out[OHLCV_COLUMNS].astype(float)
    out.index.name = "Date"
    if len(out) == 0:
        raise DataError("После очистки не осталось данных")
    return out


def parse_yahoo_chart(payload: dict[str, Any], symbol: str = "") -> tuple[pd.DataFrame, dict[str, Any]]:
    """Разбирает ответ ``/v8/finance/chart`` в (DataFrame, meta)."""
    chart = payload.get("chart") or {}
    err = chart.get("error")
    if err:
        desc = err.get("description") if isinstance(err, dict) else str(err)
        raise DataError(f"Yahoo Finance: {desc}")
    results = chart.get("result") or []
    if not results:
        raise DataError("Yahoo Finance: пустой результат")
    res = results[0]
    meta = res.get("meta") or {}
    ts = res.get("timestamp") or []
    quotes = (res.get("indicators") or {}).get("quote") or []
    if not ts or not quotes:
        raise DataError("Yahoo Finance: нет котировок")
    q = quotes[0] or {}
    n = len(ts)

    def col(name: str) -> list[Any]:
        arr = list(q.get(name) or [])
        if len(arr) < n:
            arr.extend([None] * (n - len(arr)))
        return arr[:n]

    opens, highs, lows, closes, vols = (col(k) for k in ("open", "high", "low", "close", "volume"))
    rows: list[dict[str, Any]] = []
    for i, t in enumerate(ts):
        close = _safe_float(closes[i])
        if close is None or close <= 0:
            continue
        try:
            d = datetime.fromtimestamp(int(t), tz=timezone.utc).date()
        except (TypeError, ValueError, OSError):
            continue
        o = _safe_float(opens[i]) or close
        h = _safe_float(highs[i]) or max(o, close)
        low = _safe_float(lows[i]) or min(o, close)
        v = _safe_float(vols[i]) or 0.0
        rows.append({"Date": d, "Open": o, "High": h, "Low": low, "Close": close, "Volume": max(v, 0.0)})
    if not rows:
        raise DataError("Yahoo Finance: нет валидных свечей")
    frame = pd.DataFrame(rows).set_index("Date")
    df = clean_ohlcv(frame)
    live = _safe_float(meta.get("regularMarketPrice"))
    if not live or live <= 0:
        live = float(df["Close"].iloc[-1])
    prev = float(df["Close"].iloc[-2]) if len(df) >= 2 else live
    info = {
        "currency": str(meta.get("currency") or ""),
        "exchange": str(meta.get("exchangeName") or meta.get("fullExchangeName") or ""),
        "symbol": str(meta.get("symbol") or symbol),
        "live_price": float(live),
        "prev_close": float(prev),
        "market_time": meta.get("regularMarketTime"),
    }
    return df, info


def parse_moex_candles(payload: dict[str, Any]) -> pd.DataFrame:
    """Разбирает блок ``candles`` ответа MOEX ISS."""
    block = payload.get("candles") or {}
    cols = block.get("columns") or []
    rows = block.get("data") or []
    if not cols or not rows:
        return pd.DataFrame(columns=OHLCV_COLUMNS)
    records: list[dict[str, Any]] = []
    for row in rows:
        rec = dict(zip(cols, row))
        begin = str(rec.get("begin") or "")
        if len(begin) < 10:
            continue
        records.append({
            "Date": begin[:10],
            "Open": rec.get("open"),
            "High": rec.get("high"),
            "Low": rec.get("low"),
            "Close": rec.get("close"),
            "Volume": rec.get("volume") or 0.0,
        })
    if not records:
        return pd.DataFrame(columns=OHLCV_COLUMNS)
    frame = pd.DataFrame(records).set_index("Date")
    return frame


def parse_moex_quote(payload: dict[str, Any], is_index: bool = False) -> dict[str, float | None]:
    """Извлекает последнюю цену и предыдущее закрытие из ответа MOEX ISS."""

    def block_dicts(name: str) -> list[dict[str, Any]]:
        block = payload.get(name) or {}
        cols = block.get("columns") or []
        rows = block.get("data") or []
        return [dict(zip(cols, r)) for r in rows] if cols and rows else []

    sec_rows = block_dicts("securities")
    md_rows = block_dicts("marketdata")
    sec = sec_rows[0] if sec_rows else {}
    md = md_rows[0] if md_rows else {}
    price = None
    keys = ("CURRENTVALUE", "LASTVALUE", "LAST", "CLOSEPRICE", "MARKETPRICE", "LCLOSEPRICE", "WAPRICE") if is_index else \
        ("LAST", "CLOSEPRICE", "MARKETPRICE", "LCLOSEPRICE", "WAPRICE", "CURRENTVALUE")
    for key in keys:
        v = _safe_float(md.get(key))
        if v and v > 0:
            price = v
            break
    prev = None
    for key in ("PREV_DAY_CLOSE", "PREVPRICE", "PREVLEGALCLOSEPRICE"):
        v = _safe_float(sec.get(key))
        if v and v > 0:
            prev = v
            break
    if price is None:
        v = _safe_float(md.get("PREVPRICE")) or _safe_float(sec.get("PREVPRICE"))
        price = v
    return {"price": price, "prev_close": prev}


def parse_cbr_xml(xml_text: str) -> pd.DataFrame:
    """Разбирает XML-динамику курса ЦБ РФ (windows-1251) в DataFrame."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise DataError("Банк России: некорректный XML") from exc
    records: list[dict[str, Any]] = []
    for rec in root.findall(".//Record"):
        d = rec.attrib.get("Date", "")
        raw = (rec.findtext("VunitRate") or rec.findtext("Value") or "").replace(",", ".").strip()
        val = _safe_float(raw)
        if not d or not val or val <= 0:
            continue
        try:
            dt = datetime.strptime(d, "%d.%m.%Y").date()
        except ValueError:
            continue
        records.append({"Date": dt, "Open": val, "High": val, "Low": val, "Close": val, "Volume": 0.0})
    if not records:
        raise DataError("Банк России: пустая динамика курса")
    frame = pd.DataFrame(records).set_index("Date")
    return clean_ohlcv(frame)


# --------------------------------------------------------------------------- #
# Провайдеры
# --------------------------------------------------------------------------- #
class DataService:
    """Единая точка получения рыночных данных с резервными источниками и кэшем."""

    def __init__(
        self,
        storage: Any | None = None,
        http: HttpClient | None = None,
        memory_ttl: float = 300.0,
        cache_ttl: float = 15 * 60.0,
    ) -> None:
        from .storage import Storage  # локальный импорт, чтобы избежать цикла

        self.storage = storage or Storage()
        self.http = http or HttpClient()
        self.memory_ttl = memory_ttl
        self.cache_ttl = cache_ttl
        self._memory: dict[str, tuple[float, MarketData]] = {}
        self._lock = threading.RLock()
        self._moex_base_url = MOEX_BASES[0]

    # ---- публичный API ---------------------------------------------------- #
    def get(self, instrument: Instrument, *, force: bool = False,
            progress: Callable[[str, int], None] | None = None) -> MarketData:
        key = instrument.ticker
        now = time.monotonic()
        with self._lock:
            hit = self._memory.get(key)
            if hit and not force and now - hit[0] < self.memory_ttl:
                return hit[1]

        errors: list[str] = []
        providers = self._providers(instrument)
        min_bars = 100  # меньше 100 баров недостаточно для надёжного прогноза и хуже кэша
        for name, fn in providers:
            if progress:
                progress(f"Загрузка данных: {name}…", 6)
            try:
                md = fn()
                if md is not None and len(md.df) >= min_bars:
                    self._remember(key, md)
                    self._save_cache(instrument, md)
                    return md
                if md is not None:
                    errors.append(f"{name}: получено слишком мало данных ({len(md.df)} баров)")
                    log.warning("Источник %s вернул мало данных для %s: %d баров", name, instrument.ticker, len(md.df))
            except Exception as exc:  # noqa: BLE001 — пробуем следующий источник
                msg = f"{name}: {_short_exc(exc)}"
                errors.append(msg)
                log.warning("Источник %s не сработал для %s: %s", name, instrument.ticker, exc)

        cached = self._load_cache(instrument)
        if cached is not None:
            md, saved_at = cached
            md.stale = True
            md.warnings.append(
                f"Нет связи с источником — используются сохранённые данные от {saved_at:%d.%m.%Y %H:%M}."
            )
            self._remember(key, md)
            return md

        detail = "; ".join(errors) if errors else "источники не вернули данные"
        raise DataError(f"Не удалось загрузить данные по «{instrument.name}» ({instrument.ticker}). {detail}")

    # ---- провайдеры ------------------------------------------------------- #
    def _providers(self, ins: Instrument) -> list[tuple[str, Callable[[], MarketData]]]:
        if ins.source == "moex":
            items: list[tuple[str, Callable[[], MarketData]]] = [("MOEX ISS", lambda: self._fetch_moex(ins))]
            if ins.yahoo_symbol:
                items.append(("Yahoo Finance", lambda: self._fetch_yahoo(ins.yahoo_symbol or ins.ticker, ins)))
            return items
        if ins.source == "cbr":
            items = [("Банк России", lambda: self._fetch_cbr(ins))]
            if ins.yahoo_symbol:
                items.append(("Yahoo Finance", lambda: self._fetch_yahoo(ins.yahoo_symbol, ins)))
            return items
        return [("Yahoo Finance", lambda: self._fetch_yahoo(ins.yahoo_symbol or ins.ticker, ins))]

    def _fetch_yahoo(self, symbol: str, ins: Instrument, period: str = "5y") -> MarketData:
        last_exc: Exception | None = None
        for base in YAHOO_BASES:
            url = f"{base}/v8/finance/chart/{quote(symbol, safe='')}"
            try:
                payload = self.http.get_json(url, params={"range": period, "interval": "1d", "includePrePost": "false"})
                df, info = parse_yahoo_chart(payload, symbol)
                return MarketData(
                    instrument=ins,
                    df=df,
                    source="Yahoo Finance",
                    live_price=info["live_price"],
                    prev_close=info["prev_close"],
                    currency=info["currency"] or ins.currency,
                    exchange=info["exchange"],
                )
            except DataError as exc:
                last_exc = exc
                # 404 / «не найден» — нет смысла пробовать зеркало
                if "HTTP 404" in str(exc) or "Not Found" in str(exc):
                    break
                continue
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                continue
        raise DataError(str(last_exc) if last_exc else "Yahoo Finance недоступен")

    def _fetch_moex(self, ins: Instrument) -> MarketData:
        secid = ins.moex_secid or ins.ticker
        start = (date.today() - timedelta(days=365 * 6 + 60)).strftime("%Y-%m-%d")
        if ins.moex_is_index:
            path = f"/iss/engines/stock/markets/index/securities/{quote(secid)}/candles.json"
            quote_path = f"/iss/engines/stock/markets/index/securities/{quote(secid)}.json"
        else:
            board = quote(ins.moex_board or "TQBR")
            path = f"/iss/engines/stock/markets/shares/boards/{board}/securities/{quote(secid)}/candles.json"
            quote_path = f"/iss/engines/stock/markets/shares/boards/{board}/securities/{quote(secid)}.json"

        base = self._moex_base_url
        frames: list[pd.DataFrame] = []
        offset = 0
        for page in range(12):
            payload = self.http.get_json(
                base + path,
                params={"from": start, "interval": 24, "start": offset, "iss.meta": "off"},
                allow_http_fallback=True,
            )
            used = getattr(self.http, "last_url_used", "")
            if used.startswith("http://"):
                self._moex_base_url = "http://iss.moex.com"
            elif used.startswith("https://"):
                self._moex_base_url = "https://iss.moex.com"
            base = self._moex_base_url
            raw_rows = ((payload.get("candles") or {}).get("data") or [])
            part = parse_moex_candles(payload)
            if len(part):
                frames.append(part)
            if len(raw_rows) < 500:
                break
            offset += len(raw_rows)
        if not frames:
            raise DataError(f"MOEX ISS: нет свечей по {secid}")
        df = clean_ohlcv(pd.concat(frames))

        price: float | None = None
        warnings: list[str] = []
        try:
            qpayload = self.http.get_json(
                base + quote_path,
                params={"iss.meta": "off", "iss.only": "securities,marketdata"},
                allow_http_fallback=True,
            )
            quote_info = parse_moex_quote(qpayload, is_index=ins.moex_is_index)
            price = quote_info.get("price")
        except Exception as exc:  # noqa: BLE001 — котировка не критична
            warnings.append("Не удалось получить онлайн-котировку MOEX — используется последняя свеча.")
            log.info("MOEX quote failed for %s: %s", secid, exc)

        last_close = float(df["Close"].iloc[-1])
        if price is None or not math.isfinite(price) or price <= 0 or abs(price / last_close - 1.0) > 0.35:
            price = last_close
        # Если онлайн-цена новее последней свечи, добавим её как текущую (неполную) свечу.
        prev_close = float(df["Close"].iloc[-2]) if len(df) >= 2 else price
        if len(df) >= 1 and abs(price - last_close) > 1e-12:
            today = date.today()
            last_date = df.index[-1].date()
            if last_date >= today:
                df = df.copy()
                df.iloc[-1, df.columns.get_loc("Close")] = price
                df.iloc[-1, df.columns.get_loc("High")] = max(float(df["High"].iloc[-1]), price)
                df.iloc[-1, df.columns.get_loc("Low")] = min(float(df["Low"].iloc[-1]), price)
            else:
                new_row = pd.DataFrame(
                    {"Open": [last_close], "High": [max(last_close, price)], "Low": [min(last_close, price)],
                     "Close": [price], "Volume": [0.0]},
                    index=pd.DatetimeIndex([pd.Timestamp(today)], name="Date"),
                )
                df = pd.concat([df, new_row])
                prev_close = last_close
        else:
            prev_close = float(df["Close"].iloc[-2]) if len(df) >= 2 else price

        return MarketData(
            instrument=ins,
            df=clean_ohlcv(df),
            source="MOEX ISS",
            live_price=float(price),
            prev_close=float(prev_close),
            currency=ins.currency or "RUB",
            warnings=warnings,
            exchange="MOEX",
        )

    def _fetch_cbr(self, ins: Instrument) -> MarketData:
        if not ins.cbr_code:
            raise DataError("Не задан код валюты ЦБ РФ")
        d2 = date.today()
        d1 = d2 - timedelta(days=365 * 6 + 30)
        text = self.http.get_text(
            CBR_URL,
            params={
                "date_req1": d1.strftime("%d/%m/%Y"),
                "date_req2": d2.strftime("%d/%m/%Y"),
                "VAL_NM_RQ": ins.cbr_code,
            },
            timeout=(6.0, 25.0),
            encoding="cp1251",
        )
        df = parse_cbr_xml(text)
        live = float(df["Close"].iloc[-1])
        prev = float(df["Close"].iloc[-2]) if len(df) >= 2 else live
        return MarketData(
            instrument=ins,
            df=df,
            source="Банк России (ЦБ РФ)",
            live_price=live,
            prev_close=prev,
            currency="RUB",
            exchange="CBR",
        )

    # ---- кэш -------------------------------------------------------------- #
    def _remember(self, key: str, md: MarketData) -> None:
        with self._lock:
            self._memory[key] = (time.monotonic(), md)

    def _cache_key(self, ins: Instrument) -> str:
        return f"market:{ins.ticker}:{ins.source}"

    def _save_cache(self, ins: Instrument, md: MarketData) -> None:
        try:
            payload = {
                "ticker": ins.ticker,
                "df": _df_to_records(md.df),
                "source": md.source,
                "live_price": md.live_price,
                "prev_close": md.prev_close,
                "currency": md.currency,
                "exchange": md.exchange,
                "saved_at": datetime.now().isoformat(timespec="seconds"),
            }
            self.storage.cache_set(self._cache_key(ins), payload)
        except Exception as exc:  # noqa: BLE001 — кэш не должен ломать загрузку
            log.info("Не удалось сохранить кэш %s: %s", ins.ticker, exc)

    def _load_cache(self, ins: Instrument) -> tuple[MarketData, datetime] | None:
        try:
            payload = self.storage.cache_get(self._cache_key(ins))
            if not isinstance(payload, dict) or not payload.get("df"):
                return None
            df = clean_ohlcv(_records_to_df(payload["df"]))
            saved = datetime.fromisoformat(str(payload.get("saved_at") or datetime.now().isoformat(timespec="seconds")))
            live = _safe_float(payload.get("live_price")) or float(df["Close"].iloc[-1])
            prev = _safe_float(payload.get("prev_close")) or (float(df["Close"].iloc[-2]) if len(df) >= 2 else live)
            md = MarketData(
                instrument=ins,
                df=df,
                source=str(payload.get("source") or "кэш"),
                live_price=float(live),
                prev_close=float(prev),
                currency=str(payload.get("currency") or ins.currency),
                fetched_at=saved,
                stale=True,
                exchange=str(payload.get("exchange") or ""),
            )
            return md, saved
        except Exception as exc:  # noqa: BLE001
            log.info("Кэш для %s повреждён: %s", ins.ticker, exc)
            return None

    # ---- сериализация ------------------------------------------------------ #
    @staticmethod
    def to_payload(md: MarketData) -> dict[str, Any]:
        return {
            "ticker": md.instrument.ticker,
            "source": md.source,
            "df": _df_to_records(md.df),
            "live_price": md.live_price,
            "prev_close": md.prev_close,
            "currency": md.currency,
        }

    @staticmethod
    def from_payload(instrument: Instrument, payload: dict[str, Any], *, source: str | None = None,
                     stale: bool = False) -> MarketData:
        df = clean_ohlcv(_records_to_df(payload["df"]))
        live = _safe_float(payload.get("live_price")) or float(df["Close"].iloc[-1])
        prev = _safe_float(payload.get("prev_close")) or (float(df["Close"].iloc[-2]) if len(df) >= 2 else live)
        return MarketData(
            instrument=instrument, df=df, source=source or str(payload.get("source") or ""),
            live_price=float(live), prev_close=float(prev), currency=str(payload.get("currency") or instrument.currency),
            stale=stale,
        )


def _df_to_records(df: pd.DataFrame) -> list[list[Any]]:
    out: list[list[Any]] = []
    for idx, row in df.iterrows():
        out.append([
            idx.strftime("%Y-%m-%d") if hasattr(idx, "strftime") else str(idx)[:10],
            round(float(row["Open"]), 8), round(float(row["High"]), 8), round(float(row["Low"]), 8),
            round(float(row["Close"]), 8), round(float(row["Volume"]), 4),
        ])
    return out


def _records_to_df(records: list[list[Any]]) -> pd.DataFrame:
    if not records:
        raise DataError("Пустые данные кэша")
    frame = pd.DataFrame(records, columns=["Date", "Open", "High", "Low", "Close", "Volume"])
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    frame = frame.set_index("Date")
    return frame
