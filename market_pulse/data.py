"""
Market data. Free public endpoints, no keys:
  Yahoo chart API   daily OHLC + adjclose + the live last price   (resolution source for spreads)
  FRED CSV          DGS10, BAMLH0A0HYM2, ...                      (resolution source for levels)
  Cboe CSV          VIX OHLC history since 1990                   (resolution source for VIX max)

Every series is cached for the run. `as_of` (a datetime) truncates everything to
what was known at that moment — used by the backtest to avoid look-ahead.
"""
from __future__ import annotations

import csv
import io
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import requests

logger = logging.getLogger(__name__)
NY = ZoneInfo("America/New_York")
UA = {"User-Agent": "Mozilla/5.0 (metaculus-forecast-bot; market-pulse)"}


class DataError(RuntimeError):
    pass


@dataclass
class Series:
    """Daily series. `dates[i]` is the session date (exchange time)."""
    name: str
    dates: list[date]
    close: np.ndarray
    high: np.ndarray | None = None
    adjclose: np.ndarray | None = None
    # Live price after the last completed daily bar (e.g. Sunday-evening futures).
    live_price: float | None = None
    live_time: datetime | None = None
    meta: dict = field(default_factory=dict)

    def truncate(self, as_of: datetime) -> "Series":
        """Keep only bars whose session had closed by `as_of` (16:00 New York)."""
        keep = [i for i, d in enumerate(self.dates)
                if datetime(d.year, d.month, d.day, 16, 0, tzinfo=NY) <= as_of]
        n = (keep[-1] + 1) if keep else 0
        return Series(
            self.name, self.dates[:n], self.close[:n],
            None if self.high is None else self.high[:n],
            None if self.adjclose is None else self.adjclose[:n],
            None, None, dict(self.meta),
        )

    def field(self, name: str) -> np.ndarray:
        if name == "adjclose" and self.adjclose is not None:
            return self.adjclose
        if name == "high" and self.high is not None:
            return self.high
        return self.close

    def value_on_or_before(self, d: date, fld: str = "close") -> tuple[date, float] | None:
        arr = self.field(fld)
        for i in range(len(self.dates) - 1, -1, -1):
            if self.dates[i] <= d and np.isfinite(arr[i]):
                return self.dates[i], float(arr[i])
        return None


def _get(url: str, params: dict | None = None, tries: int = 3, timeout: int = 20) -> requests.Response:  # noqa: D103
    last: Exception | None = None
    for k in range(tries):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=timeout)
            if r.status_code == 200:
                return r
            last = DataError(f"HTTP {r.status_code} for {url}")
        except requests.RequestException as e:
            last = e
        time.sleep(3 * (k + 1))
    raise DataError(f"GET {url} failed: {last}")


FRED_CACHE_DIR = Path(os.getenv("MP_CACHE_DIR", "state/mp_cache"))
FRED_CACHE_MAX_AGE_DAYS = 7


def _fred_cache_write(series_id: str, text: str) -> None:
    try:
        FRED_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        (FRED_CACHE_DIR / f"fred_{series_id}.csv").write_text(text)
    except OSError as e:
        logger.info(f"could not cache FRED {series_id}: {e}")


def _fred_cache_read(series_id: str) -> str | None:
    p = FRED_CACHE_DIR / f"fred_{series_id}.csv"
    if not p.exists():
        return None
    text = p.read_text()
    last = text.strip().splitlines()[-1].split(",")[0] if text.strip() else ""
    try:
        if (date.today() - date.fromisoformat(last)).days > FRED_CACHE_MAX_AGE_DAYS:
            return None
    except ValueError:
        return None
    return text


class MarketData:
    def __init__(self, as_of: datetime | None = None) -> None:
        self.as_of = as_of  # None = live
        self._cache: dict[str, Series] = {}

    def at(self, as_of: datetime) -> "MarketData":
        """Same downloads, viewed as of an earlier moment (backtests)."""
        import copy
        view = copy.copy(self)  # shares the cache dict
        view.as_of = as_of
        return view

    # -------------------------------------------------------------- Yahoo --
    def yahoo(self, ticker: str, years: int = 10) -> Series:
        key = f"yahoo:{ticker}"
        if key not in self._cache:
            try:
                self._cache[key] = self._fetch_yahoo(ticker, years)
            except Exception as e:  # noqa: BLE001 — remember failures: don't refetch per sub-question
                self._cache[key] = DataError(str(e))
        s = self._cache[key]
        if isinstance(s, Exception):
            raise s
        return s.truncate(self.as_of) if self.as_of else s

    @staticmethod
    def _fetch_yahoo(ticker: str, years: int) -> Series:
        url = f"https://query2.finance.yahoo.com/v8/finance/chart/{requests.utils.quote(ticker, safe='')}"
        r = _get(url, {"range": f"{years}y", "interval": "1d", "includePrePost": "false",
                       "events": "div,splits"})
        js = r.json()["chart"]
        if js.get("error") or not js.get("result"):
            raise DataError(f"Yahoo {ticker}: {js.get('error')}")
        res = js["result"][0]
        meta = res.get("meta", {})
        tz = ZoneInfo(meta.get("exchangeTimezoneName") or "America/New_York")
        ts = res.get("timestamp") or []
        q = res["indicators"]["quote"][0]
        adj = (res["indicators"].get("adjclose") or [{}])[0].get("adjclose")
        dates = [datetime.fromtimestamp(t, tz).date() for t in ts]
        close = np.array([np.nan if v is None else v for v in q["close"]], float)
        high = np.array([np.nan if v is None else v for v in q["high"]], float)
        adjc = np.array([np.nan if v is None else v for v in adj], float) if adj else None

        live_price = meta.get("regularMarketPrice")
        live_time = datetime.fromtimestamp(meta["regularMarketTime"], timezone.utc) if meta.get("regularMarketTime") else None
        # Yahoo appends the in-progress session as a bar; drop it from the history
        # and keep it as the live price instead.
        period = (meta.get("currentTradingPeriod") or {}).get("regular") or {}
        if dates and live_time and period.get("end") and period.get("start"):
            in_session = period["start"] <= meta["regularMarketTime"] < period["end"]
            if in_session and ts and ts[-1] >= period["start"] - 86400:
                dates, close, high = dates[:-1], close[:-1], high[:-1]
                adjc = adjc[:-1] if adjc is not None else None
        # Drop duplicate / NaN rows.
        keep = [i for i in range(len(dates)) if np.isfinite(close[i]) and (i == 0 or dates[i] != dates[i - 1])]
        s = Series(ticker, [dates[i] for i in keep], close[keep], high[keep],
                   adjc[keep] if adjc is not None else None, live_price, live_time, meta)
        if len(s.dates) < 60:
            raise DataError(f"Yahoo {ticker}: only {len(s.dates)} bars")
        return s

    # --------------------------------------------------------------- FRED --
    def fred(self, series_id: str) -> Series:
        key = f"fred:{series_id}"
        if isinstance(self._cache.get(key), Exception):
            raise self._cache[key]
        if key not in self._cache:
            try:
                r = _get("https://fred.stlouisfed.org/graph/fredgraph.csv", {"id": series_id}, tries=4)
                text = r.text
                _fred_cache_write(series_id, text)
            except DataError as e:
                # FRED intermittently returns 403 to GitHub runners (seen 2026-12-19..21):
                # fall back to the last good download kept in state/ (persisted on bot-logs).
                text = _fred_cache_read(series_id)
                if text is None:
                    self._cache[key] = e
                    raise
                logger.warning(f"FRED {series_id} unavailable ({e}); using cached copy")
            rows = list(csv.reader(io.StringIO(text)))
            dates, vals = [], []
            for row in rows[1:]:
                if len(row) < 2 or row[1] in ("", "."):
                    continue
                try:
                    dates.append(date.fromisoformat(row[0]))
                    vals.append(float(row[1]))
                except ValueError:
                    continue
            if len(dates) < 60:
                raise DataError(f"FRED {series_id}: only {len(dates)} observations")
            self._cache[key] = Series(series_id, dates, np.array(vals))
        s = self._cache[key]
        if not self.as_of:
            return s
        # FRED publishes a day's value on the next business day (~16:30 ET for H.15 / ICE).
        def published(d: date) -> datetime:
            nd = d + timedelta(days=1)
            while nd.weekday() >= 5:
                nd += timedelta(days=1)
            return datetime(nd.year, nd.month, nd.day, 16, 30, tzinfo=NY)
        n = sum(1 for d in s.dates if published(d) <= self.as_of)
        return Series(s.name, s.dates[:n], s.close[:n])

    # --------------------------------------------------------------- Cboe --
    def vix(self) -> Series:
        """VIX OHLC (Cboe CSV = the resolution source); falls back to Yahoo ^VIX."""
        key = "cboe:VIX"
        if key not in self._cache:
            try:
                r = _get("https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv")
                rows = list(csv.DictReader(io.StringIO(r.text)))
                dates = [datetime.strptime(x["DATE"], "%m/%d/%Y").date() for x in rows]
                s = Series("VIX", dates, np.array([float(x["CLOSE"]) for x in rows]),
                           np.array([float(x["HIGH"]) for x in rows]))
            except Exception as e:  # noqa: BLE001
                logger.warning(f"Cboe VIX CSV unavailable ({e}); using Yahoo ^VIX")
                s = self._fetch_yahoo("^VIX", 30)
            try:  # live level from Yahoo (Cboe CSV is end-of-day)
                y = self._fetch_yahoo("^VIX", 1)
                s.live_price, s.live_time = y.live_price, y.live_time
            except Exception:  # noqa: BLE001
                pass
            self._cache[key] = s
        s = self._cache[key]
        return s.truncate(self.as_of) if self.as_of else s

    def implied_vol(self, index: str) -> float | None:
        """Latest level of an implied-vol index (annualised %), or None."""
        try:
            s = self.yahoo(index, years=1)
        except Exception as e:  # noqa: BLE001
            logger.info(f"implied vol {index} unavailable: {e}")
            return None
        if self.as_of is None and s.live_price:
            return float(s.live_price)
        return float(s.close[-1]) if len(s.close) else None
