"""Trading-day arithmetic and period-label parsing."""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta

# NYSE full-day closures (official schedule; 2027 published by NYSE).
NYSE_HOLIDAYS = {
    date(2025, 1, 1), date(2025, 1, 9), date(2025, 1, 20), date(2025, 2, 17), date(2025, 4, 18),
    date(2025, 5, 26), date(2025, 6, 19), date(2025, 7, 4), date(2025, 9, 1), date(2025, 11, 27),
    date(2025, 12, 25),
    date(2026, 1, 1), date(2026, 1, 19), date(2026, 2, 16), date(2026, 4, 3), date(2026, 5, 25),
    date(2026, 6, 19), date(2026, 7, 3), date(2026, 9, 7), date(2026, 11, 26), date(2026, 12, 25),
    date(2027, 1, 1), date(2027, 1, 18), date(2027, 2, 15), date(2027, 3, 26), date(2027, 5, 31),
    date(2027, 6, 18), date(2027, 7, 5), date(2027, 9, 6), date(2027, 11, 25), date(2027, 12, 24),
}

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}


def is_trading_day(d: date) -> bool:
    return d.weekday() < 5 and d not in NYSE_HOLIDAYS


def prev_trading_day(d: date) -> date:
    """Last trading day strictly before d."""
    d -= timedelta(days=1)
    while not is_trading_day(d):
        d -= timedelta(days=1)
    return d


def last_trading_day_on_or_before(d: date) -> date:
    while not is_trading_day(d):
        d -= timedelta(days=1)
    return d


def trading_days_between(a: date, b: date) -> int:
    """Number of trading days in (a, b]  (a exclusive, b inclusive). 0 if b <= a."""
    n, d = 0, a
    while d < b:
        d += timedelta(days=1)
        if is_trading_day(d):
            n += 1
    return n


def trading_days_list(a: date, b: date) -> list[date]:
    """Trading days in (a, b]."""
    out, d = [], a
    while d < b:
        d += timedelta(days=1)
        if is_trading_day(d):
            out.append(d)
    return out


_LABEL = re.compile(
    r"(?P<m1>[A-Za-z]{3})[a-z]*\.?\s*(?P<d1>\d{1,2})\s*[-–]\s*(?:(?P<m2>[A-Za-z]{3})[a-z]*\.?\s*)?(?P<d2>\d{1,2})"
)


def parse_period(label: str, ref: datetime) -> tuple[date, date] | None:
    """
    "Dec 7 - Dec 18", "Nov 9-20 (wider range)", "Dec 21 - Jan 1" → (start, end).
    The year comes from `ref` (the subquestion's open time): the period starts
    within a few weeks after the question opens.
    """
    m = _LABEL.search(label or "")
    if not m:
        return None
    m1 = MONTHS.get(m["m1"].lower())
    m2 = MONTHS.get((m["m2"] or m["m1"]).lower())
    if not m1 or not m2:
        return None
    best = None
    for y in (ref.year - 1, ref.year, ref.year + 1):
        try:
            s = date(y, m1, int(m["d1"]))
        except ValueError:
            continue
        if best is None or abs((s - ref.date()).days) < abs((best - ref.date()).days):
            best = s
    if best is None:
        return None
    ey = best.year + (1 if m2 < m1 else 0)
    try:
        e = date(ey, m2, int(m["d2"]))
    except ValueError:
        return None
    return best, e
