"""
Compute a market sub-question's resolution from the data, exactly as the
resolution criteria define it. Used by the backtest (the bot account's API view
hides resolutions of Market Pulse questions) and to check our P0/P1/date
conventions against official resolutions (tests/fixtures/market_pulse_official.json).
"""
from __future__ import annotations

from datetime import date

from market_pulse.calendar import last_trading_day_on_or_before, prev_trading_day, trading_days_list
from market_pulse.data import MarketData
from market_pulse.spec import GroupSpec, SubSpec


def realized_value(md: MarketData, spec: GroupSpec, sub: SubSpec) -> float | None:
    """None when the period has not finished in the available data."""
    end = last_trading_day_on_or_before(sub.period_end)
    if spec.kind == "spread":
        rets = []
        for t in spec.tickers:
            s = md.yahoo(t)
            if not s.dates or s.dates[-1] < end:
                return None
            p0 = s.value_on_or_before(prev_trading_day(sub.period_start), spec.price_field)
            p1 = s.value_on_or_before(end, spec.price_field)
            if not p0 or not p1:
                return None
            rets.append(100 * (p1[1] - p0[1]) / p0[1])
        return rets[0] - rets[1]
    if spec.kind == "level":
        s = md.fred(spec.fred_series)
        if not s.dates or s.dates[-1] < end:
            return None
        v = s.value_on_or_before(sub.period_end)
        return v[1] if v else None
    if spec.kind == "vixmax":
        s = md.vix()
        if not s.dates or s.dates[-1] < end:
            return None
        days = set(trading_days_list(prev_trading_day(sub.period_start), end))
        highs = [float(s.high[i]) for i, d in enumerate(s.dates) if d in days]
        return max(highs) if highs else None
    return None


def as_resolution(value: float, q: dict) -> float | str:
    sc = q["scaling"]
    lo, hi = float(sc.get("nominal_min", sc["range_min"])), float(sc.get("nominal_max", sc["range_max"]))
    if value < float(sc["range_min"]) and q.get("open_lower_bound"):
        return "below_lower_bound"
    if value > float(sc["range_max"]) and q.get("open_upper_bound"):
        return "above_upper_bound"
    return min(max(value, lo), hi)
