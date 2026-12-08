"""
Turn a Market Pulse group post into a modelling spec, from its title and
resolution criteria. Anything that does not match a known market template is
kind="other" and goes to the LLM path.

Known templates (all seen in 25Q2–26Q4):
  spread  "How much will X total price returns exceed Y ..."  → Yahoo tickers from RC links
  level   "ending value of <FRED series> ..."                  → FRED series id from RC link
  vixmax  "maximum intraday value of the VIX ..."
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime
from urllib.parse import unquote

from market_pulse.calendar import parse_period

# Implied-vol index for each underlying (Yahoo symbols of Cboe indices).
IMPLIED_VOL_INDEX = {
    "ES=F": "^VIX", "^GSPC": "^VIX", "SPY": "^VIX",
    "NQ=F": "^VXN", "^NDX": "^VXN", "QQQ": "^VXN",
    "RTY=F": "^RVX",
    "CL=F": "^OVX", "GC=F": "^GVZ", "SI=F": "^VXSLV",
}
# Yahoo proxies with intraday prices for FRED series (live level adjustment).
FRED_LIVE_PROXY = {"DGS10": "^TNX", "DGS30": "^TYX", "DGS5": "^FVX"}


@dataclass
class SubSpec:
    question_id: int
    label: str
    period_start: date | None
    period_end: date | None


@dataclass
class GroupSpec:
    post_id: int
    kind: str  # spread | level | vixmax | other
    title: str
    tickers: tuple[str, ...] = ()
    price_field: str = "close"  # close | adjclose
    fred_series: str | None = None
    subs: dict[int, SubSpec] = field(default_factory=dict)

    @property
    def is_market(self) -> bool:
        return self.kind in {"spread", "level", "vixmax"}


_YAHOO = re.compile(r"finance\.yahoo\.com/quote/([^/\s)\"']+)", re.I)
_FRED = re.compile(r"fred\.stlouisfed\.org/(?:series|graph/\?id=)/?([A-Z0-9]+)", re.I)


def _parse_dt(s: str | None) -> datetime | None:
    if not s:
        return None
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def group_text(post: dict, field_name: str) -> str:
    """
    A group's description / resolution_criteria / fine_print. The authenticated
    API leaves the group-level fields empty and repeats them on every
    sub-question, the website proxy does the opposite — accept both.
    """
    g = post.get("group_of_questions") or {}
    txt = g.get(field_name) or ""
    if not txt.strip():
        for q in g.get("questions") or []:
            if (q.get(field_name) or "").strip():
                txt = q[field_name]
                break
    return txt


def build_spec(post: dict) -> GroupSpec:
    title = post.get("title") or ""
    g = post.get("group_of_questions") or {}
    rc = group_text(post, "resolution_criteria") + "\n" + group_text(post, "fine_print")
    tl = title.lower()
    spec = GroupSpec(post_id=post["id"], kind="other", title=title)

    tickers = []
    for t in _YAHOO.findall(rc):
        t = unquote(t).upper().rstrip("/")
        if t not in tickers:
            tickers.append(t)
    fred = _FRED.findall(rc)

    if ("exceed" in tl or "outperform" in tl) and "return" in tl and len(tickers) >= 2:
        spec.kind = "spread"
        spec.tickers = tuple(tickers[:2])
        # Stocks resolve on Adj Close, futures on Close (wording in the RC).
        spec.price_field = "adjclose" if re.search(r"adj\.?\s*close price of a company", rc, re.I) else "close"
    elif "vix" in tl and ("maximum" in tl or "max " in tl or "highest" in tl):
        spec.kind = "vixmax"
        spec.tickers = ("^VIX",)
    elif fred and ("ending value" in tl or "end-of-period" in tl or "value of" in tl):
        spec.kind = "level"
        spec.fred_series = fred[0].upper()

    for q in g.get("questions") or []:
        ref = _parse_dt(q.get("open_time")) or _parse_dt(q.get("scheduled_close_time"))
        period = parse_period(q.get("label") or "", ref) if ref else None
        spec.subs[q["id"]] = SubSpec(
            question_id=q["id"], label=q.get("label") or "",
            period_start=period[0] if period else None, period_end=period[1] if period else None,
        )
    # A market group whose periods can't be parsed is not safe to model.
    if spec.is_market and any(s.period_start is None for s in spec.subs.values()):
        spec.kind = "other"
    return spec
