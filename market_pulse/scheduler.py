"""
When to (re)submit.

Market Pulse uses spot scoring: only the forecast standing at each subquestion's
`spot_scoring_time` counts. Updating more often does not change the score — what
matters is that the LAST forecast before spot time uses the newest information.
So the policy is:

  1. never forecast yet                                → submit
  2. inside the final window (MP_FINAL_WINDOW_H, default 12 h before spot)
     and the model inputs changed since the last submission  → submit
  3. outside it: forecast moved by > MP_MOVE_THRESHOLD of its 10–90% width,
     or the standing forecast is older than MP_MAX_AGE_H     → submit
  4. otherwise skip (no API call)

Quant models cost nothing to re-run, so every run re-evaluates every open
subquestion; LLM groups have their own, much stricter refresh rule.
Biweekly market questions close Monday ~03:00–04:00 UTC: the last run before
that sees Friday's close plus Sunday-evening futures trading.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from market_pulse.config import MPSettings

logger = logging.getLogger(__name__)


def parse_dt(s: str | None) -> datetime | None:
    if not s:
        return None
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def spot_time(q: dict) -> datetime | None:
    """Scoring moment: spot_scoring_time if given, else the earlier of close / CP reveal."""
    t = parse_dt(q.get("spot_scoring_time"))
    if t:
        return t
    cands = [parse_dt(q.get("scheduled_close_time")), parse_dt(q.get("cp_reveal_time"))]
    cands = [c for c in cands if c]
    return min(cands) if cands else None


def is_forecastable(q: dict, now: datetime, cfg: MPSettings) -> bool:
    if q.get("status") not in (None, "open"):
        return False
    op = parse_dt(q.get("open_time"))
    if op and op > now:
        return False
    st = spot_time(q)
    close = parse_dt(q.get("scheduled_close_time"))
    end = min([t for t in (st, close) if t] or [None]) if (st or close) else None
    if end is None:
        return True
    return (end - now).total_seconds() / 60 > cfg.min_lead_min


@dataclass
class Decision:
    submit: bool
    reason: str


class MPState:
    """Per-subquestion record of the last submission (state/market_pulse.json)."""

    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self.subs: dict[str, dict] = {}
        self.llm: dict[str, dict] = {}  # post_id → {"time":..., "percentiles": {qid: {...}}}
        self.earnings: dict[str, dict] = {}  # ticker → {"looked_up": iso, "dates": [...]}
        self.comments: dict[str, str] = {}  # post_id → last comment iso time
        if self.path.exists():
            try:
                d = json.loads(self.path.read_text())
                self.subs = d.get("subs", {})
                self.llm = d.get("llm", {})
                self.earnings = d.get("earnings", {})
                self.comments = d.get("comments", {})
            except Exception as e:  # noqa: BLE001
                logger.error(f"bad state file {self.path}: {e}; starting fresh")

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "subs": self.subs, "llm": self.llm, "earnings": self.earnings, "comments": self.comments,
        }, indent=1, ensure_ascii=False))
        tmp.replace(self.path)

    def record(self, qid: int, now: datetime, quantiles: list[float], signature: str) -> None:
        self.subs[str(qid)] = {"time": now.isoformat(), "q": [round(v, 6) for v in quantiles], "sig": signature}


def decide(q: dict, now: datetime, quantiles: list[float], signature: str,
           state: MPState, cfg: MPSettings) -> Decision:
    sc = q.get("scaling") or {}
    q_range = abs(float(sc.get("range_max", 1)) - float(sc.get("range_min", 0))) or 1.0
    prev = state.subs.get(str(q["id"]))
    if prev is None:
        # The API also tells us whether *we* forecast already (e.g. state lost).
        mine = ((q.get("my_forecasts") or {}).get("latest") or {})
        if not mine:
            return Decision(True, "first forecast")
        prev = {"time": datetime.fromtimestamp(mine.get("start_time", 0), timezone.utc).isoformat()
                if isinstance(mine.get("start_time"), (int, float)) else now.isoformat(),
                "q": None, "sig": None}
    st = spot_time(q)
    hours_left = (st - now).total_seconds() / 3600 if st else 1e9
    age_h = (now - parse_dt(prev["time"])).total_seconds() / 3600
    changed = prev.get("sig") != signature
    if hours_left <= cfg.final_window_h and changed:
        return Decision(True, f"final window ({hours_left:.1f} h to spot), inputs changed")
    if prev.get("q") and quantiles:
        p10, p50, p90 = prev["q"]
        # floor at 2% of the question range so a forecast piled against a bound
        # (all quantiles equal) cannot trigger endless "moves"
        scale = max(p90 - p10, 0.02 * q_range)
        n10, n50, n90 = quantiles
        move = max(abs(n50 - p50), abs((n90 - n10) - (p90 - p10))) / scale
        if move > cfg.move_threshold:
            return Decision(True, f"forecast moved {move:.0%} of its width")
    if age_h >= cfg.max_age_h and changed:
        return Decision(True, f"standing forecast {age_h:.0f} h old")
    return Decision(False, f"unchanged ({hours_left:.1f} h to spot)")
