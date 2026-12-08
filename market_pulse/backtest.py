"""
Backtest the market models on RESOLVED Market Pulse sub-questions.

For each resolved sub-question of a market group we rebuild the forecast as of
30 minutes before its spot scoring time, using only data published by then
(MarketData(as_of=...) truncates every series), and score it against the
actual resolution:
  - approx. baseline log score vs a uniform forecast (Metaculus-style),
  - PIT value (where the outcome fell in our CDF) → calibration,
  - coverage of the 50% and 80% central intervals.
Earnings-date jumps and live (Sunday-evening) prices are not used here, so the
backtest is slightly conservative.
"""
from __future__ import annotations

import logging
from datetime import timedelta

import numpy as np

from market_pulse.cdf import Grid, log_score_at
from market_pulse.config import MPSettings
from market_pulse.data import MarketData
from market_pulse.runner import model_cdf
from market_pulse.scheduler import spot_time
from market_pulse.spec import build_spec

logger = logging.getLogger(__name__)


def pit(cdf: list[float], grid: Grid, outcome) -> float:
    if outcome == "below_lower_bound":
        return cdf[0] / 2
    if outcome == "above_upper_bound":
        return (1 + cdf[-1]) / 2
    return float(np.interp(float(outcome), grid.points(), cdf))


def backtest(posts: list[dict], cfg: MPSettings, md_full: MarketData | None = None) -> tuple[list[dict], str]:
    md_full = md_full or MarketData()
    rows = []
    for post in posts:
        spec = build_spec(post)
        if not spec.is_market:
            continue
        for q in (post.get("group_of_questions") or {}).get("questions") or []:
            res = q.get("resolution")
            if res in (None, "", "annulled", "ambiguous"):
                continue
            st = spot_time(q)
            if st is None:
                continue
            md = md_full.at(st - timedelta(minutes=30))
            try:
                cdf, info, _ = model_cdf(md, spec, q, cfg, earnings={})
            except Exception as e:  # noqa: BLE001
                rows.append({"post": post["id"], "qid": q["id"], "label": q.get("label"), "kind": spec.kind, "error": repr(e)[:200]})
                continue
            g = Grid.from_question(q)
            u = pit(cdf, g, res)
            rows.append({
                "post": post["id"], "qid": q["id"], "label": q.get("label"), "kind": spec.kind,
                "group": post.get("title", "")[:70], "resolution": res,
                "score": round(log_score_at(cdf, g, res), 2), "pit": round(u, 3),
                "in50": 0.25 <= u <= 0.75, "in80": 0.1 <= u <= 0.9,
            })
    ok = [r for r in rows if "score" in r]
    lines = ["## Market Pulse backtest (forecast as of spot time − 30 min)", ""]
    if ok:
        lines += ["| kind | n | mean score vs uniform | 50% cover | 80% cover | mean PIT |", "|---|---|---|---|---|---|"]
        for kind in sorted({r["kind"] for r in ok}) + ["ALL"]:
            rs = ok if kind == "ALL" else [r for r in ok if r["kind"] == kind]
            lines.append(f"| {kind} | {len(rs)} | {np.mean([r['score'] for r in rs]):+.1f} | "
                         f"{np.mean([r['in50'] for r in rs]):.0%} | {np.mean([r['in80'] for r in rs]):.0%} | "
                         f"{np.mean([r['pit'] for r in rs]):.2f} |")
        lines += ["", "| group | period | resolution | score | PIT |", "|---|---|---|---|---|"]
        for r in ok:
            lines.append(f"| {r['group'][:50]} | {r['label']} | {r['resolution']} | {r['score']:+.1f} | {r['pit']:.2f} |")
    errs = [r for r in rows if "error" in r]
    if errs:
        lines += ["", f"{len(errs)} sub-question(s) could not be modelled:"] + [f"- {r['qid']} {r['label']}: {r['error']}" for r in errs[:20]]
    if not rows:
        lines.append("No resolved market sub-questions found.")
    return rows, "\n".join(lines)
