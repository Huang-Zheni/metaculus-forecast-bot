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

from market_pulse.cdf import Grid, cdf_quantiles, log_score_at
from market_pulse.config import MPSettings
from market_pulse.data import MarketData
from market_pulse.realized import as_resolution, realized_value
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


def verify_resolutions(cases: list[dict], md: MarketData | None = None) -> str:
    """Compare our computed resolutions with official ones (conventions check)."""
    md = md or MarketData()
    lines = ["## Resolution-convention check (computed vs official)", "",
             "| group | period | official | computed | diff |", "|---|---|---|---|---|"]
    for c in cases:
        post = {"id": c["post"], "title": c["title"], "group_of_questions": {"questions": [c["q"]]}}
        spec = build_spec(post)
        try:
            v = realized_value(md, spec, spec.subs[c["q"]["id"]])
        except Exception as e:  # noqa: BLE001
            v = f"error {e!r}"[:80]
        off = c["official"]
        if isinstance(v, float) and not isinstance(off, str):
            diff = f"{v - float(off):+.3f}"
        else:
            diff = "—"
        vs = f"{v:.3f}" if isinstance(v, float) else str(v)
        lines.append(f"| {c['title'][:45]} | {c['q']['label']} | {off} | {vs} | {diff} |")
    return "\n".join(lines)


def backtest(posts: list[dict], cfg: MPSettings, md_full: MarketData | None = None) -> tuple[list[dict], str]:
    md_full = md_full or MarketData()
    rows = []
    for post in posts:
        spec = build_spec(post)
        if not spec.is_market:
            continue
        for q in (post.get("group_of_questions") or {}).get("questions") or []:
            res = q.get("resolution")
            if res in ("annulled", "ambiguous"):
                continue
            source = "official"
            if res in (None, ""):
                # bot accounts don't see resolutions: compute from the data
                if q.get("status") not in ("resolved", "closed"):
                    continue
                try:
                    v = realized_value(md_full, spec, spec.subs[q["id"]])
                except Exception as e:  # noqa: BLE001
                    rows.append({"post": post["id"], "qid": q["id"], "label": q.get("label"), "kind": spec.kind, "error": f"realized: {e!r}"[:200]})
                    continue
                if v is None:
                    continue
                res, source = as_resolution(v, q), "computed"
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
            q10, q50, q90 = cdf_quantiles(cdf, g)
            rows.append({
                "post": post["id"], "qid": q["id"], "label": q.get("label"), "kind": spec.kind,
                "p10": round(q10, 3), "p50": round(q50, 3), "p90": round(q90, 3), "info": info,
                "group": post.get("title", "")[:70], "resolution": res, "source": source,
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
            res = r["resolution"] if isinstance(r["resolution"], str) else f"{r['resolution']:.3f}"
            mark = "" if r["source"] == "official" else "*"
            lines.append(f"| {r['group'][:50]} | {r['label']} | {res}{mark} | {r['score']:+.1f} | {r['pit']:.2f} |")
        lines.append("\n\\* computed from market data (resolution not visible to the bot account)")
    errs = [r for r in rows if "error" in r]
    if errs:
        lines += ["", f"{len(errs)} sub-question(s) could not be modelled:"] + [f"- {r['qid']} {r['label']}: {r['error']}" for r in errs[:20]]
    if not rows:
        lines.append("No resolved market sub-questions found.")
    return rows, "\n".join(lines)


def tune(posts: list[dict], cfg: MPSettings, md_full: MarketData | None = None) -> str:
    """Mean score per width multiplier and model kind (same downloads reused)."""
    from dataclasses import replace
    md_full = md_full or MarketData()
    grid = {"spread": ("width_spread", [1.0, 1.25, 1.5, 1.75, 2.0, 2.5]),
            "level": ("width_level", [0.8, 1.0, 1.25, 1.5]),
            "vixmax": ("width_vixmax", [0.8, 1.0, 1.25, 1.5])}
    lines = ["## Width tuning (mean score vs uniform; 80% coverage)", "", "| kind | width | n | score | 80% cover |", "|---|---|---|---|---|"]
    for kind, (attr, values) in grid.items():
        for v in values:
            c = replace(cfg, **{attr: v}, n_sims=min(cfg.n_sims, 8000))
            rows, _ = backtest(posts, c, md_full)
            rs = [r for r in rows if "score" in r and r["kind"] == kind]
            if rs:
                lines.append(f"| {kind} | {v} | {len(rs)} | {np.mean([r['score'] for r in rs]):+.1f} | {np.mean([r['in80'] for r in rs]):.0%} |")
    return "\n".join(lines)
