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

import json
from pathlib import Path

from market_pulse.cdf import Grid, cdf_quantiles, log_score_at, percentiles_cdf, to_metaculus_cdf
from market_pulse.config import MPSettings
from market_pulse.data import MarketData
from market_pulse.realized import as_resolution, realized_value
from market_pulse.runner import model_cdf
from market_pulse.scheduler import spot_time
from market_pulse.spec import build_spec

logger = logging.getLogger(__name__)


CP_FILE = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "market_pulse_cp.json"
BLENDS = (0.25, 0.5, 0.75)


def load_cp() -> dict[str, list[float]]:
    try:
        return json.loads(CP_FILE.read_text())["cp"]
    except (OSError, ValueError, KeyError):
        return {}


def cp_cdf(quartiles: list[float], grid: Grid) -> list[float] | None:
    """Community Prediction at spot time, rebuilt from its quartiles (normalised units)."""
    u = list(quartiles)
    for i in (1, 2):  # strictly increasing
        u[i] = max(u[i], u[i - 1] + 1e-3)
    span = grid.hi - grid.lo
    vals = {0.25: grid.lo + u[0] * span, 0.5: grid.lo + u[1] * span, 0.75: grid.lo + u[2] * span}
    try:
        return to_metaculus_cdf(percentiles_cdf(vals, grid.points()), grid)
    except Exception:  # noqa: BLE001
        return None


def tournament_of(post: dict) -> str:
    proj = post.get("projects") or {}
    for t in proj.get("tournament") or []:
        if str(t.get("slug", "")).startswith("market-pulse"):
            return t["slug"]
    return (proj.get("default_project") or {}).get("slug", "?")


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
    cps = load_cp()
    rows = []
    for post in posts:
        spec = build_spec(post)
        if not spec.is_market:
            continue
        for q in (post.get("group_of_questions") or {}).get("questions") or []:
            if q.get("type") not in ("numeric", "discrete") or not q.get("scaling"):
                continue
            try:
                row = _backtest_one(post, spec, q, cfg, md_full, cps)
            except Exception as e:  # noqa: BLE001 — one odd sub-question must not kill the backtest
                row = {"post": post["id"], "qid": q["id"], "label": q.get("label"), "kind": spec.kind, "error": f"unexpected: {e!r}"[:200]}
            if row:
                rows.append(row)
    return rows, _report(rows)


def _backtest_one(post: dict, spec, q: dict, cfg: MPSettings, md_full: MarketData, cps: dict) -> dict | None:
    def err(msg: str) -> dict:
        return {"post": post["id"], "qid": q["id"], "label": q.get("label"), "kind": spec.kind, "error": msg[:200]}

    res = q.get("resolution")
    if res in ("annulled", "ambiguous") or "annulled" in str(q.get("label", "")).lower():
        return None
    source = "official"
    if res in (None, ""):
        # bot accounts don't see resolutions: compute from the data
        if q.get("status") not in ("resolved", "closed"):
            return None
        try:
            v = realized_value(md_full, spec, spec.subs[q["id"]])
        except Exception as e:  # noqa: BLE001
            return err(f"realized: {e!r}")
        if v is None:
            return None
        res, source = as_resolution(v, q), "computed"
    st = spot_time(q)
    if st is None:
        return None
    md = md_full.at(st - timedelta(minutes=30))
    try:
        # pure model: drop any aggregations (no look-ahead CP); CP blends are scored separately below
        q_model = {k: v for k, v in q.items() if k != "aggregations"}
        cdf, info, _ = model_cdf(md, spec, q_model, cfg, earnings={})
    except Exception as e:  # noqa: BLE001
        return err(repr(e))
    g = Grid.from_question(q)
    u = pit(cdf, g, res)
    q10, q50, q90 = cdf_quantiles(cdf, g)
    extra = {}
    cpq = cps.get(str(q["id"]))
    ccdf = cp_cdf(cpq, g) if cpq else None
    if ccdf:
        extra["cp_score"] = round(log_score_at(ccdf, g, res), 2)
        for w in BLENDS:
            mix = [(1 - w) * a + w * b for a, b in zip(cdf, ccdf)]
            extra[f"blend{w}"] = round(log_score_at(mix, g, res), 2)
    return {
        **extra, "tourn": tournament_of(post),
        "post": post["id"], "qid": q["id"], "label": q.get("label"), "kind": spec.kind,
        "p10": round(q10, 3), "p50": round(q50, 3), "p90": round(q90, 3), "info": info,
        "group": post.get("title", "")[:70], "resolution": res, "source": source,
        "score": round(log_score_at(cdf, g, res), 2), "pit": round(u, 3),
        "in50": 0.25 <= u <= 0.75, "in80": 0.1 <= u <= 0.9,
    }


def _report(rows: list[dict]) -> str:
    ok = [r for r in rows if "score" in r]
    lines = ["## Market Pulse backtest (forecast as of spot time − 30 min)", ""]
    if ok:
        lines += ["| kind | n | mean score vs uniform | 50% cover | 80% cover | mean PIT |", "|---|---|---|---|---|---|"]
        for kind in sorted({r["kind"] for r in ok}) + ["ALL"]:
            rs = ok if kind == "ALL" else [r for r in ok if r["kind"] == kind]
            lines.append(f"| {kind} | {len(rs)} | {np.mean([r['score'] for r in rs]):+.1f} | "
                         f"{np.mean([r['in50'] for r in rs]):.0%} | {np.mean([r['in80'] for r in rs]):.0%} | "
                         f"{np.mean([r['pit'] for r in rs]):.2f} |")
        with_cp = [r for r in ok if "cp_score" in r]
        if with_cp:
            lines += ["", "### Model vs Community Prediction at spot time (same sub-questions)",
                      "Positive model − CP ≈ we would beat the crowd (peer score is relative to all forecasters).", "",
                      "| kind | n | model | CP | model − CP | " + " | ".join(f"blend {w:.0%} CP" for w in BLENDS) + " |",
                      "|---|---|---|---|---|" + "---|" * len(BLENDS)]
            for kind in sorted({r["kind"] for r in with_cp}) + ["ALL"]:
                rs = with_cp if kind == "ALL" else [r for r in with_cp if r["kind"] == kind]
                m, c = np.mean([r["score"] for r in rs]), np.mean([r["cp_score"] for r in rs])
                bl = " | ".join(f"{np.mean([r[f'blend{w}'] for r in rs]):+.1f}" for w in BLENDS)
                lines.append(f"| {kind} | {len(rs)} | {m:+.1f} | {c:+.1f} | {m - c:+.1f} | {bl} |")
            by_t = {}
            for r in with_cp:
                by_t.setdefault(r["tourn"], []).append(r)
            lines += ["", "| tournament | n | model − CP |", "|---|---|---|"]
            for t in sorted(by_t):
                rs = by_t[t]
                lines.append(f"| {t} | {len(rs)} | {np.mean([r['score'] - r['cp_score'] for r in rs]):+.1f} |")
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
    return "\n".join(lines)


def tune(posts: list[dict], cfg: MPSettings, md_full: MarketData | None = None) -> str:
    """Mean score per width multiplier and model kind (same downloads reused)."""
    from dataclasses import replace
    md_full = md_full or MarketData()
    grid = {"spread": ("width_spread", [0.9, 1.0, 1.1, 1.25, 1.4, 1.6]),
            "level": ("width_level", [0.8, 1.0, 1.25, 1.5]),
            "vixmax": ("width_vixmax", [0.8, 1.0, 1.25, 1.5])}
    lines = ["## Width tuning (mean score vs uniform; 80% coverage)", "", "| kind | width | n | score | 80% cover | 25Q2–26Q1 | 26Q2–26Q4 |", "|---|---|---|---|---|---|---|"]
    for kind, (attr, values) in grid.items():
        for v in values:
            c = replace(cfg, **{attr: v}, n_sims=min(cfg.n_sims, 8000))
            rows, _ = backtest(posts, c, md_full)
            rs = [r for r in rows if "score" in r and r["kind"] == kind]
            if rs:
                early = [r["score"] for r in rs if r["tourn"] < "market-pulse-26q2"]
                late = [r["score"] for r in rs if r["tourn"] >= "market-pulse-26q2"]
                f = lambda xs: f"{np.mean(xs):+.1f} (n={len(xs)})" if xs else "—"
                lines.append(f"| {kind} | {v} | {len(rs)} | {np.mean([r['score'] for r in rs]):+.1f} | "
                             f"{np.mean([r['in80'] for r in rs]):.0%} | {f(early)} | {f(late)} |")
    return "\n".join(lines)
