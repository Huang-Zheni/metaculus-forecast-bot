"""One Market Pulse run: fetch open groups → model / LLM → decide → batch-submit → log."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import traceback
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from market_pulse.api import MetaculusAPI
from market_pulse.cdf import Grid, cdf_quantiles, kde_cdf, percentiles_cdf, to_metaculus_cdf
from market_pulse.config import MPSettings
from market_pulse.data import MarketData
from market_pulse.models import run_model
from market_pulse.scheduler import MPState, decide, is_forecastable, parse_dt, spot_time
from market_pulse.spec import build_spec
from validation import check_numeric_units_sane

logger = logging.getLogger(__name__)


@dataclass
class SubResult:
    post_id: int
    qid: int
    label: str
    kind: str
    status: str  # submitted | dry_run | skipped | failed
    reason: str = ""
    quantiles: list[float] = field(default_factory=list)
    info: dict = field(default_factory=dict)
    cdf: list[float] | None = None
    signature: str = ""
    p_yes: float | None = None  # binary sub-questions


def _cp_cdf(q: dict) -> list[float] | None:
    """Revealed Community Prediction CDF, or None. Before cp_reveal_time the API sends
    the aggregation keys with null values (seen 2026-12-14), so check every level."""
    aggs = q.get("aggregations") or {}
    rw = aggs.get("recency_weighted") or {} if isinstance(aggs, dict) else {}
    latest = rw.get("latest") or {} if isinstance(rw, dict) else {}
    fv = latest.get("forecast_values") if isinstance(latest, dict) else None
    return fv if isinstance(fv, list) and fv else None


def model_cdf(md: MarketData, spec, q: dict, cfg: MPSettings, earnings) -> tuple[list[float], dict, str]:
    sub = spec.subs[q["id"]]
    out = run_model(md, spec, sub, cfg, earnings)
    grid = Grid.from_question(q)
    raw = kde_cdf(out.samples, grid.points(), out.weights, log_space=out.log_space)
    w = cfg.cp_blend_for(spec.kind)
    cp = _cp_cdf(q) if w > 0 else None
    sig = out.signature
    if cp and len(cp) == grid.size:
        raw = (1 - w) * raw + w * np.asarray(cp, float)
        out.info["cp_blend"] = w
        sig += f"|cp:{np.round(np.interp([0.25, 0.5, 0.75], cp, grid.points()), 3).tolist()}"
    return to_metaculus_cdf(raw, grid), out.info, sig


def llm_cdf(q: dict, pct: dict[float, float]) -> list[float]:
    grid = Grid.from_question(q)
    sc = q["scaling"]
    check_numeric_units_sane(list(pct.values()), float(sc["range_min"]), float(sc["range_max"]))
    return to_metaculus_cdf(percentiles_cdf(pct, grid.points()), grid)


class Runner:
    def __init__(self, cfg: MPSettings, api: MetaculusAPI | None, submit: bool,
                 now: datetime | None = None, md: MarketData | None = None, llm=None,
                 log_root: Path = Path("logs/market_pulse")) -> None:
        self.cfg, self.api, self.submit = cfg, api, submit
        self.now = now or datetime.now(timezone.utc)
        self.md = md or MarketData()
        self.state = MPState(cfg.state_path)
        self.llm = llm  # GroupForecaster or None (created lazily)
        self.cost = 0.0
        self.results: list[SubResult] = []
        self.log_dir = log_root / self.now.strftime("%Y-%m-%d/%H%M%S")
        self.trace: dict = {"now": self.now.isoformat(), "submit": submit, "groups": []}

    # ------------------------------------------------------------------ LLM --
    def _get_llm(self):
        if self.llm is None:
            from market_pulse.llm_group import GroupForecaster
            self.llm = GroupForecaster(n_samples=self.cfg.llm_samples)
        return self.llm

    def _earnings(self, tickers: list[str]) -> dict[str, list[date]]:
        stocks = [t for t in tickers if not t.endswith("=F") and not t.startswith("^")]
        out: dict[str, list[date]] = {}
        for item in filter(None, self.cfg.earnings_dates.split(",")):
            t, _, d = item.partition(":")
            try:
                out.setdefault(t.strip().upper(), []).append(date.fromisoformat(d.strip()))
            except ValueError:
                pass
        need = []
        for t in stocks:
            if t in out:
                continue
            c = self.state.earnings.get(t)
            if c and (self.now - parse_dt(c["looked_up"])) < timedelta(hours=24):
                out[t] = [date.fromisoformat(x) for x in c["dates"]]
            else:
                need.append(t)
        if need and self.cfg.earnings_lookup and self.cfg.llm_enabled and self.cost < self.cfg.max_run_cost_usd:
            try:
                got, cost = asyncio.run(self._get_llm().earnings_dates(need, self.now.date()))
                self.cost += cost
                for t, ds in got.items():
                    self.state.earnings[t] = {"looked_up": self.now.isoformat(), "dates": [str(d) for d in ds]}
                    out[t] = ds
            except Exception as e:  # noqa: BLE001
                logger.warning(f"earnings lookup failed: {e}")
        return out

    def _needs_llm(self, post: dict, subs: list[dict]) -> str | None:
        rec = self.state.llm.get(str(post["id"]))
        have = (rec or {}).get("percentiles", {})
        missing = [q for q in subs if str(q["id"]) not in have and not (q.get("my_forecasts") or {}).get("latest")]
        if missing:
            return f"{len(missing)} sub-question(s) never forecast"
        if rec:
            age_h = (self.now - parse_dt(rec["time"])).total_seconds() / 3600
            soonest = min((spot_time(q) - self.now).total_seconds() / 3600 for q in subs if spot_time(q))
            if soonest <= self.cfg.llm_refresh_window_h and age_h >= self.cfg.llm_refresh_min_age_h:
                return f"refresh before spot ({soonest:.0f} h left, last LLM forecast {age_h:.0f} h old)"
        return None

    # ----------------------------------------------------------------- run --
    def run(self, posts: list[dict]) -> list[SubResult]:
        for post in posts:
            try:
                self._group(post)
            except Exception as e:  # noqa: BLE001 — one group must never stop the others
                logger.error(f"group {post.get('id')} failed: {e}\n{traceback.format_exc()}")
                self.results.append(SubResult(post.get("id"), -1, post.get("title", "")[:60], "?", "failed", repr(e)[:200]))
        self.state.save()
        self._write_logs()
        return self.results

    def _group(self, post: dict) -> None:
        spec = build_spec(post)
        g = post.get("group_of_questions") or {}
        subs = []
        for q in g.get("questions") or []:
            if not is_forecastable(q, self.now, self.cfg):
                continue
            if q.get("type") not in ("numeric", "discrete", "binary"):
                self.results.append(SubResult(post["id"], q["id"], q.get("label", ""), "?", "skipped",
                                              f"unsupported question type {q.get('type')}"))
                continue
            subs.append(q)
        gtrace = {"post_id": post["id"], "title": post.get("title"), "kind": spec.kind, "subs": []}
        self.trace["groups"].append(gtrace)
        if not subs:
            return
        to_submit: list[SubResult] = []
        llm_fallback: list[dict] = []

        if spec.is_market and any(q.get("type") == "binary" for q in subs):
            spec.kind = "other"  # a market title with YES/NO sub-questions → LLM path
        if spec.is_market:
            earnings = self._earnings(list(spec.tickers)) if spec.kind == "spread" else {}
            for q in subs:
                try:
                    cdf, info, sig = model_cdf(self.md, spec, q, self.cfg, earnings)
                except Exception as e:  # noqa: BLE001
                    logger.warning(f"model failed for q{q['id']}: {e}")
                    gtrace["subs"].append({"qid": q["id"], "error": repr(e)})
                    if str(q["id"]) not in self.state.subs and not (q.get("my_forecasts") or {}).get("latest"):
                        llm_fallback.append(q)
                    else:
                        self.results.append(SubResult(post["id"], q["id"], q.get("label", ""), spec.kind, "failed", repr(e)[:200]))
                    continue
                grid = Grid.from_question(q)
                qs = cdf_quantiles(cdf, grid)
                d = decide(q, self.now, qs, sig, self.state, self.cfg)
                r = SubResult(post["id"], q["id"], q.get("label", ""), spec.kind,
                              "pending" if d.submit else "skipped", d.reason, qs, info, cdf, sig)
                gtrace["subs"].append({"qid": q["id"], "label": q.get("label"), "decision": d.reason,
                                       "p10_p50_p90": qs, "info": info})
                (to_submit if d.submit else self.results).append(r)

        if (not spec.is_market or llm_fallback) and not self.cfg.llm_enabled:
            for q in (llm_fallback if spec.is_market else subs):
                self.results.append(SubResult(post["id"], q["id"], q.get("label", ""), spec.kind,
                                              "failed" if spec.is_market else "skipped",
                                              "market model failed and LLM disabled" if spec.is_market else "LLM disabled"))
        elif (not spec.is_market or llm_fallback) and self.cfg.llm_enabled:
            llm_subs = subs if not spec.is_market else llm_fallback
            why = self._needs_llm(post, llm_subs) if not llm_fallback else "market model failed"
            if why and self.cost >= self.cfg.max_run_cost_usd:
                for q in llm_subs:
                    self.results.append(SubResult(post["id"], q["id"], q.get("label", ""), "llm", "skipped", "run budget reached"))
            elif why:
                pct, reasoning, cost = asyncio.run(self._get_llm().forecast(post, llm_subs, self.now.date()))
                self.cost += cost
                rec = {"time": self.now.isoformat(), "percentiles": {}}
                for q in llm_subs:
                    if q["id"] not in pct:
                        self.results.append(SubResult(post["id"], q["id"], q.get("label", ""), "llm", "failed", "no parsable percentiles"))
                        continue
                    if q.get("type") == "binary":
                        if "p_yes" not in pct[q["id"]]:
                            self.results.append(SubResult(post["id"], q["id"], q.get("label", ""), "llm", "failed", "no p_yes"))
                            continue
                        p_yes = round(min(max(pct[q["id"]]["p_yes"], 0.02), 0.98), 4)
                        rec["percentiles"][str(q["id"])] = {"p_yes": p_yes}
                        to_submit.append(SubResult(post["id"], q["id"], q.get("label", ""), "llm", "pending", why,
                                                   [p_yes] * 3, {"model": "LLM group forecast", "reasoning": reasoning[:3000]},
                                                   None, f"llm:{self.now.isoformat()}", p_yes))
                        continue
                    if "p_yes" in pct[q["id"]]:
                        self.results.append(SubResult(post["id"], q["id"], q.get("label", ""), "llm", "failed", "p_yes given for a numeric question"))
                        continue
                    try:
                        cdf = llm_cdf(q, pct[q["id"]])
                    except Exception as e:  # noqa: BLE001
                        self.results.append(SubResult(post["id"], q["id"], q.get("label", ""), "llm", "failed", repr(e)[:200]))
                        continue
                    qs = cdf_quantiles(cdf, Grid.from_question(q))
                    rec["percentiles"][str(q["id"])] = {str(k): v for k, v in pct[q["id"]].items()}
                    to_submit.append(SubResult(post["id"], q["id"], q.get("label", ""), "llm", "pending", why, qs,
                                               {"model": "LLM group forecast", "reasoning": reasoning[:3000]}, cdf, f"llm:{self.now.isoformat()}"))
                gtrace["llm"] = {"reason": why, "cost": round(cost, 4), "percentiles": rec["percentiles"], "reasoning": reasoning}
                if rec["percentiles"]:
                    old = self.state.llm.get(str(post["id"]), {}).get("percentiles", {})
                    rec["percentiles"] = {**old, **rec["percentiles"]}
                    if self.submit:
                        self.state.llm[str(post["id"])] = rec
            else:
                for q in llm_subs:
                    self.results.append(SubResult(post["id"], q["id"], q.get("label", ""), "llm", "skipped", "no LLM refresh due"))

        if to_submit:
            self._submit_group(post, spec, to_submit)

    def _submit_group(self, post: dict, spec, items: list[SubResult]) -> None:
        payload = [{"question": r.qid, "probability_yes": r.p_yes} if r.p_yes is not None
                   else {"question": r.qid, "continuous_cdf": r.cdf} for r in items]
        if not self.submit:
            for r in items:
                r.status = "dry_run"
            self.results.extend(items)
            return
        try:
            self.api.post_forecasts(payload)  # one request for the whole group
        except Exception as e:  # noqa: BLE001
            for r in items:
                r.status, r.reason = "failed", f"POST: {e}"[:200]
            self.results.extend(items)
            return
        for r in items:
            r.status = "submitted"
            self.state.record(r.qid, self.now, r.quantiles, r.signature)
        self.results.extend(items)
        self._maybe_comment(post, items)

    def _maybe_comment(self, post: dict, items: list[SubResult]) -> None:
        last = self.state.comments.get(str(post["id"]))
        if last and (self.now - parse_dt(last)) < timedelta(hours=20):
            return
        lines = [f"Automated forecast update ({self.now:%Y-%m-%d %H:%M} UTC)."]
        for r in items:
            info = {k: v for k, v in r.info.items() if k != "reasoning"}
            lines.append(f"\n**{r.label}** — p10/p50/p90 ≈ {', '.join(f'{v:.4g}' for v in r.quantiles)}"
                         f" ({r.reason})\n{json.dumps(info, ensure_ascii=False, default=str)[:1200]}")
        llm_text = next((r.info.get("reasoning") for r in items if r.info.get("reasoning")), None)
        if llm_text:
            lines.append("\nReasoning:\n" + llm_text)
        try:
            self.api.post_private_comment(post["id"], "\n".join(lines)[:9000])
            self.state.comments[str(post["id"])] = self.now.isoformat()
        except Exception as e:  # noqa: BLE001 — comment is optional here; forecast already stands
            logger.warning(f"comment failed on post {post['id']}: {e}")

    # ---------------------------------------------------------------- logs --
    def summary(self) -> str:
        icon = {"submitted": "✅", "dry_run": "🧪", "skipped": "⏸️", "failed": "❌", "pending": "…"}
        lines = [f"## Market Pulse run {self.now:%Y-%m-%d %H:%M} UTC{'' if self.submit else ' (DRY RUN)'}", "",
                 "| | group | sub-question | kind | p10 / p50 / p90 | why |", "|---|---|---|---|---|---|"]
        for r in self.results:
            q = " / ".join(f"{v:.4g}" for v in r.quantiles) if r.quantiles else "—"
            lines.append(f"| {icon.get(r.status, r.status)} | {r.post_id} | {r.label[:40]} | {r.kind} | {q} | {r.reason[:90].replace('|', '/')} |")
        if not self.results:
            lines.append("| ℹ️ | | no open Market Pulse sub-questions | | | |")
        lines += ["", f"LLM cost this run: ${self.cost:.3f}"]
        return "\n".join(lines)

    def _write_logs(self) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        (self.log_dir / "run.json").write_text(json.dumps(self.trace, indent=1, ensure_ascii=False, default=str))
        s = self.summary()
        (self.log_dir / "summary.md").write_text(s)
        if os.getenv("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
                f.write(s + "\n")
