"""
LLM path for groups that are not driven by market data (earnings per share,
revenues, company guidance, anything new).

One research call + `llm_samples` forecaster calls per GROUP (not per
subquestion): every open subquestion is answered in the same JSON, so related
numbers (e.g. revenue, margin and opex guidance of one company; EPS and revenue
of one quarter) are reasoned about together and stay mutually consistent.
Percentiles from the samples are averaged (quantile averaging), then turned into
a CDF. Uses the same models as the main bot (config.Settings), read-only.
"""
from __future__ import annotations

import json
import logging
import re
from datetime import date, datetime

import numpy as np
from forecasting_tools import GeneralLlm
from forecasting_tools.ai_models.resource_managers.monetary_cost_manager import MonetaryCostManager

from config import Settings
from market_pulse.spec import group_text

logger = logging.getLogger(__name__)
PCTS = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)


def _clean(text: str, n: int) -> str:
    return re.sub(r"\s+\n", "\n", text or "")[:n]


def is_binary(q: dict) -> bool:
    return q.get("type") == "binary"


def _sub_lines(subs: list[dict]) -> str:
    out = []
    for q in subs:
        if is_binary(q):
            out.append(f'- id {q["id"]} | "{q.get("label")}" | YES/NO question → give the probability of YES '
                       f'| scored at {q.get("spot_scoring_time")}')
            continue
        sc = q["scaling"]
        out.append(
            f'- id {q["id"]} | "{q.get("label")}" | unit {q.get("unit") or "?"} | question range '
            f'{sc.get("nominal_min", sc["range_min"])} to {sc.get("nominal_max", sc["range_max"])} '
            f'({"open" if q.get("open_lower_bound") else "closed"} lower, '
            f'{"open" if q.get("open_upper_bound") else "closed"} upper) | scored at {q.get("spot_scoring_time")}'
        )
    return "\n".join(out)


def research_prompt(post: dict, subs: list[dict], today: date) -> str:
    return f"""Today is {today.isoformat()}. You are a research assistant for a forecaster.
Find the most relevant, up-to-date facts for forecasting each sub-question below. Prioritise:
- whether the figure has ALREADY been published (exact value, source, date) — if so say so clearly;
- the company's own guidance and the latest analyst consensus (with dates and sources);
- the last 4–8 reported values of the same metric and how actuals compared with consensus/guidance;
- scheduled dates (earnings releases) and anything since the last report that could move the number.
Be concise and quantitative; cite sources with dates.

Question group: {post.get("title")}
Background: {_clean(group_text(post, "description"), 2000)}
Resolution criteria: {_clean(group_text(post, "resolution_criteria"), 3000)}
Fine print: {_clean(group_text(post, "fine_print"), 1500)}
Sub-questions:
{_sub_lines(subs)}
"""


def forecast_prompt(post: dict, subs: list[dict], research: str, today: date) -> str:
    example = {}
    for q in subs[:2]:
        example[str(q["id"])] = {"p_yes": 0.0} if is_binary(q) else {str(p): 0.0 for p in PCTS}
    return f"""Today is {today.isoformat()}. You are an expert, well-calibrated forecaster competing in a
Metaculus tournament scored by log score on your full probability distribution.

Question group: {post.get("title")}
Background: {_clean(group_text(post, "description"), 2000)}
Resolution criteria (follow exactly, including units and rounding): {_clean(group_text(post, "resolution_criteria"), 3000)}
Fine print: {_clean(group_text(post, "fine_print"), 1500)}

Sub-questions (answer ALL of them, in the question's units):
{_sub_lines(subs)}

Research:
{_clean(research, 12000)}

Instructions:
- Reason briefly about each sub-question, and about how they relate to each other: they share
  information (same company/quarter/period), so your answers must be mutually consistent.
- If a value has already been officially published, centre tightly on it (allow only for
  rounding/definition risk).
- Otherwise start from consensus/guidance and the historical distribution of surprises
  (e.g. beat/miss sizes), and give honest uncertainty: tails matter for log score.
- Percentile values must be strictly increasing and in the question's units.
- For YES/NO sub-questions give "p_yes" (a probability between 0.01 and 0.99) instead of percentiles;
  start from the base rate (how often such things happen in the remaining time) and adjust for evidence.
- End with ONE JSON object (no code fence needed) mapping each sub-question id to its answer, e.g.
{json.dumps(example)}
"""


def parse_percentiles(text: str, ids: list[int]) -> dict[int, dict[float, float]]:
    """Last JSON object in the text → {qid: {0.05: v, ...}} (only valid, increasing entries)."""
    cands = re.findall(r"\{(?:[^{}]|\{[^{}]*\})*\}", text, re.S)
    for raw in reversed(cands):
        try:
            js = json.loads(raw)
        except json.JSONDecodeError:
            continue
        out: dict[int, dict[float, float]] = {}
        for qid in ids:
            d = js.get(str(qid)) or js.get(qid)
            if not isinstance(d, dict):
                continue
            if "p_yes" in d:
                try:
                    pv = float(d["p_yes"])
                except (TypeError, ValueError):
                    continue
                if 0 <= pv <= 1:
                    out[qid] = {"p_yes": pv}
                continue
            try:
                pts = {float(k): float(v) for k, v in d.items()}
            except (TypeError, ValueError):
                continue
            pts = {p: v for p, v in pts.items() if 0 < p < 1}
            vals = [pts[p] for p in sorted(pts)]
            if len(pts) >= 3 and all(b > a for a, b in zip(vals, vals[1:])):
                out[qid] = pts
        if out:
            return out
    return {}


def average_percentiles(samples: list[dict]) -> dict:
    if all("p_yes" in x for x in samples):
        # average in log-odds (more robust than the arithmetic mean for probabilities)
        import math
        lo = [math.log(min(max(x["p_yes"], 0.01), 0.99) / (1 - min(max(x["p_yes"], 0.01), 0.99))) for x in samples]
        m = sum(lo) / len(lo)
        return {"p_yes": 1 / (1 + math.exp(-m))}
    samples = [x for x in samples if "p_yes" not in x]
    return _average_numeric(samples)


def _average_numeric(samples: list[dict[float, float]]) -> dict[float, float]:
    keys = sorted(set.intersection(*(set(s) for s in samples)))
    avg = {k: float(np.mean([s[k] for s in samples])) for k in keys}
    vals = [avg[k] for k in keys]
    for i in range(1, len(vals)):  # keep strictly increasing after averaging
        if vals[i] <= vals[i - 1]:
            vals[i] = vals[i - 1] + 1e-9 * max(1.0, abs(vals[i - 1]))
    return dict(zip(keys, vals))


class GroupForecaster:
    def __init__(self, settings: Settings | None = None, n_samples: int = 2) -> None:
        self.s = settings or Settings()
        self.n = max(1, n_samples)

    def _llm(self, model: str, **kw) -> GeneralLlm:
        return GeneralLlm(model=model, temperature=kw.pop("temperature", 0.3), timeout=self.s.llm_timeout_s,
                          allowed_tries=self.s.llm_allowed_tries, max_tokens=self.s.max_output_tokens, **kw)

    def _researcher(self) -> GeneralLlm | None:
        if self.s.research_model.lower() == "none":
            return None
        extra = {}
        if self.s.research_native_search:
            extra["extra_body"] = {"plugins": [{"id": "web", "engine": "native"}],
                                   "web_search_options": {"search_context_size": self.s.search_context_size}}
        return self._llm(self.s.research_model, **extra)

    async def forecast(self, post: dict, subs: list[dict], today: date) -> tuple[dict[int, dict[float, float]], str, float]:
        """Returns ({qid: percentiles}, reasoning text for the comment, cost USD)."""
        with MonetaryCostManager() as cm:
            research = ""
            r = self._researcher()
            if r is not None:
                try:
                    research = await r.invoke(research_prompt(post, subs, today))
                except Exception as e:  # noqa: BLE001
                    logger.warning(f"research failed for post {post['id']}: {e}")
            fc = self._llm(self.s.forecaster_model)
            outs, texts = [], []
            for _ in range(self.n):
                try:
                    t = await fc.invoke(forecast_prompt(post, subs, research, today))
                except Exception as e:  # noqa: BLE001
                    logger.warning(f"forecast call failed for post {post['id']}: {e}")
                    continue
                texts.append(t)
                outs.append(parse_percentiles(t, [q["id"] for q in subs]))
            cost = float(cm.current_usage)
        result: dict[int, dict[float, float]] = {}
        for q in subs:
            got = [o[q["id"]] for o in outs if q["id"] in o]
            if len(got) >= max(1, (self.n + 1) // 2):
                result[q["id"]] = average_percentiles(got)
        reasoning = (texts[0] if texts else "")[:6000]
        return result, reasoning, cost

    async def earnings_dates(self, tickers: list[str], today: date) -> tuple[dict[str, list[date]], float]:
        """Next earnings release date per ticker (cheap research model, cached by the caller)."""
        r = self._researcher()
        if r is None or not tickers:
            return {}, 0.0
        prompt = (f"Today is {today.isoformat()}. For each ticker give the date of its NEXT quarterly earnings "
                  f"release (confirmed if announced, otherwise the best estimate) and whether it is before or "
                  f"after the US market open. Tickers: {', '.join(tickers)}. Answer with ONE JSON object like "
                  '{"NVDA": {"date": "YYYY-MM-DD", "timing": "after_close", "confirmed": true}} and nothing else.')
        with MonetaryCostManager() as cm:
            try:
                text = await r.invoke(prompt)
            except Exception as e:  # noqa: BLE001
                logger.warning(f"earnings lookup failed: {e}")
                return {}, float(cm.current_usage)
            cost = float(cm.current_usage)
        out: dict[str, list[date]] = {}
        m = re.findall(r"\{(?:[^{}]|\{[^{}]*\})*\}", text, re.S)
        for raw in reversed(m):
            try:
                js = json.loads(raw)
            except json.JSONDecodeError:
                continue
            for t, v in js.items():
                try:
                    d = date.fromisoformat(str(v.get("date"))[:10])
                except (AttributeError, ValueError):
                    continue
                # After-close releases move the NEXT session's price.
                if "after" in str(v.get("timing", "")).lower():
                    from market_pulse.calendar import is_trading_day
                    from datetime import timedelta
                    d = d + timedelta(days=1)
                    while not is_trading_day(d):
                        d += timedelta(days=1)
                out[t.upper()] = [d]
            break
        return out, cost
