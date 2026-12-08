"""
AcxBot — DebateBot tuned for year-long questions.

Differences from the main bot (everything else — parsing, validation, calibration
guard-rails, publishing, traces — is inherited unchanged):
  - research and forecaster prompts emphasise base rates and historical analogies
    and discount short-term news (acx/prompts.py);
  - more chains (default 5) and more debate rounds (default 2: substance critique,
    then calibration audit);
  - odd chains swap forecaster/critic models, so the median is a 2-model ensemble;
  - tighter extreme guard (acx/config.py);
  - a ledger of every submission (forecast, per-chain values, Chinese summary, cost)
    for the final forecast list, plus a total-contest cost cap.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import timezone
from pathlib import Path
from typing import Any

from forecasting_tools import (
    AskNewsSearcher,
    BinaryQuestion,
    DateQuestion,
    ForecastReport,
    GeneralLlm,
    MetaculusQuestion,
    MultipleChoiceQuestion,
)

from acx import prompts as acx_prompts
from acx.config import AcxSettings, core_settings
from acx.ledger import Ledger
from debate_bot import BudgetExceeded, DebateBot, _qkey
from state import BotState

logger = logging.getLogger(__name__)


def _model_name(llm: Any) -> str:
    return getattr(llm, "model", str(llm))


def format_forecast(question: MetaculusQuestion, readable: Any) -> str:
    """Human-readable forecast for the list (binary %, MC options, numeric 10/50/90)."""
    if isinstance(question, BinaryQuestion) or isinstance(readable, float):
        return f"{float(readable):.1%}"
    if isinstance(question, MultipleChoiceQuestion) or (isinstance(readable, dict) and "declared_percentiles" not in readable):
        return "；".join(f"{k} {v:.0%}" for k, v in readable.items())
    pts = dict(readable.get("declared_percentiles", []))
    if not pts:
        return "（分布）"

    def near(target: float) -> float:
        return min(pts.items(), key=lambda kv: abs(kv[0] - target))[1]

    def fmt(v: float) -> str:
        if isinstance(question, DateQuestion):
            from datetime import datetime
            return datetime.fromtimestamp(v, tz=timezone.utc).strftime("%Y-%m-%d")
        return f"{v:.4g}"

    unit = getattr(question, "unit_of_measure", "") or ""
    return f"中位數 {fmt(near(0.5))}（10%: {fmt(near(0.1))}，90%: {fmt(near(0.9))}）{unit}".strip()


class AcxBot(DebateBot):
    def __init__(
        self,
        acx: AcxSettings,
        state: BotState,
        ledger: Ledger,
        log_dir: Path,
        submit: bool,
        **kwargs: Any,
    ) -> None:
        self.acx = acx
        self.ledger = ledger
        super().__init__(settings=core_settings(acx), state=state, log_dir=log_dir, submit=submit, **kwargs)

    @property
    def snapshot_text(self) -> str:
        d = self.acx.snapshot_deadline
        return d.strftime("%Y-%m-%d %H:%M UTC") if d else "mid/late January 2027"

    # ---------------------------------------------------------------- research --
    async def run_research(self, question: MetaculusQuestion) -> str:
        """Same sources as the main bot, but the web-search brief asks for history first."""
        import os

        trace = self._traces.setdefault(_qkey(question), {})
        sources: dict[str, str] = {}

        async def asknews() -> None:
            if not (os.getenv("ASKNEWS_API_KEY") or (os.getenv("ASKNEWS_CLIENT_ID") and os.getenv("ASKNEWS_SECRET"))):
                return
            try:
                sources["AskNews (recent news — weigh lightly for a year-long question)"] = (
                    await AskNewsSearcher().call_preconfigured_version("asknews/news-summaries", question.question_text)
                )
            except Exception as e:
                logger.warning(f"AskNews failed for {question.page_url}: {e}")
                trace.setdefault("research_errors", []).append(f"AskNews: {e!r}")

        async def llm_search() -> None:
            researcher = self.get_llm("researcher")
            if not isinstance(researcher, GeneralLlm):
                return
            try:
                sources["Web search (history, base rates, current status)"] = await researcher.invoke(
                    acx_prompts.research_prompt(question)
                )
            except Exception as e:
                logger.warning(f"LLM web research failed for {question.page_url}: {e}")
                trace.setdefault("research_errors", []).append(f"LLM search: {e!r}")

        await asyncio.gather(asknews(), llm_search())
        trace["research_sources"] = sources
        return "\n\n".join(f"## {name}\n{text}" for name, text in sources.items())

    # ------------------------------------------------------------------- chain --
    async def _chain(self, question: MetaculusQuestion, research: str) -> tuple[str, dict]:
        trace = self._traces.setdefault(_qkey(question), {})
        idx = trace.get("chain_counter", 0)
        trace["chain_counter"] = idx + 1  # set before any await → unique per chain
        simple = trace.get("mode") == "simple"

        swap = self.acx.alternate_roles and idx % 2 == 1
        forecaster = self.get_llm("critic" if swap else "default", "llm")
        critic = self.get_llm("default" if swap else "critic", "llm")
        rec: dict[str, Any] = {
            "chain": idx,
            "mode": "simple" if simple else "debate",
            "forecaster_model": _model_name(forecaster),
            "critic_model": None if simple else _model_name(critic),
            "rounds": [],
        }
        snap = self.snapshot_text
        current = await forecaster.invoke(acx_prompts.forecaster_prompt(question, research, snap))
        rec["draft"] = current
        if not simple:
            for r in range(1, max(1, self.acx.debate_rounds) + 1):
                critique = await critic.invoke(acx_prompts.critic_prompt(question, research, current, r, snap))
                revised = await forecaster.invoke(
                    acx_prompts.revise_prompt(question, research, current, critique, r, snap)
                )
                rec["rounds"].append({"round": r, "critique": critique, "revision": revised})
                current = revised
            rec["critique"] = "\n\n".join(
                f"(round {x['round']}) {x['critique']}" for x in rec["rounds"]
            )
        rec["final_text"] = current
        trace.setdefault("chains", []).append(rec)
        return current, rec

    def _create_unified_explanation(self, question, research_prediction_collections, aggregated_prediction, final_cost, time_spent_in_minutes) -> str:
        text = super()._create_unified_explanation(
            question, research_prediction_collections, aggregated_prediction, final_cost, time_spent_in_minutes
        )
        return text + (
            f"\n\nACX long-horizon mode: {self.acx.debate_rounds} critique/revision round(s) per chain "
            f"(substance, then calibration audit); "
            f"{'forecaster/critic models alternate across chains' if self.acx.alternate_roles else 'fixed roles'}; "
            "prompts weight base rates and historical analogies over recent news."
        )

    # ------------------------------------------------------- per question run --
    async def _run_individual_question(self, question: MetaculusQuestion) -> ForecastReport:
        # The ledger already includes every finished question of this run.
        if self.ledger.total_cost_usd >= self.acx.max_total_cost_usd:
            raise BudgetExceeded(
                f"Contest budget ${self.acx.max_total_cost_usd} reached "
                f"(spent ${self.ledger.total_cost_usd:.2f}); raise ACX_MAX_TOTAL_COST_USD to continue."
            )
        trace = self._traces.setdefault(_qkey(question), {})
        try:
            report = await super()._run_individual_question(question)
        finally:
            # DebateBot writes this question's own spend (success or failure) here.
            self.ledger.add_cost(trace.get("cost_usd") or 0.0)
            self.ledger.save()
        await self._record(question, report, trace)
        return report

    async def _record(self, question: MetaculusQuestion, report: ForecastReport, trace: dict) -> None:
        readable = self._readable(report)
        forecast_text = format_forecast(question, readable)
        chains = trace.get("chains", [])
        rationale = ""
        if chains:
            # The chain whose own answer is closest to the final forecast speaks for it.
            rationale = chains[len(chains) // 2]["final_text"]
            agg = trace.get("aggregation", {})
            if isinstance(question, BinaryQuestion) and agg.get("chain_probs"):
                probs = agg["chain_probs"]
                final = agg.get("final", probs[0])
                best = min(range(len(probs)), key=lambda i: abs(probs[i] - final))
                if best < len(chains):
                    rationale = chains[best]["final_text"]
        summary_zh = ""
        try:
            summary_zh = await self.get_llm("parser", "llm").invoke(
                acx_prompts.summary_zh_prompt(question.question_text or "", forecast_text, rationale[:6000])
            )
        except Exception as e:  # nice-to-have only
            logger.warning(f"Chinese summary failed for {question.page_url}: {e}")
        self.ledger.record(question.id_of_question, {
            "question_id": question.id_of_question,
            "post_id": question.id_of_post,
            "title": question.question_text,
            "url": question.page_url,
            "type": type(question).__name__,
            "forecast": readable,
            "forecast_text": forecast_text,
            "aggregation": trace.get("aggregation"),
            "calibration_notes": trace.get("calibration_notes", []),
            "chain_models": [c.get("forecaster_model") for c in chains],
            "mode": trace.get("mode", "debate"),
            "summary_zh": (summary_zh or "").strip(),
            "rationale_en": rationale,
            "cost_usd": trace.get("cost_usd"),
            "submitted": bool(trace.get("submitted")),
        })
        self.ledger.save()
