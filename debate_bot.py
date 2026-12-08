"""
DebateBot — built on the official Metaculus template (main.py → FallTemplateBot2026).

Per question:
  research (AskNews + LLM web search, each optional and fault-tolerant)
  → N independent chains of: forecaster draft → critic review → forecaster revision
  → parse each chain (LLM parser + regex cross-check for binary)
  → aggregate (median) and calibrate (extreme guard, clamps, MC floor)
  → validate → submit forecast → submit private reasoning comment
  → write a full JSON trace to logs/

Anything that looks wrong raises; the question is NOT submitted and will be
retried on the next scheduled run.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from forecasting_tools.ai_models.resource_managers.monetary_cost_manager import MonetaryCostManager
from forecasting_tools import (
    AskNewsSearcher,
    BinaryPrediction,
    BinaryQuestion,
    DatePercentile,
    DateQuestion,
    ForecastReport,
    GeneralLlm,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOption,
    PredictedOptionList,
    ReasonedPrediction,
    clean_indents,
    structure_output,
)

import prompts
from config import Settings
from main import FallTemplateBot2026
from state import BotState
from validation import (
    ForecastValidationError,
    calibrate_binary,
    calibrate_multiple_choice,
    check_numeric_units_sane,
    regex_last_probability,
    regex_option_probabilities,
    validate_binary,
    validate_multiple_choice,
    validate_numeric_cdf,
)

logger = logging.getLogger(__name__)

RESOLVED_MSG = (
    "- If the text concludes the question has ALREADY resolved in the past, do NOT return "
    "a parsed output; indicate the answer is not explicitly given."
)


class BudgetExceeded(RuntimeError):
    pass


def _qkey(question: MetaculusQuestion) -> str:
    return str(question.id_of_question)


class DebateBot(FallTemplateBot2026):
    def __init__(
        self,
        settings: Settings,
        state: BotState,
        log_dir: Path,
        submit: bool,
        **kwargs: Any,
    ) -> None:
        self.settings = settings
        self.state = state
        self.log_dir = log_dir
        self.submit = submit
        self.run_cost = 0.0
        self._traces: dict[str, dict] = {}
        self._question_semaphore = asyncio.Semaphore(settings.max_concurrent_questions)
        mk = lambda m: GeneralLlm(  # noqa: E731
            model=m, temperature=0.3, timeout=settings.llm_timeout_s, allowed_tries=settings.llm_allowed_tries,
            max_tokens=settings.max_output_tokens,
        )
        super().__init__(
            research_reports_per_question=1,
            predictions_per_research_report=settings.n_chains,
            use_research_summary_to_forecast=False,
            enable_summarize_research=False,
            publish_reports_to_metaculus=False,  # we publish ourselves, after validation
            folder_to_save_reports_to=None,
            skip_previously_forecasted_questions=True,
            extra_metadata_in_explanation=True,
            # A question is only forecast if a majority of chains succeeded.
            required_successful_predictions=0.6,
            llms={
                "default": mk(settings.forecaster_model),
                "critic": mk(settings.critic_model),
                "parser": GeneralLlm(model=settings.parser_model, temperature=0.0, timeout=90, allowed_tries=settings.llm_allowed_tries, max_tokens=4000),
                "summarizer": GeneralLlm(model=settings.parser_model, temperature=0.0, max_tokens=2000),
                "researcher": self._make_researcher(settings),
            },
            **kwargs,
        )

    @staticmethod
    def _make_researcher(settings: Settings) -> GeneralLlm | str:
        if settings.research_model.lower() == "none":
            return "no_research"
        extra: dict[str, Any] = {}
        if settings.research_native_search:
            extra["extra_body"] = {
                "plugins": [{"id": "web", "engine": "native"}],
                "web_search_options": {"search_context_size": settings.search_context_size},
            }
        return GeneralLlm(
            model=settings.research_model, temperature=0.3, timeout=settings.llm_timeout_s,
            allowed_tries=settings.llm_allowed_tries, max_tokens=settings.max_output_tokens, **extra,
        )

    @staticmethod
    def _get_research_prompt(question: MetaculusQuestion, researcher: Any = None) -> str:
        return prompts.research_prompt(question)

    @classmethod
    def _llm_config_defaults(cls) -> dict[str, str | GeneralLlm | None]:
        defaults = super()._llm_config_defaults()
        defaults["critic"] = defaults["default"]
        return defaults

    # ================================================================ research ==

    async def run_research(self, question: MetaculusQuestion) -> str:
        trace = self._traces.setdefault(_qkey(question), {})
        sources: dict[str, str] = {}

        async def asknews() -> None:
            import os
            if not (os.getenv("ASKNEWS_API_KEY") or (os.getenv("ASKNEWS_CLIENT_ID") and os.getenv("ASKNEWS_SECRET"))):
                return
            try:
                sources["AskNews"] = await AskNewsSearcher().call_preconfigured_version(
                    "asknews/news-summaries", question.question_text
                )
            except Exception as e:
                logger.warning(f"AskNews failed for {question.page_url}: {e}")
                trace.setdefault("research_errors", []).append(f"AskNews: {e!r}")

        async def llm_search() -> None:
            researcher = self.get_llm("researcher")
            if not isinstance(researcher, GeneralLlm):
                return
            try:
                sources["Web search"] = await researcher.invoke(prompts.research_prompt(question))
            except Exception as e:
                logger.warning(f"LLM web research failed for {question.page_url}: {e}")
                trace.setdefault("research_errors", []).append(f"LLM search: {e!r}")

        await asyncio.gather(asknews(), llm_search())
        trace["research_sources"] = sources
        if not sources:
            logger.warning(f"No research available for {question.page_url}; forecasting from base rates.")
        return "\n\n".join(f"## {name}\n{text}" for name, text in sources.items())

    # =================================================================== chain ==

    async def _chain(self, question: MetaculusQuestion, research: str) -> tuple[str, dict]:
        """forecaster → critic → revise. Returns (final_text, chain_record)."""
        trace = self._traces.setdefault(_qkey(question), {})
        simple = trace.get("mode") == "simple"
        forecaster = self.get_llm("default", "llm")
        critic = self.get_llm("critic", "llm")
        rec: dict[str, Any] = {"mode": "simple" if simple else "debate"}

        draft = await forecaster.invoke(prompts.forecaster_prompt(question, research))
        rec["draft"] = draft
        if simple:
            final_text = draft
        else:
            critique = await critic.invoke(prompts.critic_prompt(question, research, draft))
            rec["critique"] = critique
            final_text = await forecaster.invoke(prompts.revise_prompt(question, research, draft, critique))
        rec["final_text"] = final_text
        trace.setdefault("chains", []).append(rec)
        return final_text, rec

    @staticmethod
    def _comment_reasoning(rec: dict) -> str:
        parts = [rec["final_text"]]
        if rec.get("critique"):
            crit = rec["critique"]
            if len(crit) > 2000:
                crit = crit[:2000] + " …[truncated]"
            parts.append("**Reviewer critique considered before the final answer:**\n" + crit)
        return "\n\n".join(parts)

    async def _parse(self, text: str, output_type: Any, instructions: str) -> Any:
        return await structure_output(
            text,
            output_type,
            model=self.get_llm("parser", "llm"),
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=instructions,
        )

    # ------------------------------------------------------------- binary --
    async def _run_forecast_on_binary(self, question: BinaryQuestion, research: str) -> ReasonedPrediction[float]:
        final_text, rec = await self._chain(question, research)
        parsed: BinaryPrediction = await self._parse(
            final_text, BinaryPrediction,
            "The text gives a probability forecast for a binary question.\n" + RESOLVED_MSG,
        )
        p = float(parsed.prediction_in_decimal)
        # Cross-check the LLM parser against a plain regex — catches parser slips.
        regex_p = regex_last_probability(final_text)
        rec["draft_prob_regex"] = regex_last_probability(rec["draft"])
        rec["parsed"] = p
        if regex_p is not None and abs(regex_p - p) > 0.015:
            raise ForecastValidationError(f"Parser says {p:.3f} but text says {regex_p:.3f}")
        if not 0 <= p <= 1:
            raise ForecastValidationError(f"Parsed probability out of range: {p}")
        return ReasonedPrediction(prediction_value=p, reasoning=self._comment_reasoning(rec))

    # ---------------------------------------------------- multiple choice --
    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        final_text, rec = await self._chain(question, research)
        parsed: PredictedOptionList = await self._parse(
            final_text, PredictedOptionList,
            clean_indents(
                f"""
                Option names must be exactly one of: {question.options}
                Remove any "Option" prefix that is not part of those names. Include options with 0%.
                {RESOLVED_MSG}
                """
            ),
        )
        probs = {o.option_name: o.probability for o in parsed.predicted_options}
        rec["parsed"] = probs
        if set(probs) != set(question.options):
            raise ForecastValidationError(f"Parsed options {list(probs)} != {question.options}")
        # Cross-check the LLM parser against the literal "Option: NN%" lines.
        text_probs = regex_option_probabilities(final_text, question.options)
        if text_probs is not None:
            total = sum(probs.values()) or 1
            for o in question.options:
                if abs(probs[o] / total - text_probs[o]) > 0.02:
                    raise ForecastValidationError(
                        f"Parser says {o!r}={probs[o]:.3f} but text says {text_probs[o]:.3f}"
                    )
        return ReasonedPrediction(prediction_value=parsed, reasoning=self._comment_reasoning(rec))

    # ------------------------------------------------------------- numeric --
    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        final_text, rec = await self._chain(question, research)
        instructions = clean_indents(
            f"""
            The text gives a forecast distribution for: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {RESOLVED_MSG}
            - Give values in the question's units: {question.unit_of_measure}. If the text uses other
              units (e.g. $500,000,000 when units are "B $"), convert (→ 0.5).
            - Turn scientific notation into plain numbers.
            - If percentiles are not explicitly given, do not return a parsed output.
            """
        )
        percentiles: list[Percentile] = await self._parse(final_text, list[Percentile], instructions)
        rec["parsed"] = [(p.percentile, p.value) for p in percentiles]
        check_numeric_units_sane([p.value for p in percentiles], question.lower_bound, question.upper_bound)
        dist = NumericDistribution.from_question(percentiles, question)
        return ReasonedPrediction(prediction_value=dist, reasoning=self._comment_reasoning(rec))

    # ---------------------------------------------------------------- date --
    async def _run_forecast_on_date(self, question: DateQuestion, research: str) -> ReasonedPrediction[NumericDistribution]:
        final_text, rec = await self._chain(question, research)
        dates: list[DatePercentile] = await self._parse(
            final_text, list[DatePercentile],
            "The text gives a date distribution. Return the final percentiles as datetimes "
            "(assume midnight UTC).\n" + RESOLVED_MSG,
        )
        percentiles = [Percentile(percentile=d.percentile, value=d.value.timestamp()) for d in dates]
        rec["parsed"] = [(d.percentile, d.value.isoformat()) for d in dates]
        dist = NumericDistribution.from_question(percentiles, question)
        return ReasonedPrediction(prediction_value=dist, reasoning=self._comment_reasoning(rec))

    # ======================================================= aggregation ==

    async def _aggregate_predictions(self, predictions: list, question: MetaculusQuestion):
        trace = self._traces.setdefault(_qkey(question), {})
        notes: list[str] = trace.setdefault("calibration_notes", [])
        s = self.settings
        if isinstance(question, BinaryQuestion):
            cal = calibrate_binary(
                predictions, s.binary_min, s.binary_max, s.extreme_low, s.extreme_high
            )
            notes.extend(cal.notes)
            trace["aggregation"] = {"chain_probs": cal.raw_chain_probs, "median": cal.median_prob, "final": cal.final_prob}
            return cal.final_prob
        aggregated = await super()._aggregate_predictions(predictions, question)
        if isinstance(question, MultipleChoiceQuestion):
            raw = {o.option_name: o.probability for o in aggregated.predicted_options}
            final, mc_notes = calibrate_multiple_choice(raw, question.options, s.mc_min_option)
            notes.extend(mc_notes)
            trace["aggregation"] = {"raw": raw, "final": final}
            return PredictedOptionList(
                predicted_options=[PredictedOption(option_name=o, probability=final[o]) for o in question.options]
            )
        trace["aggregation"] = {
            "declared_percentiles": [(p.percentile, p.value) for p in aggregated.declared_percentiles]
        }
        return aggregated

    def _create_unified_explanation(self, question, research_prediction_collections, aggregated_prediction, final_cost, time_spent_in_minutes) -> str:
        text = super()._create_unified_explanation(
            question, research_prediction_collections, aggregated_prediction, final_cost, time_spent_in_minutes
        )
        trace = self._traces.get(_qkey(question), {})
        notes = trace.get("calibration_notes") or ["No adjustment needed."]
        method = (
            f"# METHOD\n{self.settings.n_chains} independent chains of forecaster "
            f"({self.settings.forecaster_model}) → critic ({self.settings.critic_model}) → revision; "
            "final = median across chains, then calibration guard-rails.\n\n"
            "Calibration applied to the final forecast:\n" + "\n".join(f"- {n}" for n in notes)
        )
        if trace.get("mode") == "simple":
            method += "\n- Fallback mode: critic step skipped after repeated pipeline failures."
        return text + "\n\n" + method

    # =================================================== per-question run ==

    async def _run_individual_question(self, question: MetaculusQuestion) -> ForecastReport:
        key = _qkey(question)
        trace = self._traces.setdefault(key, {})
        trace.update(self._question_record(question))
        failures = self.state.failures(question.id_of_question)
        trace["previous_failures"] = failures
        if failures >= self.settings.full_attempts_before_fallback:
            trace["mode"] = "simple"
        started = time.time()
        cost_manager = MonetaryCostManager()
        async with self._question_semaphore:
            try:
                if self.run_cost >= self.settings.max_run_cost_usd:
                    raise BudgetExceeded(
                        f"Run budget ${self.settings.max_run_cost_usd} reached (spent ${self.run_cost:.2f}); "
                        "question left for the next run."
                    )
                # Our own cost manager also captures spend on questions that FAIL.
                with cost_manager:
                    report = await asyncio.wait_for(
                        super()._run_individual_question(question), timeout=self.settings.question_timeout_s
                    )
                self._validate_report(report)
                trace["final_prediction"] = self._readable(report)
                trace["comment"] = report.explanation
                if self.submit:
                    self._publish(report)
                    trace["submitted"] = True
                else:
                    trace["submitted"] = False
                    trace["dry_run"] = True
                self.state.clear(question.id_of_question)
                return report
            except BudgetExceeded as e:
                trace["skipped"] = str(e)
                raise
            except BaseException as e:
                trace["error"] = f"{type(e).__name__}: {e}"
                trace["submitted"] = trace.get("submitted", False)
                if not isinstance(e, asyncio.CancelledError):
                    self.state.record_failure(question.id_of_question)
                raise
            finally:
                spent = float(cost_manager.current_usage or 0.0)
                self.run_cost += spent
                trace["cost_usd"] = round(spent, 5)
                trace["seconds"] = round(time.time() - started, 1)
                self._write_trace(question, trace)

    # ------------------------------------------------------------------
    def _validate_report(self, report: ForecastReport) -> None:
        q, pred = report.question, report.prediction
        if isinstance(q, BinaryQuestion):
            validate_binary(pred)
        elif isinstance(q, MultipleChoiceQuestion):
            validate_multiple_choice({o.option_name: o.probability for o in pred.predicted_options}, q.options)
        elif isinstance(q, (NumericQuestion, DateQuestion)):
            cdf = [p.percentile for p in pred.get_cdf()]
            validate_numeric_cdf(cdf, q.cdf_size, q.open_lower_bound, q.open_upper_bound)
        else:
            raise ForecastValidationError(f"Unsupported question type {type(q).__name__}")
        if not report.explanation or len(report.explanation) < 200:
            raise ForecastValidationError("Reasoning comment is missing or too short")

    def _publish(self, report: ForecastReport) -> None:
        """Post forecast, then the private comment. A failed comment is queued for retry."""
        q = report.question
        client = self.metaculus_client
        if q.id_of_question is None or q.id_of_post is None:
            raise ForecastValidationError("Question/post id missing")
        if isinstance(q, BinaryQuestion):
            client.post_binary_question_prediction(q.id_of_question, report.prediction)
        elif isinstance(q, MultipleChoiceQuestion):
            client.post_multiple_choice_question_prediction(
                q.id_of_question, {o.option_name: o.probability for o in report.prediction.predicted_options}
            )
        else:
            cdf = [p.percentile for p in report.prediction.get_cdf()]
            client.post_numeric_question_prediction(q.id_of_question, cdf)
        try:
            client.post_question_comment(q.id_of_post, report.explanation, is_private=True)
        except Exception as e:
            logger.error(f"Forecast posted but comment failed for {q.page_url}: {e}. Queued for retry.")
            self.state.add_pending_comment(q.id_of_post, report.explanation, q.page_url)

    def retry_pending_comments(self) -> None:
        for post_id, item in list(self.state.pending_comments.items()):
            try:
                self.metaculus_client.post_question_comment(int(post_id), item["text"], is_private=True)
                self.state.remove_pending_comment(post_id)
                logger.info(f"Posted previously failed comment on {item.get('page_url')}")
            except Exception as e:
                logger.error(f"Pending comment still failing for {item.get('page_url')}: {e}")

    # ------------------------------------------------------------------
    @staticmethod
    def _readable(report: ForecastReport) -> Any:
        q, p = report.question, report.prediction
        if isinstance(q, BinaryQuestion):
            return p
        if isinstance(q, MultipleChoiceQuestion):
            return {o.option_name: round(o.probability, 4) for o in p.predicted_options}
        return {"declared_percentiles": [(x.percentile, x.value) for x in p.declared_percentiles]}

    @staticmethod
    def _question_record(q: MetaculusQuestion) -> dict:
        rec: dict[str, Any] = {
            "question_id": q.id_of_question,
            "post_id": q.id_of_post,
            "url": q.page_url,
            "type": type(q).__name__,
            "title": q.question_text,
            "background": q.background_info,
            "resolution_criteria": q.resolution_criteria,
            "fine_print": q.fine_print,
            "close_time": q.close_time.isoformat() if q.close_time else None,
            "scheduled_resolution_time": q.scheduled_resolution_time.isoformat() if q.scheduled_resolution_time else None,
            "tournaments": q.tournament_slugs,
            "run_started_utc": datetime.now(timezone.utc).isoformat(),
        }
        if isinstance(q, MultipleChoiceQuestion):
            rec["options"] = q.options
        if isinstance(q, (NumericQuestion, DateQuestion)):
            rec["bounds"] = {
                "lower": str(q.lower_bound), "upper": str(q.upper_bound),
                "open_lower": q.open_lower_bound, "open_upper": q.open_upper_bound,
                "unit": getattr(q, "unit_of_measure", None),
            }
        return rec

    def _write_trace(self, q: MetaculusQuestion, trace: dict) -> None:
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            status = "ok" if trace.get("submitted") else ("dry" if trace.get("dry_run") else "fail")
            path = self.log_dir / f"{stamp}_q{q.id_of_question}_{status}.json"
            path.write_text(json.dumps(trace, indent=2, ensure_ascii=False, default=str))
        except Exception as e:  # logging must never break forecasting
            logger.error(f"Could not write trace for {q.page_url}: {e}")
