"""
Prompts for the forecaster → critic → revise loop. Kept in one file so they are
easy to iterate on after reviewing MiniBench results.
"""
from __future__ import annotations

from datetime import datetime, timezone

from forecasting_tools import (
    BinaryQuestion,
    DateQuestion,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericQuestion,
    clean_indents,
)


def _fmt_dt(dt: datetime | None) -> str:
    return dt.strftime("%Y-%m-%d %H:%M UTC") if dt else "unknown"


def bounds_text(question: NumericQuestion | DateQuestion) -> str:
    if isinstance(question, DateQuestion):
        lo, hi, unit = question.lower_bound.date().isoformat(), question.upper_bound.date().isoformat(), ""
    else:
        lo = question.nominal_lower_bound if question.nominal_lower_bound is not None else question.lower_bound
        hi = question.nominal_upper_bound if question.nominal_upper_bound is not None else question.upper_bound
        unit = question.unit_of_measure or ""
    lo_msg = (
        f"The question creator thinks the outcome is likely not lower than {lo} {unit}."
        if question.open_lower_bound
        else f"The outcome can NOT be lower than {lo} {unit}."
    )
    hi_msg = (
        f"The question creator thinks the outcome is likely not higher than {hi} {unit}."
        if question.open_upper_bound
        else f"The outcome can NOT be higher than {hi} {unit}."
    )
    return f"{lo_msg}\n{hi_msg}"


def question_block(question: MetaculusQuestion) -> str:
    """Everything the question says, verbatim. Misreading fine print is the #1 avoidable error."""
    extra = ""
    if isinstance(question, MultipleChoiceQuestion):
        extra = f"\nOPTIONS (exact names, in order): {question.options}"
    elif isinstance(question, (NumericQuestion, DateQuestion)):
        unit = getattr(question, "unit_of_measure", None) or "not stated (infer it)"
        extra = f"\nUNITS: {unit}\n{bounds_text(question)}"
    if getattr(question, "group_question_option", None):
        extra += f"\nThis is the sub-question for: {question.group_question_option}"
    return clean_indents(
        f"""
        QUESTION: {question.question_text}

        BACKGROUND:
        {question.background_info or "(none)"}

        RESOLUTION CRITERIA:
        {question.resolution_criteria or "(none)"}

        FINE PRINT:
        {question.fine_print or "(none)"}
        {extra}

        METACULUS CONVENTIONS (read carefully):
        - Questions are forward-looking: unless the text says otherwise, assume the event
          has NOT already happened as of when the question opened.
        - "Before <date>" / "by <date>" means the event must happen in the window between
          now and that date; check exactly which time zone and whether the date is inclusive.
        - Only the resolution criteria and fine print decide the outcome, not the title.

        TODAY: {datetime.now(timezone.utc).strftime("%Y-%m-%d")}
        QUESTION CLOSES: {_fmt_dt(question.close_time)}
        SCHEDULED RESOLUTION: {_fmt_dt(question.scheduled_resolution_time)}
        """
    )


def answer_format(question: MetaculusQuestion) -> str:
    if isinstance(question, BinaryQuestion):
        return 'The last line you write must be exactly: "Probability: ZZ%" (a number 1-99).'
    if isinstance(question, MultipleChoiceQuestion):
        lines = "\n".join(f"{o}: XX%" for o in question.options)
        return (
            "Finish with one line per option, using the EXACT option names, in this order, "
            f"summing to 100%:\n{lines}"
        )
    if isinstance(question, DateQuestion):
        return clean_indents(
            """
            Finish with exactly these lines (dates as YYYY-MM-DD, chronological):
            Percentile 10: YYYY-MM-DD
            Percentile 20: YYYY-MM-DD
            Percentile 40: YYYY-MM-DD
            Percentile 60: YYYY-MM-DD
            Percentile 80: YYYY-MM-DD
            Percentile 90: YYYY-MM-DD
            """
        )
    return clean_indents(
        """
        Finish with exactly these lines, in the question's UNITS, plain numbers
        (no scientific notation), strictly increasing:
        Percentile 10: XX
        Percentile 20: XX
        Percentile 40: XX
        Percentile 60: XX
        Percentile 80: XX
        Percentile 90: XX
        """
    )


def _type_guidance(question: MetaculusQuestion) -> str:
    if isinstance(question, BinaryQuestion):
        return clean_indents(
            """
            Work through:
            (a) Exactly what must happen, by when, for YES — per the resolution criteria and fine print.
            (b) Time remaining until resolution.
            (c) Base rate / reference class, and the status-quo outcome if nothing changes.
            (d) The most plausible path to YES and to NO.
            (e) Evidence from the research that moves you away from the base rate, and how much.
            For political questions, weight what actors have actually done over what they say.
        Calibration rules: the world usually changes slowly, so weight the status quo.
            Many Metaculus questions resolve NO. Do NOT go below 5% or above 95% unless the
            evidence is decisive (e.g. the outcome is already essentially determined).
            """
        )
    if isinstance(question, MultipleChoiceQuestion):
        return clean_indents(
            """
            Work through: time remaining; the status-quo option; base rates; evidence for each
            option; a scenario producing a surprising outcome. Leave some probability on every
            option that is not truly impossible.
            """
        )
    return clean_indents(
        """
        Work through: time remaining; the value if nothing changes; the value if the current
        trend continues; expert/market expectations; a surprising low scenario; a surprising
        high scenario. Check the UNITS carefully (e.g. "millions" vs raw numbers).
        Good forecasters set wide 10-90 ranges to account for unknown unknowns.
        """
    )


def research_prompt(question: MetaculusQuestion) -> str:
    """
    Research brief for a search-enabled model. Top bots read the resolution source
    itself, so we ask explicitly for its latest value and date.
    """
    return clean_indents(
        f"""
        You are a research assistant to a superforecaster. Search the web and write a concise,
        factual briefing for the question below. Do not give a probability or forecast.

        {question_block(question)}

        Your briefing must include, with dates and source links:
        1. THE RESOLUTION SOURCE: if the resolution criteria name a source (website, dataset,
           index, agency, official list), look it up directly and report its most recent value
           or status and the date of that value. Say clearly if you could not access it.
        2. Whether the question appears already resolved or determined, and why.
        3. The most relevant recent news (latest first) and any scheduled events before the
           resolution date (votes, releases, deadlines, meetings).
        4. Useful base rates, historical frequencies or official forecasts/projections
           (e.g. government, central bank, or consensus estimates) for this kind of outcome.
        5. Relevant prediction-market or expert expectations, if any exist.
        Keep it under 500 words. Prefer primary sources.
        """
    )


def forecaster_prompt(question: MetaculusQuestion, research: str) -> str:
    return clean_indents(
        f"""
        You are an expert superforecaster competing in a forecasting tournament scored by log score.

        {question_block(question)}

        RESEARCH (from news search; may be incomplete or partly irrelevant):
        {research or "(no research available — rely on base rates and the question text)"}

        {_type_guidance(question)}

        {answer_format(question)}
        """
    )


def critic_prompt(question: MetaculusQuestion, research: str, draft: str) -> str:
    return clean_indents(
        f"""
        You are a sharp, skeptical forecasting reviewer. Another forecaster produced the draft
        below. Your job is to find its mistakes — not to be polite.

        {question_block(question)}

        RESEARCH:
        {research or "(none)"}

        DRAFT FORECAST:
        <<<
        {draft}
        >>>

        Check specifically, and report only real problems (numbered, most important first):
        1. Misreading of the resolution criteria / fine print / dates / units / which entity counts.
        2. Errors about time remaining or what has already happened (compare with TODAY).
        3. Important facts in the research that the draft ignored or got wrong.
        4. Base-rate neglect or ignoring the status quo.
        5. Overconfidence: any probability below 5% / above 95%, or a too-narrow numeric range,
           without decisive evidence. Also underconfidence when the evidence IS decisive.
        6. Arithmetic or logic errors.

        Finish with one line: "DIRECTION: higher" / "DIRECTION: lower" / "DIRECTION: wider" /
        "DIRECTION: narrower" / "DIRECTION: keep" (or for multiple choice, which options should
        move). Do NOT give your own final forecast.
        """
    )


def revise_prompt(question: MetaculusQuestion, research: str, draft: str, critique: str) -> str:
    return clean_indents(
        f"""
        You are the forecaster. A reviewer critiqued your draft. For each point, decide whether it is
        correct (and update) or wrong (and say briefly why). Do not change your view just because
        you were challenged — only for good reasons — but take misreadings of the criteria seriously.

        {question_block(question)}

        RESEARCH:
        {research or "(none)"}

        YOUR DRAFT:
        <<<
        {draft}
        >>>

        REVIEWER'S CRITIQUE:
        <<<
        {critique}
        >>>

        Write a concise final rationale (under 300 words) that a reader could check, then your
        final answer.

        {answer_format(question)}
        """
    )


def simple_prompt(question: MetaculusQuestion, research: str) -> str:
    """Single-call fallback used when the full pipeline keeps failing on a question."""
    return forecaster_prompt(question, research)
