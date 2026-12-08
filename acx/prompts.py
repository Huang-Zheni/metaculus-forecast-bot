"""
Long-horizon prompts for the ACX contest. Questions resolve around the end of
2027 but the forecast is FROZEN at a snapshot in January, so the forecaster must
lean on base rates and historical analogies and discount short-term news.

Reuses the shared question_block / answer_format so question formatting and the
parseable answer lines stay identical to the main bot.
"""
from __future__ import annotations

from forecasting_tools import (
    BinaryQuestion,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    clean_indents,
)

from prompts import answer_format, question_block


def _horizon(question: MetaculusQuestion, snapshot_text: str) -> str:
    res = question.scheduled_resolution_time
    res_txt = res.strftime("%Y-%m-%d") if res else "around the end of 2027"
    return clean_indents(
        f"""
        THIS IS A LONG-HORIZON QUESTION. Your forecast is frozen at the contest snapshot
        ({snapshot_text}) and is scored against what happens by {res_txt} — roughly a year away.
        You will NOT get to update it, so forecast for the whole year, not for the next few weeks.
        """
    )


METHOD = clean_indents(
    """
    Method — do every step, briefly but concretely:
    1. REFERENCE CLASS & BASE RATE. Name 1-3 reference classes. Give the historical frequency
       of YES (or the historical distribution of the quantity) over comparable ~1-year windows,
       with actual numbers. Start from this outside view.
    2. HISTORICAL ANALOGIES. At least two concrete past cases that resemble this one, and how
       they turned out over the following year.
    3. STATUS QUO OVER 12 MONTHS. What happens if current trends simply continue, and how
       often the status quo has survived a full year in situations like this.
    4. INSIDE-VIEW ADJUSTMENT. Only now adjust for the specifics. News from the last few weeks
       should move you only modestly unless it changes structural facts (a law passed, a
       person left office, an official schedule fixed). Headlines decay; a year holds many
       surprises in both directions.
    5. UNCERTAINTY. Unless the outcome is structurally locked in, stay well away from 3%/97%.
       For numeric/date questions, the 10-90% range must cover the year-to-year variation seen
       historically, plus room for regime change.
    """
)


def _type_note(question: MetaculusQuestion) -> str:
    if isinstance(question, BinaryQuestion):
        return "Remember many Metaculus questions resolve NO, and 'something dramatic within a year' is usually overestimated."
    if isinstance(question, MultipleChoiceQuestion):
        return "Leave real probability on every option that is not truly impossible within a year."
    return "Check the UNITS carefully. Wide ranges beat confident wrong ranges under log scoring."


def research_prompt(question: MetaculusQuestion) -> str:
    return clean_indents(
        f"""
        You are a research assistant to a superforecaster working on a question that resolves
        about a year from now. Search the web and write a factual briefing. Do not give a
        probability or forecast.

        {question_block(question)}

        Your briefing must include, with dates and source links:
        1. THE RESOLUTION SOURCE: look it up directly; report its most recent value or status
           and the date of that value. Say clearly if you could not access it.
        2. HISTORICAL DATA AND BASE RATES (most important): how often this kind of event happened
           per year in the past, or the past 5-10 years of the relevant series (year-end values,
           year-over-year changes). Numbers, not adjectives.
        3. HISTORICAL ANALOGIES: comparable past situations and how they played out over a year.
        4. Scheduled events before resolution (elections, votes, releases, deadlines, summits).
        5. Expert, official or prediction-market expectations for the coming year, if any.
        6. The current situation and the most important recent news (keep this part short).
        Keep it under 700 words. Prefer primary sources.
        """
    )


def forecaster_prompt(question: MetaculusQuestion, research: str, snapshot_text: str) -> str:
    return clean_indents(
        f"""
        You are an expert superforecaster in a year-long forecasting contest scored by log score.

        {_horizon(question, snapshot_text)}

        {question_block(question)}

        RESEARCH (may be incomplete or partly irrelevant):
        {research or "(no research available — rely on base rates and the question text)"}

        {METHOD}
        {_type_note(question)}

        {answer_format(question)}
        """
    )


_CRITIC_FOCUS = {
    1: clean_indents(
        """
        Round 1 focus — substance:
        1. Misreading of the resolution criteria / fine print / dates / units / which entity counts.
        2. Errors about what has already happened (compare with TODAY) or time remaining.
        3. Missing or wrong base rate; reference class too narrow or cherry-picked.
        4. Anchoring on recent news that is unlikely to matter over a full year.
        5. Important facts in the research the draft ignored or got wrong; arithmetic/logic errors.
        """
    ),
    2: clean_indents(
        """
        Round 2 focus — calibration audit:
        1. If this forecaster made 100 forecasts like this one, would the stated probability /
           range be right that often? Name the specific way it is over- or under-confident.
        2. Tails: is any probability below 7% / above 93%, or any 10-90% range, justified by
           structural facts rather than by a story?
        3. Is there an unconsidered path to the opposite outcome within a year (shock, election,
           court ruling, leadership change, rule change by the resolution source)?
        4. Remaining disagreement with the base rate — is it justified?
        """
    ),
}


def critic_prompt(question: MetaculusQuestion, research: str, draft: str, round_no: int, snapshot_text: str) -> str:
    focus = _CRITIC_FOCUS.get(round_no, _CRITIC_FOCUS[2])
    return clean_indents(
        f"""
        You are a sharp, skeptical forecasting reviewer for a long-horizon question. Another
        forecaster produced the forecast below. Find its mistakes — do not be polite.

        {_horizon(question, snapshot_text)}

        {question_block(question)}

        RESEARCH:
        {research or "(none)"}

        CURRENT FORECAST:
        <<<
        {draft}
        >>>

        {focus}
        Report only real problems, numbered, most important first.
        Finish with one line: "DIRECTION: higher" / "DIRECTION: lower" / "DIRECTION: wider" /
        "DIRECTION: narrower" / "DIRECTION: keep" (or for multiple choice, which options should
        move). Do NOT give your own final forecast.
        """
    )


def revise_prompt(
    question: MetaculusQuestion, research: str, draft: str, critique: str, round_no: int, snapshot_text: str
) -> str:
    return clean_indents(
        f"""
        You are the forecaster (revision round {round_no}). A reviewer critiqued your forecast. For
        each point, decide whether it is correct (and update) or wrong (and say briefly why). Do not
        change your view just because you were challenged — only for good reasons — but take
        misreadings of the criteria and base-rate neglect seriously.

        {_horizon(question, snapshot_text)}

        {question_block(question)}

        RESEARCH:
        {research or "(none)"}

        YOUR CURRENT FORECAST:
        <<<
        {draft}
        >>>

        REVIEWER'S CRITIQUE:
        <<<
        {critique}
        >>>

        Write a concise final rationale (under 350 words) that a reader could check. It must state
        the base rate you used and the historical analogies, then how and why you adjusted.
        Then give your final answer.

        {answer_format(question)}
        """
    )


def summary_zh_prompt(question_text: str, forecast_text: str, rationale: str) -> str:
    return clean_indents(
        f"""
        用繁體中文（台灣用語）把下面這個預測的理由整理成 3 到 5 句的摘要，給不懂英文的讀者看。
        必須包含：用了什麼基本比率、參考了哪些歷史類比、最後為什麼是這個數字。
        不要加入原文沒有的內容，不要加標題或條列，只輸出摘要本身。

        題目：{question_text}
        最終預測：{forecast_text}

        理由原文：
        <<<
        {rationale}
        >>>
        """
    )
