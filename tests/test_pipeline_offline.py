"""
End-to-end test of the whole pipeline with fake LLMs and a fake Metaculus client:
no network, no keys, no money. Covers all three tournament question types plus
the failure paths that matter (bad parse, broken chains, failed comment).
"""
import asyncio
import re
from datetime import datetime, timedelta, timezone

import pytest

import debate_bot
from config import Settings
from forecasting_tools import (
    BinaryPrediction,
    BinaryQuestion,
    GeneralLlm,
    MultipleChoiceQuestion,
    NumericQuestion,
    Percentile,
    PredictedOption,
    PredictedOptionList,
)
from state import BotState

NOW = datetime.now(timezone.utc)


# ----------------------------------------------------------------- fakes --
class FakeClient:
    def __init__(self, fail_comment=False):
        self.forecasts, self.comments = [], []
        self.fail_comment = fail_comment

    def post_binary_question_prediction(self, qid, p):
        self.forecasts.append(("binary", qid, p))

    def post_multiple_choice_question_prediction(self, qid, probs):
        self.forecasts.append(("mc", qid, probs))

    def post_numeric_question_prediction(self, qid, cdf):
        self.forecasts.append(("numeric", qid, cdf))

    def post_question_comment(self, post_id, text, is_private=True):
        assert is_private, "Comments must be private"
        if self.fail_comment:
            raise RuntimeError("comment API down")
        self.comments.append((post_id, text))


ANSWERS = {}  # question text -> final answer block the fake forecaster writes


async def fake_invoke(self, prompt):
    qtext = re.search(r"QUESTION: (.*)", prompt).group(1).strip()
    answer = ANSWERS[qtext]
    if callable(answer):
        answer = answer()
    if "skeptical forecasting reviewer" in prompt:
        return "1. The draft ignores the base rate.\nDIRECTION: lower"
    if "REVIEWER'S CRITIQUE" in prompt:
        return "Revised rationale: base rate considered. " * 20 + "\n" + answer
    return "Draft rationale. " * 10 + "\n" + answer


async def fake_structure_output(text, output_type, model=None, num_validation_samples=1, additional_instructions=None, **kw):
    if output_type is BinaryPrediction:
        m = re.findall(r"Probability:\s*([\d.]+)%", text)
        return BinaryPrediction(prediction_in_decimal=float(m[-1]) / 100)
    if output_type is PredictedOptionList:
        pairs = re.findall(r"^([A-Za-z ]+):\s*([\d.]+)%\s*$", text, re.M)
        return PredictedOptionList(predicted_options=[PredictedOption(option_name=n.strip(), probability=float(v) / 100) for n, v in pairs])
    if output_type == list[Percentile]:
        pairs = re.findall(r"Percentile (\d+):\s*([\d.]+)", text)
        return [Percentile(percentile=int(p) / 100, value=float(v)) for p, v in pairs]
    raise AssertionError(output_type)


@pytest.fixture(autouse=True)
def patch(monkeypatch):
    monkeypatch.setattr(GeneralLlm, "invoke", fake_invoke)
    monkeypatch.setattr(debate_bot, "structure_output", fake_structure_output)
    monkeypatch.setenv("RESEARCH_MODEL", "none")
    for k in ["ASKNEWS_API_KEY", "ASKNEWS_CLIENT_ID", "ASKNEWS_SECRET"]:
        monkeypatch.delenv(k, raising=False)
    ANSWERS.clear()


def make_bot(tmp_path, client, state=None, submit=True):
    return debate_bot.DebateBot(
        settings=Settings(),
        state=state or BotState(tmp_path / "state.json"),
        log_dir=tmp_path / "logs",
        submit=submit,
        metaculus_client=client,
    )


def common(i, text):
    return dict(
        question_text=text, id_of_question=i, id_of_post=1000 + i,
        page_url=f"https://www.metaculus.com/questions/{1000+i}/",
        resolution_criteria="Resolves per official source.", fine_print="", background_info="bg",
        close_time=NOW + timedelta(hours=3), scheduled_resolution_time=NOW + timedelta(days=30),
    )


def binary_q(i=1, text="Will X happen?"):
    return BinaryQuestion(**common(i, text))


def mc_q(i=2, text="Which option wins?"):
    return MultipleChoiceQuestion(**common(i, text), options=["Alpha", "Beta", "Gamma"])


def numeric_q(i=3, text="What will Y be?"):
    return NumericQuestion(
        **common(i, text), lower_bound=0, upper_bound=100,
        open_lower_bound=False, open_upper_bound=True, unit_of_measure="units", cdf_size=201,
    )


NUM_ANSWER = "Percentile 10: 20\nPercentile 20: 30\nPercentile 40: 40\nPercentile 60: 50\nPercentile 80: 60\nPercentile 90: 70"


def run(bot, qs):
    return asyncio.run(bot.forecast_questions(qs, return_exceptions=True))


# ----------------------------------------------------------------- tests --
def test_all_three_types_submit(tmp_path):
    ANSWERS.update({
        "Will X happen?": "Probability: 30%",
        "Which option wins?": "Alpha: 60%\nBeta: 40%\nGamma: 0%",
        "What will Y be?": NUM_ANSWER,
    })
    client = FakeClient()
    bot = make_bot(tmp_path, client)
    results = run(bot, [binary_q(), mc_q(), numeric_q()])
    assert all(not isinstance(r, BaseException) for r in results), results

    kinds = {f[0]: f for f in client.forecasts}
    assert kinds["binary"][2] == pytest.approx(0.30)
    mc = kinds["mc"][2]
    assert set(mc) == {"Alpha", "Beta", "Gamma"} and mc["Gamma"] >= 0.01
    assert sum(mc.values()) == pytest.approx(1.0)
    cdf = kinds["numeric"][2]
    assert len(cdf) == 201 and cdf[0] == 0 and cdf[-1] <= 0.999
    assert len(client.comments) == 3
    assert all("METHOD" in c[1] and "critique" in c[1].lower() for c in client.comments)
    logs = list((tmp_path / "logs").glob("*_ok.json"))
    assert len(logs) == 3


def test_extreme_without_consensus_is_pulled_back(tmp_path):
    answers = iter(["Probability: 1%", "Probability: 1%", "Probability: 40%"] * 3)
    ANSWERS["Will X happen?"] = lambda: next(answers)
    client = FakeClient()
    bot = make_bot(tmp_path, client)
    # Each chain = draft + revise calls consuming answers; just check the guard-rail range.
    run(bot, [binary_q()])
    p = client.forecasts[0][2]
    assert 0.02 <= p <= 0.98


def test_parser_disagreement_blocks_submission(tmp_path, monkeypatch):
    ANSWERS["Will X happen?"] = "Probability: 30%"

    async def lying_parser(text, output_type, **kw):
        return BinaryPrediction(prediction_in_decimal=0.9)  # parser slip

    monkeypatch.setattr(debate_bot, "structure_output", lying_parser)
    client = FakeClient()
    state = BotState(tmp_path / "state.json")
    bot = make_bot(tmp_path, client, state)
    results = run(bot, [binary_q()])
    assert isinstance(results[0], BaseException)
    assert client.forecasts == [] and client.comments == []
    assert state.failures(1) == 1
    assert list((tmp_path / "logs").glob("*_fail.json"))


def test_one_broken_question_does_not_affect_others(tmp_path):
    ANSWERS.update({"Will X happen?": "Probability: 30%", "Which option wins?": "garbage with no numbers"})
    client = FakeClient()
    results = run(make_bot(tmp_path, client), [binary_q(), mc_q()])
    assert not isinstance(results[0], BaseException)
    assert isinstance(results[1], BaseException)
    assert [f[0] for f in client.forecasts] == ["binary"]


def test_unit_error_is_rejected(tmp_path):
    ANSWERS["What will Y be?"] = NUM_ANSWER.replace(": ", ": 1000000")  # answered in wrong scale
    client = FakeClient()
    results = run(make_bot(tmp_path, client), [numeric_q()])
    assert isinstance(results[0], BaseException)
    assert client.forecasts == []


def test_failed_comment_is_queued_and_retried(tmp_path):
    ANSWERS["Will X happen?"] = "Probability: 30%"
    client = FakeClient(fail_comment=True)
    state = BotState(tmp_path / "state.json")
    bot = make_bot(tmp_path, client, state)
    run(bot, [binary_q()])
    assert len(client.forecasts) == 1 and "1001" in state.pending_comments
    client.fail_comment = False
    bot.retry_pending_comments()
    assert state.pending_comments == {} and len(client.comments) == 1


def test_fallback_mode_after_repeated_failures(tmp_path):
    ANSWERS["Will X happen?"] = "Probability: 30%"
    state = BotState(tmp_path / "state.json")
    state.record_failure(1)
    state.record_failure(1)
    client = FakeClient()
    run(make_bot(tmp_path, client, state), [binary_q()])
    assert len(client.forecasts) == 1
    assert "Fallback mode" in client.comments[0][1]
    assert state.failures(1) == 0  # cleared on success


def test_dry_run_submits_nothing(tmp_path):
    ANSWERS["Will X happen?"] = "Probability: 30%"
    client = FakeClient()
    results = run(make_bot(tmp_path, client, submit=False), [binary_q()])
    assert not isinstance(results[0], BaseException)
    assert client.forecasts == [] and client.comments == []


def test_run_bot_main_end_to_end(tmp_path, monkeypatch):
    """Whole entry point: fetch → forecast → summary → exit code, all offline."""
    import run_bot
    import state as state_mod

    ANSWERS.update({
        "Will X happen?": "Probability: 30%",
        "Which option wins?": "Alpha: 60%\nBeta: 40%\nGamma: 0%",
        "What will Y be?": NUM_ANSWER,
    })
    qs = [binary_q(), mc_q(), numeric_q()]
    for q in qs:
        q.tournament_slugs = ["bot-testing-area"]
    fake = FakeClient()
    fake.get_all_open_questions_from_tournament = lambda t: qs if t == "bot-testing-area" else []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(state_mod, "STATE_PATH", tmp_path / "state" / "state.json")
    monkeypatch.setattr(run_bot, "openrouter_usage", lambda: None)
    orig_init = debate_bot.DebateBot.__init__
    monkeypatch.setattr(debate_bot.DebateBot, "__init__", lambda self, **kw: orig_init(self, metaculus_client=fake, **kw))
    summary_file = tmp_path / "step_summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_file))
    monkeypatch.setattr("sys.argv", ["run_bot.py", "--mode", "test"])
    assert run_bot.main() == 0
    assert len(fake.forecasts) == 3 and len(fake.comments) == 3
    text = summary_file.read_text()
    assert text.count("✅ submitted") == 3
    assert list(tmp_path.glob("logs/*/*/summary.md"))


def test_paused_does_nothing(monkeypatch):
    import run_bot
    monkeypatch.setenv("BOT_PAUSED", "true")
    monkeypatch.setattr("sys.argv", ["run_bot.py"])
    assert run_bot.main() == 0


def test_low_credit_fails_run_so_github_alerts(tmp_path, monkeypatch):
    import run_bot

    fake = FakeClient()
    fake.get_all_open_questions_from_tournament = lambda t: []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_bot, "openrouter_usage", lambda: {"usage": 18.5, "limit_remaining": 1.5})
    orig_init = debate_bot.DebateBot.__init__
    monkeypatch.setattr(debate_bot.DebateBot, "__init__", lambda self, **kw: orig_init(self, metaculus_client=fake, **kw))
    monkeypatch.setattr("sys.argv", ["run_bot.py", "--mode", "test"])
    assert run_bot.main() == 1


def test_low_account_balance_alerts_even_if_key_limit_is_high(tmp_path, monkeypatch):
    import run_bot

    fake = FakeClient()
    fake.get_all_open_questions_from_tournament = lambda t: []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_bot, "openrouter_usage", lambda: {"usage": 10, "limit_remaining": 9.9, "account_balance": 0.05})
    orig_init = debate_bot.DebateBot.__init__
    monkeypatch.setattr(debate_bot.DebateBot, "__init__", lambda self, **kw: orig_init(self, metaculus_client=fake, **kw))
    monkeypatch.setattr("sys.argv", ["run_bot.py", "--mode", "test"])
    assert run_bot.main() == 1


def test_mc_parser_disagreement_blocks_submission(tmp_path, monkeypatch):
    ANSWERS["Which option wins?"] = "Alpha: 60%\nBeta: 40%\nGamma: 0%"

    async def lying_parser(text, output_type, **kw):
        return PredictedOptionList(predicted_options=[
            PredictedOption(option_name="Alpha", probability=0.2),
            PredictedOption(option_name="Beta", probability=0.4),
            PredictedOption(option_name="Gamma", probability=0.4),
        ])

    monkeypatch.setattr(debate_bot, "structure_output", lying_parser)
    client = FakeClient()
    results = run(make_bot(tmp_path, client), [mc_q()])
    assert isinstance(results[0], BaseException)
    assert client.forecasts == []
