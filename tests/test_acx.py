"""
Offline tests for the ACX 2027 add-on: fake LLMs, fake Metaculus, no network.
"""
import asyncio
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import debate_bot
from acx import run_acx
from acx.bot import AcxBot
from acx.config import AcxSettings
from acx.ledger import Ledger
from acx.report import Coverage, build_report, decide_notifications
from forecasting_tools import BinaryQuestion, GeneralLlm, MultipleChoiceQuestion, NumericQuestion
from state import BotState
from tests.test_pipeline_offline import NUM_ANSWER, FakeClient, fake_structure_output

NOW = datetime.now(timezone.utc)
_ORIG_INIT = AcxBot.__init__
ANSWERS: dict = {}
CALLS: list = []


async def fake_invoke(self, prompt):
    CALLS.append((self.model, prompt))
    if "繁體中文" in prompt:
        return "以過去十年的基本比率為起點，參考兩個歷史類比，最後略往下調。"
    qtext = re.search(r"QUESTION: (.*)", prompt).group(1).strip()
    answer = ANSWERS[qtext]
    if callable(answer):
        answer = answer()
    if "skeptical forecasting reviewer" in prompt:
        return "1. Base rate ignored.\nDIRECTION: lower"
    if "REVIEWER'S CRITIQUE" in prompt:
        return "Base rate 20%, analogies A and B. " * 10 + "\n" + answer
    return "Draft. " * 10 + "\n" + answer


@pytest.fixture(autouse=True)
def patch(monkeypatch, tmp_path):
    monkeypatch.setattr(GeneralLlm, "invoke", fake_invoke)
    monkeypatch.setattr(debate_bot, "structure_output", fake_structure_output)
    monkeypatch.setenv("RESEARCH_MODEL", "none")
    for k in ["ASKNEWS_API_KEY", "ASKNEWS_CLIENT_ID", "ASKNEWS_SECRET", "GITHUB_TOKEN", "ACX_SNAPSHOT_DEADLINE"]:
        monkeypatch.delenv(k, raising=False)
    ANSWERS.clear()
    CALLS.clear()


def common(i, text):
    return dict(
        question_text=text, id_of_question=i, id_of_post=1000 + i,
        page_url=f"https://www.metaculus.com/questions/{1000+i}/",
        resolution_criteria="Resolves per official source.", fine_print="", background_info="bg",
        close_time=NOW + timedelta(days=40), scheduled_resolution_time=NOW + timedelta(days=380),
        tournament_slugs=["ACX2027"],
    )


class ContestClient(FakeClient):
    """Fake Metaculus that also serves the contest's question list and tracks coverage."""

    def __init__(self, questions, **kw):
        super().__init__(**kw)
        self.questions = questions

    def get_all_open_questions_from_tournament(self, t):
        return [q for q in self.questions if t in q.tournament_slugs]

    def _mark(self, qid):
        for q in self.questions:
            if q.id_of_question == qid:
                q.already_forecasted = True

    def post_binary_question_prediction(self, qid, p):
        super().post_binary_question_prediction(qid, p)
        self._mark(qid)

    def post_multiple_choice_question_prediction(self, qid, probs):
        super().post_multiple_choice_question_prediction(qid, probs)
        self._mark(qid)

    def post_numeric_question_prediction(self, qid, cdf):
        super().post_numeric_question_prediction(qid, cdf)
        self._mark(qid)


def contest():
    ANSWERS.update({
        "Will X happen in 2027?": "Probability: 25%",
        "Which party wins?": "Alpha: 60%\nBeta: 40%\nGamma: 0%",
        "What will Y be at end of 2027?": NUM_ANSWER,
    })
    return [
        BinaryQuestion(**common(1, "Will X happen in 2027?")),
        MultipleChoiceQuestion(**common(2, "Which party wins?"), options=["Alpha", "Beta", "Gamma"]),
        NumericQuestion(**common(3, "What will Y be at end of 2027?"), lower_bound=0, upper_bound=100,
                        open_lower_bound=False, open_upper_bound=True, unit_of_measure="units", cdf_size=201),
    ]


def make_bot(tmp_path, client, **acx_kw):
    acx = AcxSettings(**acx_kw) if acx_kw else AcxSettings()
    return AcxBot(
        acx=acx, state=BotState(tmp_path / "s.json"), ledger=Ledger(tmp_path / "ledger.json"),
        log_dir=tmp_path / "logs", submit=True, metaculus_client=client,
    )


# ---------------------------------------------------------------- pipeline --
def test_multi_round_debate_and_alternating_roles(tmp_path):
    qs = contest()[:1]
    bot = make_bot(tmp_path, ContestClient(qs), n_chains=5, debate_rounds=2)
    res = asyncio.run(bot.forecast_questions(qs, return_exceptions=True))
    assert not isinstance(res[0], BaseException), res[0]
    chains = bot._traces["1"]["chains"]
    assert len(chains) == 5
    assert all(len(c["rounds"]) == 2 for c in chains)
    models = {c["forecaster_model"] for c in chains}
    assert len(models) == 2, "odd chains should swap forecaster and critic"
    # long-horizon framing reaches every forecaster/critic prompt
    task_prompts = [p for _, p in CALLS if "QUESTION:" in p]
    assert task_prompts and all("LONG-HORIZON" in p for p in task_prompts)
    assert any("calibration audit" in p for p in task_prompts)


def test_all_types_submit_and_ledger_has_chinese_summary(tmp_path):
    qs = contest()
    client = ContestClient(qs)
    bot = make_bot(tmp_path, client)
    res = asyncio.run(bot.forecast_questions(qs, return_exceptions=True))
    assert all(not isinstance(r, BaseException) for r in res), res
    assert len(client.forecasts) == 3 and len(client.comments) == 3
    led = Ledger(tmp_path / "ledger.json")
    assert set(led.questions) == {"1", "2", "3"}
    assert led.questions["1"]["forecast_text"] == "25.0%"
    assert "基本比率" in led.questions["1"]["summary_zh"]
    assert led.questions["3"]["forecast_text"].startswith("中位數")
    report = build_report(AcxSettings(), led, run_acx.coverage_of(qs))
    assert len(bot._traces["1"]["chains"]) == 4 and all(len(c["rounds"]) == 1 for c in bot._traces["1"]["chains"])
    assert "已提交 **3** 題" in report and "全部完成" in report


def test_tighter_extreme_guard(tmp_path):
    seq = iter(["Probability: 4%", "Probability: 3%", "Probability: 20%", "Probability: 2%", "Probability: 3%"] * 5)
    ANSWERS["Will X happen in 2027?"] = lambda: next(seq)
    q = BinaryQuestion(**common(1, "Will X happen in 2027?"))
    bot = make_bot(tmp_path, ContestClient([q]), n_chains=5, debate_rounds=1)
    asyncio.run(bot.forecast_questions([q], return_exceptions=True))
    assert bot._traces["1"]["aggregation"]["final"] == pytest.approx(0.07)


def test_contest_budget_cap(tmp_path):
    qs = contest()[:1]
    client = ContestClient(qs)
    bot = make_bot(tmp_path, client, max_total_cost_usd=1.0)
    bot.ledger.total_cost_usd = 5.0
    res = asyncio.run(bot.forecast_questions(qs, return_exceptions=True))
    assert "Contest budget" in str(res[0]) and not client.forecasts


# ------------------------------------------------------------- entry point --
def _run_main(tmp_path, monkeypatch, client, argv=(), env=None):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_acx, "STATE_PATH", str(tmp_path / "state" / "acx_state.json"))
    monkeypatch.setattr(run_acx, "LEDGER_PATH", str(tmp_path / "state" / "acx_ledger.json"))
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(AcxBot, "__init__", lambda self, **kw: _ORIG_INIT(self, metaculus_client=client, **kw))
    posted = []
    monkeypatch.setattr(run_acx.IssueNotifier, "post", lambda self, body: posted.append(body) or True)
    return run_acx.main(list(argv)), posted


def test_main_before_contest_opens_is_quiet(tmp_path, monkeypatch):
    code, posted = _run_main(tmp_path, monkeypatch, ContestClient([]))
    assert code == 0 and not posted


def test_main_slug_missing_close_to_deadline_alarms(tmp_path, monkeypatch):
    deadline = (NOW + timedelta(hours=20)).isoformat()
    code, _ = _run_main(tmp_path, monkeypatch, ContestClient([]), env={"ACX_SNAPSHOT_DEADLINE": deadline})
    assert code == 1


def test_main_forecasts_reports_and_notifies(tmp_path, monkeypatch):
    qs = contest()
    client = ContestClient(qs)
    deadline = (NOW + timedelta(days=10)).isoformat()
    code, posted = _run_main(tmp_path, monkeypatch, client, env={"ACX_SNAPSHOT_DEADLINE": deadline})
    assert code == 0
    assert len(client.forecasts) == 3
    assert len(posted) == 1 and "新提交了 3 題" in posted[0]
    assert "全部完成" in (tmp_path / "logs" / "acx" / "report.md").read_text()
    # second run: nothing new, no notification, no extra spend
    n_calls = len(CALLS)
    code, posted = _run_main(tmp_path, monkeypatch, client, env={"ACX_SNAPSHOT_DEADLINE": deadline})
    assert code == 0 and not posted and len(CALLS) == n_calls


def test_main_missing_question_near_deadline_fails_and_alerts(tmp_path, monkeypatch):
    qs = contest()
    ANSWERS["Which party wins?"] = "garbage with no numbers"
    client = ContestClient(qs)
    deadline = (NOW + timedelta(hours=30)).isoformat()
    code, posted = _run_main(tmp_path, monkeypatch, client, env={"ACX_SNAPSHOT_DEADLINE": deadline})
    assert code == 1
    assert any("還有 1 題沒有提交" in p for p in posted)
    assert any("最終預測清單" in p for p in posted)


def test_given_up_question_is_retried_when_urgent(tmp_path, monkeypatch):
    qs = contest()[:1]
    client = ContestClient(qs)
    st = BotState(tmp_path / "state" / "acx_state.json")
    st.attempts["1"] = 99
    st.save()
    deadline = (NOW + timedelta(hours=10)).isoformat()
    code, _ = _run_main(tmp_path, monkeypatch, client, env={"ACX_SNAPSHOT_DEADLINE": deadline})
    assert code == 0 and len(client.forecasts) == 1


def test_after_snapshot_does_not_forecast(tmp_path, monkeypatch):
    qs = contest()
    client = ContestClient(qs)
    deadline = (NOW - timedelta(hours=1)).isoformat()
    code, posted = _run_main(tmp_path, monkeypatch, client, env={"ACX_SNAPSHOT_DEADLINE": deadline})
    assert code == 0 and not client.forecasts and not posted


def test_foreign_questions_are_ignored(tmp_path, monkeypatch):
    qs = contest()
    qs[1].tournament_slugs = ["fall-futureeval-2026"]
    client = ContestClient(qs)
    client.get_all_open_questions_from_tournament = lambda t: qs  # API ignored the filter
    code, _ = _run_main(tmp_path, monkeypatch, client)
    assert code == 0 and {f[1] for f in client.forecasts} == {1, 3}


# ----------------------------------------------------------- notifications --
def test_notification_rules():
    acx = AcxSettings(snapshot_deadline=NOW + timedelta(hours=40))
    led = Ledger(Path("/nonexistent/x.json"))
    cov = Coverage([{"id": 1, "title": "t", "url": "u", "forecasted": False}])
    ev = decide_notifications(acx, led, cov, 0, NOW)
    assert ev == ["missing_alert", "final_report"]
    led.mark_sent("missing_alert")
    led.mark_sent("final_report")
    assert decide_notifications(acx, led, cov, 0, NOW) == []
    assert decide_notifications(acx, led, cov, 0, NOW + timedelta(hours=7)) == ["missing_alert"]
    far = AcxSettings(snapshot_deadline=NOW + timedelta(days=20))
    assert decide_notifications(far, Ledger(Path("/nonexistent/y.json")), cov, 2, NOW) == ["new_submissions"]


def test_deadline_must_have_timezone(monkeypatch):
    monkeypatch.setenv("ACX_SNAPSHOT_DEADLINE", "2027-01-17T23:59:00")
    with pytest.raises(ValueError):
        AcxSettings()
    monkeypatch.setenv("ACX_SNAPSHOT_DEADLINE", "2027-01-17T23:59:00-08:00")
    assert AcxSettings().snapshot_deadline == datetime(2027, 1, 18, 7, 59, tzinfo=timezone.utc)


def test_slug_candidates_first_existing_wins(tmp_path, monkeypatch):
    qs = contest()
    for q in qs:
        q.tournament_slugs = ["acx-2027"]
    client = ContestClient(qs)
    code, _ = _run_main(tmp_path, monkeypatch, client)
    assert code == 0 and len(client.forecasts) == 3
    assert "tournament/acx-2027/" in (tmp_path / "logs" / "acx" / "report.md").read_text()
