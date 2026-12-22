"""
Offline tests for market_pulse/: real 26Q4 group structure (fixture), synthetic
market data, fake LLM and fake Metaculus API. No network, no cost.
"""
from __future__ import annotations

import asyncio
import json
import zlib
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from market_pulse import cdf as mcdf
from market_pulse.calendar import parse_period, prev_trading_day, trading_days_between
from market_pulse.config import MPSettings
from market_pulse.data import MarketData, Series
from market_pulse.models import spread_model, vixmax_model, level_model
from market_pulse.runner import Runner
from market_pulse.scheduler import is_forecastable
from market_pulse.spec import build_spec
from validation import validate_numeric_cdf

FIX = json.loads((Path(__file__).parent / "fixtures" / "market_pulse_26q4.json").read_text())["results"]
NOW = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)  # Thursday


def _post(pid):
    return next(p for p in FIX if p["id"] == pid)


def _q(post, qid):
    return next(q for q in post["group_of_questions"]["questions"] if q["id"] == qid)


def _days(end: date, n: int) -> list[date]:
    out, d = [], end
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d -= timedelta(days=1)
    return out[::-1]


class FakeMD(MarketData):
    """Synthetic series: iid normal returns with known daily vol, ending at `end`."""

    def __init__(self, end=date(2026, 12, 2), vol=0.01, as_of=None):
        super().__init__(as_of)
        self.end, self.vol = end, vol

    def _series(self, name, kind):
        rng = np.random.default_rng(zlib.crc32(name.encode()))
        ds = _days(self.end, 2600)
        if kind == "price":
            r = rng.normal(0, self.vol, len(ds))
            p = 100 * np.exp(np.cumsum(r))
            return Series(name, ds, p, p * 1.005, p)
        if kind == "level":
            x = np.empty(len(ds)); x[0] = 4.0
            for i in range(1, len(ds)):  # mean-reverting around 4.0 (inside both question ranges)
                x[i] = x[i - 1] + 0.02 * (4.0 - x[i - 1]) + rng.normal(0, 0.04)
            return Series(name, ds, x)
        lv = np.empty(len(ds)); lv[0] = np.log(18)
        for i in range(1, len(ds)):
            lv[i] = lv[i - 1] + 0.05 * (np.log(18) - lv[i - 1]) + rng.normal(0, 0.07)
        return Series(name, ds, np.exp(lv), np.exp(lv) * 1.06)

    def yahoo(self, ticker, years=10):
        s = self._cache.setdefault(f"y:{ticker}", self._series(ticker, "price"))
        return s.truncate(self.as_of) if self.as_of else s

    def fred(self, sid):
        s = self._cache.setdefault(f"f:{sid}", self._series(sid, "level"))
        return s.truncate(self.as_of) if self.as_of else s

    def vix(self):
        s = self._cache.setdefault("vix", self._series("VIX", "vix"))
        return s.truncate(self.as_of) if self.as_of else s

    def implied_vol(self, index):
        return None


class FakeLLM:
    def __init__(self):
        self.calls = 0

    async def forecast(self, post, subs, today):
        self.calls += 1
        out = {}
        for q in subs:
            if q.get("type") == "binary":
                out[q["id"]] = {"p_yes": 0.3}
                continue
            lo, hi = q["scaling"]["range_min"], q["scaling"]["range_max"]
            mid, w = (lo + hi) / 2, (hi - lo)
            out[q["id"]] = {0.05: mid - 0.3 * w, 0.25: mid - 0.1 * w, 0.5: mid, 0.75: mid + 0.1 * w, 0.95: mid + 0.3 * w}
        return out, "fake reasoning", 0.01

    async def earnings_dates(self, tickers, today):
        return {"NVDA": [date(2026, 12, 10)]}, 0.0


class FakeAPI:
    def __init__(self):
        self.posts, self.comments = [], []

    def post_forecasts(self, fc):
        self.posts.append(fc)

    def post_private_comment(self, pid, text):
        self.comments.append((pid, text))


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("MP_STATE_PATH", str(tmp_path / "mp.json"))
    monkeypatch.setenv("MP_N_SIMS", "6000")
    monkeypatch.setenv("MP_WIDTH_SPREAD", "1.0")  # model-theory tests use the raw width
    return MPSettings()


# ------------------------------------------------------------------ basics --
def test_parse_period_labels():
    ref = datetime(2026, 11, 30, tzinfo=timezone.utc)
    assert parse_period("Dec 7 - Dec 18", ref) == (date(2026, 12, 7), date(2026, 12, 18))
    assert parse_period("Nov 9-20 (wider range)", datetime(2026, 11, 2, tzinfo=timezone.utc)) == (date(2026, 11, 9), date(2026, 11, 20))
    assert parse_period("Dec 21 - Jan 1", datetime(2026, 12, 14, tzinfo=timezone.utc)) == (date(2026, 12, 21), date(2027, 1, 1))
    assert parse_period("Revenue", ref) is None
    assert prev_trading_day(date(2026, 12, 7)) == date(2026, 12, 4)
    assert trading_days_between(date(2026, 12, 4), date(2026, 12, 18)) == 10


def test_spec_classification():
    kinds = {p["id"]: build_spec(p) for p in FIX}
    assert kinds[46007].kind == "spread" and kinds[46007].tickers == ("CL=F", "ES=F") and kinds[46007].price_field == "close"
    assert kinds[46012].kind == "spread" and kinds[46012].tickers == ("NVDA", "AAPL") and kinds[46012].price_field == "adjclose"
    assert kinds[46014].kind == "level" and kinds[46014].fred_series == "DGS10"
    assert kinds[46010].kind == "level" and kinds[46010].fred_series == "BAMLH0A0HYM2"
    assert kinds[46015].kind == "vixmax"
    assert kinds[46016].kind == "other"


@pytest.mark.parametrize("size", [201, 19, 42, 302])
def test_cdf_meets_api_rules(size):
    q = {"scaling": {"range_min": 0, "range_max": 10, "inbound_outcome_count": size - 1},
         "open_lower_bound": True, "open_upper_bound": True}
    g = mcdf.Grid.from_question(q)
    spiky = mcdf.kde_cdf(np.full(5000, 5.0) + np.random.default_rng(0).normal(0, 1e-4, 5000), g.points())
    out = mcdf.to_metaculus_cdf(spiky, g)  # very concentrated → must be capped, still valid
    validate_numeric_cdf(out, size, True, True)
    assert max(np.diff(out)) <= mcdf.max_pmf(size, 1.0) + 1e-9


def test_closed_bounds():
    q = {"scaling": {"range_min": 0, "range_max": 1, "inbound_outcome_count": 200},
         "open_lower_bound": False, "open_upper_bound": False}
    g = mcdf.Grid.from_question(q)
    out = mcdf.to_metaculus_cdf(mcdf.kde_cdf(np.random.default_rng(1).uniform(-0.5, 1.5, 4000), g.points()), g)
    assert out[0] == 0.0 and out[-1] == 1.0


# ------------------------------------------------------------------ models --
def test_spread_width_matches_theory(cfg):
    p = _post(46007)
    spec = build_spec(p)
    out = spread_model(FakeMD(vol=0.01), spec, spec.subs[46204], cfg)
    # 10 trading days, two independent 1%/day assets → sd ≈ 100·0.01·√20 ≈ 4.47 pp
    sd = np.std(out.samples)
    assert 3.6 < sd < 5.6, sd
    assert abs(np.median(out.samples)) < 0.6
    assert out.info["sim_days"] == 10


def test_spread_locks_in_realised_move(cfg):
    """Data through Dec 9 (inside the period): realised part is fixed, fewer days simulated."""
    p = _post(46007)
    spec = build_spec(p)
    md = FakeMD(end=date(2026, 12, 9))
    out = spread_model(md, spec, spec.subs[46204], cfg)
    assert out.info["sim_days"] == 7
    assert out.info["realised_pp"] != 0


def test_earnings_jump_widens(cfg):
    p = _post(46012)
    spec = build_spec(p)
    none = np.std(spread_model(FakeMD(), spec, spec.subs[46228], cfg, earnings={"NVDA": [], "AAPL": []}).samples)
    unknown = np.std(spread_model(FakeMD(), spec, spec.subs[46228], cfg).samples)
    known = np.std(spread_model(FakeMD(), spec, spec.subs[46228], cfg,
                                earnings={"NVDA": [date(2026, 12, 10)], "AAPL": []}).samples)
    assert none < unknown < known


def test_level_and_vixmax(cfg):
    lv = level_model(FakeMD(), build_spec(_post(46014)), build_spec(_post(46014)).subs[46240], cfg)
    assert 0 < np.std(lv.samples) < 1.0
    vs = build_spec(_post(46015))
    vx = vixmax_model(FakeMD(), vs, vs.subs[46246], cfg)
    assert np.all(vx.samples > 0) and vx.weights is not None


# ------------------------------------------------------------------ runner --
def test_spot_time_respected(cfg):
    hy = _q(_post(46010), 47055)  # spot 12-04 13:00, close 12-07 04:00
    assert is_forecastable(hy, datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc), cfg)
    assert not is_forecastable(hy, datetime(2026, 12, 4, 13, 30, tzinfo=timezone.utc), cfg)


def test_dry_run_end_to_end(cfg, tmp_path):
    llm = FakeLLM()
    r = Runner(cfg, None, submit=False, now=NOW, md=FakeMD(), llm=llm, log_root=tmp_path / "logs")
    res = r.run(FIX)
    by = {x.qid: x for x in res}
    # open market sub-questions + both NVIDIA guidance sub-questions; nothing resolved/upcoming
    assert {46204, 46228, 46240, 47055, 46246, 46248, 46249} <= set(by)
    assert not {46203, 46205, 46226, 46239, 46245} & set(by)
    assert all(by[q].status == "dry_run" for q in (46204, 46228, 46240, 47055, 46246, 46248, 46249)), r.summary()
    assert llm.calls == 1  # ONE call for the whole NVIDIA group
    assert (r.log_dir / "summary.md").exists()


def test_submit_batches_and_update_policy(cfg, tmp_path):
    api = FakeAPI()
    r1 = Runner(cfg, api, submit=True, now=NOW, md=FakeMD(), llm=FakeLLM(), log_root=tmp_path)
    r1.run(FIX)
    # one POST per group, each containing all its open sub-questions
    sizes = sorted(len(p) for p in api.posts)
    assert sizes == [1, 1, 1, 1, 1, 2]
    assert len(api.comments) == 6
    # same inputs one hour later → nothing resubmitted
    api2 = FakeAPI()
    r2 = Runner(cfg, api2, submit=True, now=NOW + timedelta(hours=1), md=FakeMD(), llm=FakeLLM(), log_root=tmp_path)
    r2.run(FIX)
    assert api2.posts == []
    # Sunday evening, new data (Friday close), inside the final window → market groups resubmit
    api3 = FakeAPI()
    sun = datetime(2026, 12, 6, 23, 30, tzinfo=timezone.utc)
    r3 = Runner(cfg, api3, submit=True, now=sun, md=FakeMD(end=date(2026, 12, 4)), llm=FakeLLM(), log_root=tmp_path)
    res3 = r3.run(FIX)
    sub = {x.qid for x in res3 if x.status == "submitted"}
    assert {46204, 46228, 46240, 46246} <= sub
    assert 47055 not in sub  # its spot time (Fri 13:00 UTC) has passed


def test_backtest_runs(cfg):
    from market_pulse.backtest import backtest
    rows, report = backtest(FIX, cfg, md_full=FakeMD(end=date(2026, 12, 4)))
    scored = [r for r in rows if "score" in r]
    assert {r["qid"] for r in scored} >= {46203, 46239, 46245}
    assert "mean score vs uniform" in report


def test_spec_reads_subquestion_level_criteria():
    """Authenticated API: group-level RC empty, repeated on each sub-question."""
    import copy
    p = copy.deepcopy(_post(46012))
    g = p["group_of_questions"]
    for q in g["questions"]:
        q["resolution_criteria"], q["fine_print"] = g["resolution_criteria"], g["fine_print"]
    g["resolution_criteria"] = g["fine_print"] = ""
    spec = build_spec(p)
    assert spec.kind == "spread" and spec.tickers == ("NVDA", "AAPL") and spec.price_field == "adjclose"


@pytest.mark.parametrize("pid,kind,tickers,fld,fred", [
    (46007, "spread", ("CL=F", "ES=F"), "close", None),
    (46012, "spread", ("NVDA", "AAPL"), "adjclose", None),
    (46014, "level", (), "close", "DGS10"),
    (46010, "level", (), "close", "BAMLH0A0HYM2"),
    (46015, "vixmax", ("^VIX",), "close", None),
    (46016, "other", (), "close", None),
])
def test_spec_from_title_only(pid, kind, tickers, fld, fred):
    """Bot-account API view: no resolution criteria anywhere → classify from the title."""
    import copy
    p = copy.deepcopy(_post(pid))
    p["group_of_questions"]["resolution_criteria"] = p["group_of_questions"]["fine_print"] = ""
    s = build_spec(p)
    assert (s.kind, s.tickers, s.price_field, s.fred_series) == (kind, tickers, fld, fred)


def test_active_tournament_fallback(monkeypatch):
    """Tournament list unreachable → naming-pattern guesses for this and next quarter."""
    from market_pulse.api import MetaculusAPI

    api = MetaculusAPI(token="x")
    monkeypatch.setattr(api, "_req", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline")))
    assert api.active_tournaments(datetime(2026, 12, 8, tzinfo=timezone.utc)) == ["market-pulse-26q4", "market-pulse-27q1"]


def test_cp_rebuild_and_blend_scores():
    from market_pulse.backtest import cp_cdf
    q = _q(_post(46007), 46203)
    g = mcdf.Grid.from_question(q)
    c = cp_cdf([0.363, 0.481, 0.599], g)
    validate_numeric_cdf(c, g.size, True, True)
    # median of the rebuilt CP sits where the quartile says (−25 + 0.481·50 ≈ −0.95)
    assert abs(mcdf.cdf_quantiles(c, g, (0.5,))[0] - (-0.95)) < 0.3
    assert cp_cdf([0.0, 0.0, 0.279], g) is not None  # degenerate quartiles at a bound


def test_cp_blend_only_for_spreads(cfg):
    from market_pulse.runner import model_cdf
    import copy
    spec = build_spec(_post(46007))
    q = copy.deepcopy(_q(_post(46007), 46204))
    g = mcdf.Grid.from_question(q)
    shifted = mcdf.to_metaculus_cdf(mcdf.kde_cdf(np.random.default_rng(3).normal(15, 1, 4000), g.points()), g)
    pure, _, sig0 = model_cdf(FakeMD(), spec, q, cfg, {})
    q["aggregations"] = {"recency_weighted": {"latest": {"forecast_values": shifted}}}
    mixed, info, sig1 = model_cdf(FakeMD(), spec, q, cfg, {})
    assert info["cp_blend"] == 0.3 and sig1 != sig0  # new CP → counts as changed input
    assert mcdf.cdf_quantiles(mixed, g, (0.5,))[0] > mcdf.cdf_quantiles(pure, g, (0.5,))[0]
    lspec = build_spec(_post(46014))
    lq = copy.deepcopy(_q(_post(46014), 46240))
    lq["aggregations"] = q["aggregations"]
    _, linfo, _ = model_cdf(FakeMD(), lspec, lq, cfg, {})
    assert "cp_blend" not in linfo


def test_binary_group_and_unsupported_types(cfg, tmp_path):
    """S&P 500 additions (YES/NO group, seen in 4 of 7 quarters) + a multiple-choice sub-question."""
    import copy
    post = {"id": 90001, "title": "Will the following companies be added to the S&P 500 before April 1, 2027?",
            "group_of_questions": {"questions": [
                {"id": 90011, "label": "Company A", "type": "binary", "status": "open",
                 "open_time": "2026-11-30T00:00:00Z", "scheduled_close_time": "2027-03-01T00:00:00Z"},
                {"id": 90012, "label": "Company B", "type": "binary", "status": "open",
                 "open_time": "2026-11-30T00:00:00Z", "scheduled_close_time": "2027-03-01T00:00:00Z"},
                {"id": 90013, "label": "Which one", "type": "multiple_choice", "status": "open",
                 "open_time": "2026-11-30T00:00:00Z", "scheduled_close_time": "2027-03-01T00:00:00Z"},
            ]}}
    api, llm = FakeAPI(), FakeLLM()
    r = Runner(cfg, api, submit=True, now=NOW, md=FakeMD(), llm=llm, log_root=tmp_path)
    res = {x.qid: x for x in r.run([post])}
    assert res[90011].status == res[90012].status == "submitted"
    assert res[90013].status == "skipped" and "unsupported" in res[90013].reason
    assert llm.calls == 1 and len(api.posts) == 1
    assert sorted(api.posts[0], key=lambda f: f["question"]) == [
        {"question": 90011, "probability_yes": 0.3}, {"question": 90012, "probability_yes": 0.3}]


def test_parse_binary_and_numeric_mixed():
    from market_pulse.llm_group import average_percentiles, parse_percentiles
    txt = 'reasoning... {"1": {"p_yes": 0.2}, "2": {"0.1": 1.0, "0.5": 2.0, "0.9": 3.0}}'
    got = parse_percentiles(txt, [1, 2])
    assert got[1] == {"p_yes": 0.2} and got[2][0.5] == 2.0
    avg = average_percentiles([{"p_yes": 0.1}, {"p_yes": 0.9}])
    assert abs(avg["p_yes"] - 0.5) < 1e-9


@pytest.mark.parametrize("aggs", [
    None, {}, {"recency_weighted": None}, {"recency_weighted": {"latest": None}},
    {"recency_weighted": {"latest": {"forecast_values": None}}},
])
def test_unrevealed_cp_does_not_break_the_model(cfg, aggs):
    """2026-12-14 live: aggregations present but null before CP reveal → model must still run."""
    import copy
    from market_pulse.runner import model_cdf
    spec = build_spec(_post(46007))
    q = copy.deepcopy(_q(_post(46007), 46204))
    q["aggregations"] = aggs
    cdf, info, _ = model_cdf(FakeMD(), spec, q, cfg, {})
    assert "cp_blend" not in info and len(cdf) == 201


def test_fred_falls_back_to_cache(tmp_path, monkeypatch):
    """FRED 403 (seen 2026-12-19..21 on GitHub runners) → use the last good copy."""
    from market_pulse import data as mdata

    monkeypatch.setattr(mdata, "FRED_CACHE_DIR", tmp_path)
    today = date.today()
    rows = "\n".join(f"{(today - timedelta(days=i)).isoformat()},{4 + i / 100:.2f}" for i in range(200, 0, -1))
    calls = {"n": 0}

    class R:
        status_code = 200
        text = "DATE,DGS10\n" + rows

    def fake_get(url, params=None, tries=3, timeout=20):
        calls["n"] += 1
        if calls["n"] == 1:
            return R()
        raise mdata.DataError("HTTP 403")

    monkeypatch.setattr(mdata, "_get", fake_get)
    first = mdata.MarketData().fred("DGS10")       # downloads and caches
    second = mdata.MarketData().fred("DGS10")      # FRED fails → cached copy
    assert len(second.dates) == len(first.dates) == 200
    (tmp_path / "fred_DGS10.csv").write_text("DATE,DGS10\n2020-01-02,1.0\n" * 1)
    with pytest.raises(mdata.DataError):            # stale cache is not used
        mdata.MarketData().fred("DGS10")
