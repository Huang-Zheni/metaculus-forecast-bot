import math

import pytest

from validation import (
    ForecastValidationError,
    calibrate_binary,
    calibrate_multiple_choice,
    check_numeric_units_sane,
    regex_last_probability,
    validate_binary,
    validate_multiple_choice,
    validate_numeric_cdf,
)


# ----------------------------------------------------------------- binary --
def test_binary_median_and_no_adjustment():
    cal = calibrate_binary([0.30, 0.40, 0.35])
    assert cal.final_prob == pytest.approx(0.35)
    assert cal.notes == []


def test_binary_extreme_requires_unanimity():
    cal = calibrate_binary([0.01, 0.02, 0.20])  # median 0.02 but one chain disagrees
    assert cal.final_prob == pytest.approx(0.05)
    assert any("Extreme guard" in n for n in cal.notes)


def test_binary_extreme_allowed_when_unanimous_but_clamped():
    cal = calibrate_binary([0.01, 0.01, 0.03])
    assert cal.final_prob == pytest.approx(0.02)  # clamp floor


def test_binary_high_side():
    assert calibrate_binary([0.99, 0.97, 0.80]).final_prob == pytest.approx(0.95)
    assert calibrate_binary([0.99, 0.99, 0.99]).final_prob == pytest.approx(0.98)


@pytest.mark.parametrize("bad", [[], [float("nan")], [1.2], [-0.1]])
def test_binary_rejects_garbage(bad):
    with pytest.raises(ForecastValidationError):
        calibrate_binary(bad)


@pytest.mark.parametrize("p", [0.0, 1.0, 0.005, float("nan"), "0.5"])
def test_validate_binary_rejects(p):
    with pytest.raises(ForecastValidationError):
        validate_binary(p)


def test_regex_probability():
    assert regex_last_probability("blah Probability: 12%\n... Probability: 34.5%") == pytest.approx(0.345)
    assert regex_last_probability("no number") is None


# -------------------------------------------------------- multiple choice --
def test_mc_floor_and_renormalise():
    opts = ["A", "B", "C", "D"]
    out, notes = calibrate_multiple_choice({"A": 0.9, "B": 0.1, "C": 0.0, "D": 0.0}, opts, 0.01)
    assert set(out) == set(opts)
    assert math.isclose(sum(out.values()), 1.0, abs_tol=1e-12)
    assert min(out.values()) >= 0.01 - 1e-12
    assert notes
    validate_multiple_choice(out, opts)


def test_mc_unnormalised_input():
    out, _ = calibrate_multiple_choice({"x": 2, "y": 2}, ["x", "y"])
    assert out == pytest.approx({"x": 0.5, "y": 0.5})


def test_mc_option_mismatch():
    with pytest.raises(ForecastValidationError):
        calibrate_multiple_choice({"A": 0.5, "Option B": 0.5}, ["A", "B"])
    with pytest.raises(ForecastValidationError):
        validate_multiple_choice({"A": 1.0}, ["A", "B"])


# ---------------------------------------------------------------- numeric --
def _cdf(n=201, lo=0.0, hi=1.0):
    return [lo + (hi - lo) * i / (n - 1) for i in range(n)]


def test_numeric_cdf_ok_closed_and_open():
    validate_numeric_cdf(_cdf(), 201, False, False)
    validate_numeric_cdf(_cdf(lo=0.01, hi=0.99), 201, True, True)


def test_numeric_cdf_errors():
    with pytest.raises(ForecastValidationError):
        validate_numeric_cdf(_cdf(200), 201, False, False)  # wrong size
    flat = _cdf()
    flat[50] = flat[49]
    with pytest.raises(ForecastValidationError):
        validate_numeric_cdf(flat, 201, False, False)  # not increasing
    with pytest.raises(ForecastValidationError):
        validate_numeric_cdf(_cdf(lo=0.01, hi=0.99), 201, False, False)  # closed bounds violated
    with pytest.raises(ForecastValidationError):
        validate_numeric_cdf(_cdf(), 201, True, False)  # open lower bound needs >= 0.001


def test_units_sanity():
    check_numeric_units_sane([10, 20, 30], 0, 100)
    with pytest.raises(ForecastValidationError):
        check_numeric_units_sane([10e6, 20e6, 30e6], 0, 100)  # answered in raw units


# ------------------------------------------------------- tournament fetch --
def test_fetch_filters_foreign_questions_and_implausible_counts():
    from types import SimpleNamespace as NS

    import run_bot

    class C:
        def get_all_open_questions_from_tournament(self, t):
            if t == "spring-futureeval-2027":  # API ignored unknown filter → random site questions
                return [NS(id_of_question=i, tournament_slugs=["site-main"]) for i in range(100)]
            if t == "minibench":
                return [NS(id_of_question=1000 + i, tournament_slugs=["minibench-2026-12-07"]) for i in range(3)]
            if t == "broken":
                raise RuntimeError("404")
            return [NS(id_of_question=5, tournament_slugs=["fall-futureeval-2026"])]

    qs, errs = run_bot.fetch_questions(C(), ["fall-futureeval-2026", "spring-futureeval-2027", "minibench", "broken"])
    assert sorted(q.id_of_question for q in qs) == [5, 1000, 1001, 1002]
    assert len(errs) == 1


def test_fetch_all_pages_paginates():
    from types import SimpleNamespace as NS

    import run_bot

    class C:
        MAX_QUESTIONS_FROM_QUESTION_API_PER_REQUEST = 100

        def _grab_filtered_questions_with_offset(self, f, offset):
            assert f.allowed_tournaments == ["t"] and f.allowed_statuses == ["open"]
            pages = {0: list(range(100)), 100: list(range(100, 130))}
            qs = [NS(id_of_question=i) for i in pages.get(offset, [])]
            return qs, bool(qs)

    assert len(run_bot.fetch_all_pages(C(), "t")) == 130


def test_regex_option_probabilities():
    from validation import regex_option_probabilities

    text = "blah\nAlpha: 10%\n**Beta**: 30%\n- Gamma 2: 60%\n"
    got = regex_option_probabilities(text, ["Alpha", "Beta", "Gamma 2"])
    assert got == pytest.approx({"Alpha": 0.1, "Beta": 0.3, "Gamma 2": 0.6})
    assert regex_option_probabilities("Alpha: 10%", ["Alpha", "Beta"]) is None
