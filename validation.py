"""
Pure, unit-tested functions: calibration of aggregated forecasts and the final
"is this safe to submit?" checks. Nothing here calls an API, so it can be tested
offline (see tests/test_validation.py).

Philosophy: a forecast that fails validation is NOT submitted. The question is
retried on the next scheduled run (every ~20 minutes), so a rejected forecast
costs a little money, while a broken forecast can cost a lot of score.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from statistics import median
from typing import Sequence


class ForecastValidationError(ValueError):
    """Raised when a forecast must not be submitted."""


# ---------------------------------------------------------------- binary ----


@dataclass
class BinaryCalibration:
    raw_chain_probs: list[float]
    median_prob: float
    final_prob: float
    notes: list[str] = field(default_factory=list)


def calibrate_binary(
    chain_probs: Sequence[float],
    p_min: float = 0.02,
    p_max: float = 0.98,
    extreme_low: float = 0.05,
    extreme_high: float = 0.95,
) -> BinaryCalibration:
    """
    1. Median across independent chains (robust to one chain going off the rails).
    2. Extreme guard: a final value below `extreme_low` / above `extreme_high` is
       only kept if EVERY chain is on that extreme side; otherwise it is pulled
       back to the threshold. Unanimity of independent, critic-reviewed chains is
       our proxy for "very strong evidence".
    3. Hard clamp to [p_min, p_max] — the log score punishes a wrong 1% brutally.
    """
    probs = [float(p) for p in chain_probs]
    if not probs:
        raise ForecastValidationError("No chain probabilities to calibrate")
    for p in probs:
        if not math.isfinite(p) or not 0.0 <= p <= 1.0:
            raise ForecastValidationError(f"Chain probability out of range: {p}")

    med = float(median(probs))
    final = med
    notes: list[str] = []

    if final < extreme_low and not all(p < extreme_low for p in probs):
        notes.append(
            f"Extreme guard: median {med:.3f} < {extreme_low} but chains disagree "
            f"({', '.join(f'{p:.3f}' for p in probs)}); raised to {extreme_low}."
        )
        final = extreme_low
    elif final > extreme_high and not all(p > extreme_high for p in probs):
        notes.append(
            f"Extreme guard: median {med:.3f} > {extreme_high} but chains disagree "
            f"({', '.join(f'{p:.3f}' for p in probs)}); lowered to {extreme_high}."
        )
        final = extreme_high

    clamped = min(p_max, max(p_min, final))
    if clamped != final:
        notes.append(f"Clamped {final:.3f} to [{p_min}, {p_max}] → {clamped:.3f}.")
    return BinaryCalibration(probs, med, clamped, notes)


def validate_binary(p: float) -> None:
    if not isinstance(p, (int, float)) or not math.isfinite(p):
        raise ForecastValidationError(f"Binary forecast is not a finite number: {p!r}")
    # Metaculus accepts 0.001–0.999; we never go near those edges.
    if not 0.01 <= p <= 0.99:
        raise ForecastValidationError(f"Binary forecast outside [0.01, 0.99]: {p}")


_PROB_RE = re.compile(r"Probability:\s*([0-9]+(?:\.[0-9]+)?)\s*%", re.IGNORECASE)


def regex_last_probability(text: str) -> float | None:
    """Cheap, LLM-free parse of 'Probability: NN%' (used only for logging drafts)."""
    matches = _PROB_RE.findall(text or "")
    if not matches:
        return None
    val = float(matches[-1]) / 100
    return val if 0 <= val <= 1 else None


# ------------------------------------------------------- multiple choice ----


def regex_option_probabilities(text: str, options: Sequence[str]) -> dict[str, float] | None:
    """
    Read the final "<option>: NN%" lines. Returns normalised probabilities, or None if
    any option's line can't be found (then the cross-check is simply skipped).
    """
    out: dict[str, float] = {}
    for o in options:
        pat = re.compile(r"^[\s*\-•]*" + re.escape(o) + r"\**\s*:\s*\**\s*([0-9]+(?:\.[0-9]+)?)\s*%", re.I | re.M)
        found = pat.findall(text or "")
        if not found:
            return None
        out[o] = float(found[-1])
    total = sum(out.values())
    if total <= 0:
        return None
    return {o: v / total for o, v in out.items()}


def calibrate_multiple_choice(
    probs: dict[str, float], options: Sequence[str], min_option: float = 0.01
) -> tuple[dict[str, float], list[str]]:
    """Floor every option at `min_option`, renormalise to sum to exactly 1."""
    notes: list[str] = []
    missing = [o for o in options if o not in probs]
    extra = [o for o in probs if o not in options]
    if missing or extra:
        raise ForecastValidationError(
            f"Option mismatch. Missing: {missing}. Unexpected: {extra}."
        )
    if min_option * len(options) >= 1:
        raise ForecastValidationError("min_option too large for number of options")

    vals = {o: float(probs[o]) for o in options}
    for o, v in vals.items():
        if not math.isfinite(v) or v < 0:
            raise ForecastValidationError(f"Bad probability for {o!r}: {v}")
    total = sum(vals.values())
    if total <= 0:
        raise ForecastValidationError("All option probabilities are zero")
    vals = {o: v / total for o, v in vals.items()}

    # Iteratively floor: fix floored options, rescale the rest.
    floored: set[str] = set()
    for _ in range(len(options)):
        free = [o for o in options if o not in floored]
        free_mass = 1 - min_option * len(floored)
        s = sum(vals[o] for o in free)
        vals.update({o: vals[o] / s * free_mass for o in free})
        newly = {o for o in free if vals[o] < min_option}
        if not newly:
            break
        for o in newly:
            vals[o] = min_option
        floored |= newly
    if floored:
        notes.append(f"Raised {len(floored)} option(s) to the {min_option:.0%} floor.")

    # Fix floating-point drift so the sum is exactly 1.
    drift = 1 - sum(vals.values())
    biggest = max(vals, key=lambda o: vals[o])
    vals[biggest] += drift
    return vals, notes


def validate_multiple_choice(probs: dict[str, float], options: Sequence[str]) -> None:
    if len(probs) != len(options) or set(probs) != set(options):
        raise ForecastValidationError(
            f"MC options {list(probs)} do not match question options {list(options)}"
        )
    for o, v in probs.items():
        if not math.isfinite(v) or not 0.001 <= v <= 0.999:
            raise ForecastValidationError(f"MC probability for {o!r} invalid: {v}")
    if abs(sum(probs.values()) - 1) > 1e-6:
        raise ForecastValidationError(f"MC probabilities sum to {sum(probs.values())}")


# --------------------------------------------------------------- numeric ----


def validate_numeric_cdf(
    cdf: Sequence[float],
    expected_size: int,
    open_lower_bound: bool,
    open_upper_bound: bool,
) -> None:
    """Checks mirroring Metaculus's API constraints for continuous CDFs."""
    if len(cdf) != expected_size:
        raise ForecastValidationError(
            f"CDF has {len(cdf)} points, question expects {expected_size}"
        )
    for i, v in enumerate(cdf):
        if not math.isfinite(v) or not 0.0 <= v <= 1.0:
            raise ForecastValidationError(f"CDF[{i}] = {v} is not in [0, 1]")
    for i in range(len(cdf) - 1):
        if cdf[i + 1] - cdf[i] < 5e-05 - 1e-12:
            raise ForecastValidationError(
                f"CDF not increasing by >= 5e-05 between index {i} and {i + 1}"
            )
    if open_lower_bound:
        if cdf[0] < 0.001 - 1e-9:
            raise ForecastValidationError(f"Open lower bound needs cdf[0] >= 0.001, got {cdf[0]}")
    elif abs(cdf[0]) > 1e-9:
        raise ForecastValidationError(f"Closed lower bound needs cdf[0] == 0, got {cdf[0]}")
    if open_upper_bound:
        if cdf[-1] > 0.999 + 1e-9:
            raise ForecastValidationError(f"Open upper bound needs cdf[-1] <= 0.999, got {cdf[-1]}")
    elif abs(cdf[-1] - 1) > 1e-9:
        raise ForecastValidationError(f"Closed upper bound needs cdf[-1] == 1, got {cdf[-1]}")


def check_numeric_units_sane(
    percentile_values: Sequence[float], lower_bound: float, upper_bound: float
) -> None:
    """
    Classic bug: the model answers in raw units while the question uses
    'millions' (or vice-versa) → the whole distribution sits far outside the
    question range. If the median declared value is more than 2 ranges outside
    the bounds, refuse to submit.
    """
    if not percentile_values:
        raise ForecastValidationError("No percentile values")
    rng = upper_bound - lower_bound
    med = float(median(percentile_values))
    if med < lower_bound - 2 * rng or med > upper_bound + 2 * rng:
        raise ForecastValidationError(
            f"Median {med} is far outside question range [{lower_bound}, {upper_bound}] "
            "— probable unit/scale error."
        )
