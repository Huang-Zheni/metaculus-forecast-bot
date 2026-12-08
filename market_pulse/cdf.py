"""
Distribution → Metaculus `continuous_cdf`.

The grid is range_min + i·(range_max−range_min)/(cdf_size−1), cdf_size =
inbound_outcome_count + 1 (201 for numeric; e.g. 19 for a 0.1-step discrete
question). The same evaluation works for "discrete" questions because their
range is padded by half a step, so each grid interval contains one outcome.

Standardisation follows the Metaculus API rules (same algorithm as
forecasting_tools' NumericDistribution._standardize_cdf): ≥0.1% outside open
bounds, a 1% uniform floor, every bin ≥ the minimum increase, and no bin above
the max-PMF cap (0.2·200/outcomes).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from validation import validate_numeric_cdf


@dataclass
class Grid:
    lo: float
    hi: float
    size: int
    open_lower: bool
    open_upper: bool
    zero_point: float | None = None

    @classmethod
    def from_question(cls, q: dict) -> "Grid":
        sc = q["scaling"]
        n = int(sc.get("inbound_outcome_count") or 200) + 1
        return cls(float(sc["range_min"]), float(sc["range_max"]), n,
                   bool(q.get("open_lower_bound")), bool(q.get("open_upper_bound")), sc.get("zero_point"))

    def points(self) -> np.ndarray:
        if self.zero_point is not None:  # log-scaled question
            zp = float(self.zero_point)
            deriv = (self.hi - zp) / (self.lo - zp)
            u = np.linspace(0, 1, self.size)
            return zp + (self.lo - zp) * deriv ** u
        return np.linspace(self.lo, self.hi, self.size)


# --- normal CDF without scipy (Abramowitz–Stegun 7.1.26, |err| < 1.5e-7) -----
def _ndtr(x: np.ndarray) -> np.ndarray:
    z = np.abs(x) / math.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * z)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    erf = 1.0 - poly * np.exp(-z * z)
    return 0.5 * (1.0 + np.sign(x) * erf)


def kde_cdf(samples: np.ndarray, x: np.ndarray, weights: np.ndarray | None = None,
            bandwidth: float | None = None, log_space: bool = False) -> np.ndarray:
    """Smoothed CDF of (weighted) samples evaluated at x."""
    s = np.asarray(samples, float)
    w = np.ones_like(s) if weights is None else np.asarray(weights, float)
    ok = np.isfinite(s) & (w > 0)
    if log_space:
        ok &= s > 0
    s, w = s[ok], w[ok]
    if s.size < 50:
        raise ValueError(f"too few samples for a distribution ({s.size})")
    w = w / w.sum()
    xs = np.asarray(x, float)
    if log_space:
        s = np.log(s)
        xs = np.log(np.clip(xs, 1e-12, None))
    if bandwidth is None:  # Silverman with effective sample size
        n_eff = 1.0 / np.sum(w ** 2)
        mu = np.sum(w * s)
        sd = math.sqrt(max(np.sum(w * (s - mu) ** 2), 1e-18))
        q75, q25 = weighted_quantile(s, w, [0.75, 0.25])
        spread = min(sd, (q75 - q25) / 1.349) if q75 > q25 else sd
        bandwidth = 0.9 * spread * n_eff ** (-0.2)
    bandwidth = max(bandwidth, 1e-12)
    # Downsample for speed: sort and bin into ≤4000 weighted atoms.
    if s.size > 4000:
        order = np.argsort(s)
        s, w = s[order], w[order]
        edges = np.linspace(0, s.size, 4001).astype(int)
        cw = np.add.reduceat(w, edges[:-1])
        cs = np.add.reduceat(s * w, edges[:-1]) / np.where(cw > 0, cw, 1)
        s, w = cs[cw > 0], cw[cw > 0]
    out = np.empty(xs.size)
    for i in range(0, xs.size, 64):
        chunk = xs[i:i + 64, None]
        out[i:i + 64] = (_ndtr((chunk - s[None, :]) / bandwidth) * w[None, :]).sum(axis=1)
    return np.clip(out, 0.0, 1.0)


def weighted_quantile(values: np.ndarray, weights: np.ndarray, qs) -> list[float]:
    v = np.asarray(values, float)
    w = np.asarray(weights, float)
    order = np.argsort(v)
    v, w = v[order], w[order]
    c = np.cumsum(w) - 0.5 * w
    c /= w.sum()
    return [float(np.interp(q, c, v)) for q in qs]


def percentiles_cdf(points: dict[float, float], x: np.ndarray) -> np.ndarray:
    """
    CDF from declared percentiles {0.05: v, 0.5: v, ...}: monotone piecewise-linear
    between them, with tails extended at the slope of the outermost segments
    (a reasonable, conservative choice when the LLM only gives 5–95%).
    """
    ps = sorted(points.items())
    probs = np.array([p for p, _ in ps])
    vals = np.array([v for _, v in ps], float)
    if np.any(np.diff(vals) <= 0):
        raise ValueError(f"percentile values must be strictly increasing: {ps}")
    lo_slope = (probs[1] - probs[0]) / (vals[1] - vals[0])
    hi_slope = (probs[-1] - probs[-2]) / (vals[-1] - vals[-2])
    out = np.interp(x, vals, probs)
    below, above = x < vals[0], x > vals[-1]
    # exponential tails: same density at the joint, decaying beyond
    out[below] = probs[0] * np.exp(lo_slope / probs[0] * (x[below] - vals[0]))
    out[above] = 1 - (1 - probs[-1]) * np.exp(-hi_slope / (1 - probs[-1]) * (x[above] - vals[-1]))
    return np.clip(out, 0, 1)


def max_pmf(size: int, wiggle: float = 0.95) -> float:
    return 0.2 * (200 / (size - 1)) * wiggle


def standardize(cdf: np.ndarray, grid: Grid) -> list[float]:
    cdf = np.asarray(cdf, float).copy()
    n = cdf.size
    lo_to = 0.0 if grid.open_lower else cdf[0]
    hi_to = 1.0 if grid.open_upper else cdf[-1]
    mass = hi_to - lo_to
    if mass <= 0:
        raise ValueError("distribution has no mass inside closed bounds")
    loc = np.arange(n) / (n - 1)
    r = (cdf - lo_to) / mass
    # Uniform floor: 1% (Metaculus default), raised for questions with >200 bins
    # (e.g. 301 outcomes) so every bin still clears the 5e-05 minimum step.
    u = 0.01 if n - 1 <= 200 else 5.2e-05 * (n - 1)
    tails = 0.001 * (grid.open_lower + grid.open_upper)
    cdf = (1 - u - tails) * r + u * loc + (0.001 if grid.open_lower else 0.0)
    pmf = np.diff(cdf, prepend=0, append=1)
    cap = max_pmf(n)

    def capped(scale: float) -> np.ndarray:
        return np.concatenate([pmf[:1], np.minimum(cap, scale * pmf[1:-1]), pmf[-1:]])

    lo = hi = 1.0
    for _ in range(100):
        if capped(hi).sum() >= 1.0:
            break
        hi *= 1.2
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if capped(mid).sum() < 1.0:
            lo = mid
        else:
            hi = mid
        if hi - lo < 2e-6:
            break
    p = capped(hi)
    p[1:-1] *= (cdf[-1] - cdf[0]) / p[1:-1].sum()
    out = np.round(np.cumsum(p)[:-1], 10)
    if not grid.open_lower:
        out[0] = 0.0
    if not grid.open_upper:
        out[-1] = 1.0
    return out.tolist()


def to_metaculus_cdf(raw_cdf: np.ndarray, grid: Grid) -> list[float]:
    cdf = standardize(raw_cdf, grid)
    validate_numeric_cdf(cdf, grid.size, grid.open_lower, grid.open_upper)
    return cdf


def cdf_quantiles(cdf: list[float], grid: Grid, qs=(0.1, 0.5, 0.9)) -> list[float]:
    """Inverse of a grid CDF (for logging / change detection)."""
    pts = grid.points()
    c = np.maximum.accumulate(np.asarray(cdf))
    return [float(np.interp(q, c, pts)) for q in qs]


def log_score_at(cdf: list[float], grid: Grid, outcome: float | str) -> float:
    """
    Metaculus baseline log score (natural units ×100, uniform = 0) of a grid CDF.
    Mirrors the scoring FAQ: out-of-bounds outcomes are scored on the tail mass;
    in-bounds on the bin PMF, compared with a uniform forecast.
    """
    c = np.asarray(cdf, float)
    n_bins = c.size - 1
    if outcome == "below_lower_bound":
        p, base = c[0], 0.05 if grid.open_lower else 0.0
    elif outcome == "above_upper_bound":
        p, base = 1 - c[-1], 0.05 if grid.open_upper else 0.0
    else:
        x = float(outcome)
        pts = grid.points()
        i = int(np.clip(np.searchsorted(pts, x) - 1, 0, n_bins - 1))
        p = c[i + 1] - c[i]
        base = (1 - 0.05 * (grid.open_lower + grid.open_upper)) / n_bins
    if base <= 0:
        return 0.0
    return 100 * (math.log(max(p, 1e-9)) - math.log(base)) / 2  # continuous baseline uses /2
