"""
Monte Carlo models for the market templates. Each returns a `ModelOutput`:
samples of the resolution value (+ optional weights) and diagnostics.

spread  Joint filtered historical simulation (FHS) of the two assets:
        daily returns are standardised by their own EWMA vol, joint residual
        days are block-bootstrapped (keeps fat tails, skew, cross-correlation
        and short-term clustering) and rescaled by today's vol, which blends
        EWMA, 1-year realised and — where a Cboe index exists — implied vol
        (VIX/VXN/OVX/GVZ) with a variance-risk-premium haircut. Known earnings
        dates inside the period add a jump. Moves already realised since P0
        (incl. Sunday-evening futures trading before spot time) are locked in.
level   FHS on daily changes of the FRED series; live level nudged with a
        Yahoo proxy (^TNX for DGS10) when FRED lags.
vixmax  Analog method on VIX history since 1990: max(HIGH over the period days)
        / today's close, kernel-weighted by similarity of today's VIX level and
        its 20-day trend (captures mean reversion and spike dynamics).
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np

from market_pulse.calendar import (
    last_trading_day_on_or_before,
    prev_trading_day,
    trading_days_between,
    trading_days_list,
)
from market_pulse.config import MPSettings
from market_pulse.data import DataError, MarketData, Series
from market_pulse.spec import FRED_LIVE_PROXY, IMPLIED_VOL_INDEX, GroupSpec, SubSpec

logger = logging.getLogger(__name__)
NY = ZoneInfo("America/New_York")
EARNINGS_JUMP_MULT = 2.5  # earnings-day move sd ≈ 2.5 × normal daily sd (large-cap tech, 2019–2026)


@dataclass
class ModelOutput:
    samples: np.ndarray
    weights: np.ndarray | None = None
    log_space: bool = False
    info: dict = field(default_factory=dict)
    signature: str = ""  # changes whenever the inputs change (drives resubmission)


# ----------------------------------------------------------------- helpers --
def ewma_standardise(r: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
    """z_t = r_t / σ_t with σ_t from data up to t−1; returns (z, σ for the next day)."""
    var = float(np.var(r[:60])) if r.size >= 60 else float(np.var(r))
    var = max(var, 1e-12)
    z = np.empty_like(r)
    for t in range(r.size):
        z[t] = r[t] / math.sqrt(var)
        var = lam * var + (1 - lam) * r[t] ** 2
    return z, math.sqrt(var)


def block_indices(n_avail: int, n_days: int, n_sims: int, rng: np.random.Generator,
                  mean_block: float = 5.0) -> np.ndarray:
    """Stationary bootstrap indices, shape (n_sims, n_days)."""
    if n_days <= 0:
        return np.zeros((n_sims, 0), dtype=int)
    idx = np.empty((n_sims, n_days), dtype=int)
    idx[:, 0] = rng.integers(0, n_avail, n_sims)
    p_new = 1.0 / mean_block
    for d in range(1, n_days):
        jump = rng.random(n_sims) < p_new
        idx[:, d] = np.where(jump, rng.integers(0, n_avail, n_sims), (idx[:, d - 1] + 1) % n_avail)
    return idx


def vol_mixer(n: int, vv: float, rng: np.random.Generator) -> np.ndarray:
    return np.exp(rng.normal(-0.5 * vv * vv, vv, n))


def _live_fraction(s: Series, last_bar: date, futures: bool) -> tuple[float | None, float]:
    """(live price, elapsed fraction of the current session) if a live quote is newer than the last bar."""
    if s.live_price is None or s.live_time is None:
        return None, 0.0
    lt = s.live_time.astimezone(NY)
    close_last = datetime(last_bar.year, last_bar.month, last_bar.day, 17 if futures else 16, 0, tzinfo=NY)
    if lt <= close_last:
        return None, 0.0
    if futures:  # Globex: 18:00 ET previous evening → 17:00 ET, 23 h
        start = lt.replace(hour=18, minute=0, second=0, microsecond=0)
        if lt.hour < 18:
            start -= _one_day()
        frac = (lt - start).total_seconds() / (23 * 3600)
    else:
        start = lt.replace(hour=9, minute=30, second=0, microsecond=0)
        frac = (lt - start).total_seconds() / (6.5 * 3600)
    return float(s.live_price), float(min(max(frac, 0.0), 1.0))


def _one_day():
    from datetime import timedelta
    return timedelta(days=1)


def _sig(*parts) -> str:
    return "|".join(str(p) for p in parts)


# ------------------------------------------------------------------ spread --
def spread_model(md: MarketData, spec: GroupSpec, sub: SubSpec, cfg: MPSettings,
                 earnings: dict[str, list[date]] | None = None, seed: int = 0) -> ModelOutput:
    rng = np.random.default_rng(seed or sub.question_id)
    ta, tb = spec.tickers
    sa, sb = md.yahoo(ta), md.yahoo(tb)
    fld = spec.price_field
    common = sorted(set(sa.dates) & set(sb.dates))[-1600:]
    if len(common) < 300:
        raise DataError(f"only {len(common)} common days for {ta}/{tb}")
    ia = {d: i for i, d in enumerate(sa.dates)}
    ib = {d: i for i, d in enumerate(sb.dates)}
    pa = np.array([sa.field(fld)[ia[d]] for d in common])
    pb = np.array([sb.field(fld)[ib[d]] for d in common])
    ra, rb = pa[1:] / pa[:-1] - 1, pb[1:] / pb[:-1] - 1
    za, sig_a = ewma_standardise(ra, cfg.ewma_lambda)
    zb, sig_b = ewma_standardise(rb, cfg.ewma_lambda)
    # No drift over a 2-week horizon: demean the residuals (otherwise a strong
    # historical trend, e.g. NVDA, leaks into the median).
    za, zb = za[60:] - za[60:].mean(), zb[60:] - zb[60:].mean()
    lr_a, lr_b = float(np.std(ra[-252:])), float(np.std(rb[-252:]))

    def blend(sig_ewma: float, lr: float, ticker: str) -> tuple[float, dict]:
        hist = 0.7 * sig_ewma + 0.3 * lr
        iv_idx = IMPLIED_VOL_INDEX.get(ticker)
        iv = md.implied_vol(iv_idx) if iv_idx else None
        if iv and 3 < iv < 200:
            impl = cfg.implied_haircut * iv / 100 / math.sqrt(252)
            return cfg.ewma_weight * hist + (1 - cfg.ewma_weight) * impl, {"iv_index": iv_idx, "iv": iv}
        return hist, {}

    s_a, iva = blend(sig_a, lr_a, ta)
    s_b, ivb = blend(sig_b, lr_b, tb)

    p0_date = prev_trading_day(sub.period_start)
    p1_date = last_trading_day_on_or_before(sub.period_end)
    last = common[-1]
    fut_a, fut_b = ta.endswith("=F"), tb.endswith("=F")
    real_a = real_b = 0.0
    frac = 0.0
    if last >= p0_date:  # P0 known → lock in realised part
        p0a = sa.value_on_or_before(p0_date, fld)[1]
        p0b = sb.value_on_or_before(p0_date, fld)[1]
        la, fa = _live_fraction(sa, last, fut_a)
        lb, fb = _live_fraction(sb, last, fut_b)
        cur_a = la if la is not None else pa[-1]
        cur_b = lb if lb is not None else pb[-1]
        real_a, real_b = cur_a / p0a - 1, cur_b / p0b - 1
        frac = max(fa, fb)
        n_days = trading_days_between(last, p1_date)
    else:
        n_days = trading_days_between(p0_date, p1_date)
    if p1_date <= last and frac == 0.0:
        n_days = 0

    n = cfg.n_sims
    idx = block_indices(za.size, n_days, n, rng)
    m = vol_mixer(n, cfg.vol_of_vol, rng) * cfg.width_spread
    day_scale = np.ones(n_days)
    if n_days and frac > 0:
        day_scale[0] = math.sqrt(max(1 - frac, 0.05))
    path_a = np.clip(m[:, None] * s_a * za[idx] * day_scale, -0.9, 3.0)
    path_b = np.clip(m[:, None] * s_b * zb[idx] * day_scale, -0.9, 3.0)

    # earnings jumps inside the remaining window
    sim_days = trading_days_list(max(last, p0_date), p1_date)
    jumps = {}
    for t, s_lr, path in ((ta, lr_a, path_a), (tb, lr_b, path_b)):
        if t.endswith("=F") or t.startswith("^") or path.shape[1] == 0:
            continue
        known = (earnings or {}).get(t)
        if known is not None:  # dates known: jump exactly where it falls
            for d in known:
                if d in sim_days and sim_days.index(d) < path.shape[1]:
                    path[:, sim_days.index(d)] += rng.normal(0, EARNINGS_JUMP_MULT * s_lr, n)
                    jumps[t] = str(d)
        else:  # unknown: ~one release per 63 trading days → jump with that probability
            p_in = min(1.0, path.shape[1] / 63)
            hit = rng.random(n) < p_in
            day = rng.integers(0, path.shape[1], n)
            path[np.arange(n), day] += hit * rng.normal(0, EARNINGS_JUMP_MULT * s_lr, n)
            jumps[t] = f"unknown date, p={p_in:.2f}"
    ret_a = (1 + real_a) * np.prod(1 + path_a, axis=1) - 1
    ret_b = (1 + real_b) * np.prod(1 + path_b, axis=1) - 1
    samples = 100 * (ret_a - ret_b)
    info = {
        "model": "joint FHS", "pair": f"{ta}-{tb}", "price_field": fld,
        "data_through": str(last), "P0_date": str(p0_date), "P1_date": str(p1_date),
        "sim_days": n_days, "live_fraction": round(frac, 2),
        "realised_pp": round(100 * (real_a - real_b), 3),
        "daily_vol_pct": {ta: round(100 * s_a, 3), tb: round(100 * s_b, 3)},
        "corr_1y": round(float(np.corrcoef(ra[-252:], rb[-252:])[0, 1]), 3),
        **({"implied": {ta: iva, tb: ivb}} if (iva or ivb) else {}),
        **({"earnings_jumps": jumps} if jumps else {}),
    }
    sig = _sig(last, round(real_a, 5), round(real_b, 5), round(s_a, 5), round(s_b, 5), jumps)
    return ModelOutput(samples, info=info, signature=sig)


# ------------------------------------------------------------------- level --
def level_model(md: MarketData, spec: GroupSpec, sub: SubSpec, cfg: MPSettings, seed: int = 0) -> ModelOutput:
    rng = np.random.default_rng(seed or sub.question_id)
    s = md.fred(spec.fred_series)
    x = s.close[-2600:]
    dates = s.dates[-2600:]
    dx = np.diff(x)
    z, sig = ewma_standardise(dx, cfg.ewma_lambda)
    z = z[60:]
    sig = 0.7 * sig + 0.3 * float(np.std(dx[-252:]))
    level0, last = float(x[-1]), dates[-1]
    target = last_trading_day_on_or_before(sub.period_end)
    proxy_info = {}
    proxy = FRED_LIVE_PROXY.get(spec.fred_series)
    frac = 0.0
    if proxy:
        try:
            p = md.yahoo(proxy, years=2)
            base = p.value_on_or_before(last)
            if base and base[0] == last:
                live, frac = _live_fraction(p, p.dates[-1], futures=False)
                latest = live if live is not None else float(p.close[-1])
                scale = 0.1 if latest / max(level0, 1e-6) > 5 else 1.0  # old ^TNX ×10 convention
                adj = scale * (latest - base[1])
                if abs(adj) < 0.75:  # sanity
                    level0 += adj
                    proxy_info = {"proxy": proxy, "adj_pp": round(adj, 3), "proxy_through": str(p.dates[-1])}
                    last = p.dates[-1]
        except Exception as e:  # noqa: BLE001
            logger.info(f"live proxy {proxy} unavailable: {e}")
    n_days = trading_days_between(last, target)
    if target <= s.dates[-1]:  # already published
        val = s.value_on_or_before(target)[1]
        samples = val + rng.normal(0, 0.002, cfg.n_sims)
        return ModelOutput(samples, info={"model": "known", "value": val}, signature=_sig("known", val))
    n = cfg.n_sims
    idx = block_indices(z.size, n_days, n, rng)
    m = vol_mixer(n, cfg.vol_of_vol, rng) * cfg.width_level
    scale = np.ones(n_days)
    if n_days and frac > 0:
        scale[0] = math.sqrt(max(1 - frac, 0.05))
    paths = (m[:, None] * sig * z[idx] * scale).sum(axis=1)
    samples = np.maximum(level0 + paths, 0.01)
    info = {"model": "FHS on daily changes", "series": spec.fred_series, "level0": round(level0, 3),
            "fred_through": str(s.dates[-1]), "target_date": str(target), "sim_days": n_days,
            "daily_sd_pp": round(sig, 4), **proxy_info}
    return ModelOutput(samples, info=info, signature=_sig(last, round(level0, 4), round(sig, 5)))


# ------------------------------------------------------------------ vixmax --
def vixmax_model(md: MarketData, spec: GroupSpec, sub: SubSpec, cfg: MPSettings) -> ModelOutput:
    s = md.vix()
    close, high = s.close, s.high
    last = s.dates[-1]
    c0 = float(close[-1])
    live = None
    if s.live_price and s.live_time and s.live_time.astimezone(NY).date() > last and md.as_of is None:
        live = float(s.live_price)
    period_days = trading_days_list(prev_trading_day(sub.period_start), last_trading_day_on_or_before(sub.period_end))
    seen = [d for d in period_days if d <= last]
    obs_max = max((float(high[s.dates.index(d)]) for d in seen if d in s.dates), default=0.0)
    if live is not None and period_days and live_in_period(s, period_days):
        obs_max = max(obs_max, live)
    ks = sorted({trading_days_between(last, d) for d in period_days if d > last})
    if not ks:
        samples = np.full(2000, obs_max) * (1 + np.random.default_rng(1).normal(0, 0.002, 2000))
        return ModelOutput(samples, log_space=True, info={"model": "known", "max": obs_max},
                           signature=_sig("known", obs_max))
    ref = live if live is not None else c0
    kmax = ks[-1]
    ks_arr = np.array(ks)
    lc = np.log(close)
    t_idx = np.arange(250, close.size - kmax)
    # max HIGH over the offsets ks after t, relative to close at t
    H = np.stack([high[t_idx + k] for k in ks_arr], axis=1)
    R = H.max(axis=1) / close[t_idx]
    ma20 = np.convolve(close, np.ones(20) / 20, mode="full")[: close.size]
    f1 = lc[t_idx]
    f2 = lc[t_idx] - np.log(ma20[t_idx])
    g1 = math.log(ref)
    g2 = math.log(ref) - math.log(float(np.mean(close[-20:])))
    w = np.exp(-0.5 * ((f1 - g1) / 0.12) ** 2 - 0.5 * ((f2 - g2) / 0.12) ** 2)
    ok = np.isfinite(R) & np.isfinite(w) & (w > 1e-12)
    R, w = R[ok], w[ok]
    samples = ref * R
    if cfg.width_vixmax != 1.0:
        med = float(np.median(np.log(samples)))
        samples = np.exp(med + cfg.width_vixmax * (np.log(samples) - med))
    samples = np.maximum(samples, obs_max)
    n_eff = float(w.sum() ** 2 / (w ** 2).sum())
    info = {"model": "VIX analogs since 1990", "ref_level": round(ref, 2), "live": live is not None,
            "data_through": str(last), "days_ahead": ks, "observed_max": obs_max or None,
            "effective_analogs": round(n_eff)}
    return ModelOutput(samples, weights=w, log_space=True, info=info,
                       signature=_sig(last, round(ref, 2), obs_max))


def live_in_period(s: Series, period_days: list[date]) -> bool:
    if s.live_time is None:
        return False
    return s.live_time.astimezone(NY).date() in period_days


def run_model(md: MarketData, spec: GroupSpec, sub: SubSpec, cfg: MPSettings,
              earnings: dict[str, list[date]] | None = None) -> ModelOutput:
    if spec.kind == "spread":
        return spread_model(md, spec, sub, cfg, earnings)
    if spec.kind == "level":
        return level_model(md, spec, sub, cfg)
    if spec.kind == "vixmax":
        return vixmax_model(md, spec, sub, cfg)
    raise ValueError(f"no market model for kind={spec.kind}")
