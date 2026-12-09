"""
Market Pulse settings. All overridable by environment variables (GitHub *Variables*).
Secrets (METACULUS_TOKEN, OPENROUTER_API_KEY) are read from the environment only.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    v = os.getenv(name)
    return v.strip() if v and v.strip() else default


def _f(name: str, default: float) -> float:
    return float(_env(name, str(default)))


def _i(name: str, default: int) -> int:
    return int(_env(name, str(default)))


def _b(name: str, default: bool) -> bool:
    return _env(name, str(default)).lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class MPSettings:
    # "auto" = every Market Pulse tournament that has not closed yet, found from the
    # tournament list (so 27Q1 is picked up the day it opens, whatever its slug).
    # Or a comma-separated list of slugs. A slug that does not exist yet returns nothing.
    tournaments: str = field(default_factory=lambda: _env("MP_TOURNAMENTS", "auto"))

    # ---- update policy (see scheduler.py) -----------------------------------
    # Always (re)submit in the last N hours before a subquestion's spot scoring time
    # whenever the inputs changed since the last submission.
    final_window_h: float = field(default_factory=lambda: _f("MP_FINAL_WINDOW_H", 12.0))
    # Outside the final window, only resubmit when the forecast moved by more than
    # this fraction of its own 10–90% width (median shift or width change) ...
    move_threshold: float = field(default_factory=lambda: _f("MP_MOVE_THRESHOLD", 0.10))
    # ... or when the standing forecast is older than this.
    max_age_h: float = field(default_factory=lambda: _f("MP_MAX_AGE_H", 24.0))
    # Never submit closer to spot time than this (API latency safety margin).
    min_lead_min: float = field(default_factory=lambda: _f("MP_MIN_LEAD_MIN", 3.0))

    # ---- LLM groups (earnings, guidance, anything not market-data driven) ---
    llm_enabled: bool = field(default_factory=lambda: _b("MP_LLM_ENABLED", True))
    # LLM refresh: one extra forecast when spot is < refresh_window_h away and the
    # last LLM forecast is older than refresh_min_age_h.
    llm_refresh_window_h: float = field(default_factory=lambda: _f("MP_LLM_REFRESH_WINDOW_H", 36.0))
    llm_refresh_min_age_h: float = field(default_factory=lambda: _f("MP_LLM_REFRESH_MIN_AGE_H", 18.0))
    llm_samples: int = field(default_factory=lambda: _i("MP_LLM_SAMPLES", 2))
    max_run_cost_usd: float = field(default_factory=lambda: _f("MP_MAX_RUN_COST_USD", 3.0))
    # Earnings dates (moves single-stock spread variance). Looked up with the cheap
    # research model once a day per ticker; MP_EARNINGS_DATES overrides,
    # e.g. "NVDA:2027-02-24,AAPL:2027-01-28".
    earnings_lookup: bool = field(default_factory=lambda: _b("MP_EARNINGS_LOOKUP", True))
    earnings_dates: str = field(default_factory=lambda: _env("MP_EARNINGS_DATES", ""))

    # ---- model knobs (tuned with backtest.py) --------------------------------
    n_sims: int = field(default_factory=lambda: _i("MP_N_SIMS", 20000))
    ewma_lambda: float = field(default_factory=lambda: _f("MP_EWMA_LAMBDA", 0.94))
    # Weight of EWMA realised vol vs implied vol (VIX/VXN/OVX/GVZ) where available.
    ewma_weight: float = field(default_factory=lambda: _f("MP_EWMA_WEIGHT", 0.5))
    # Realised/implied ratio (variance risk premium): implied vol overstates
    # subsequent realised vol on average.
    implied_haircut: float = field(default_factory=lambda: _f("MP_IMPLIED_HAIRCUT", 0.85))
    # Per-path lognormal vol-of-vol (fattens tails for parameter uncertainty).
    vol_of_vol: float = field(default_factory=lambda: _f("MP_VOL_OF_VOL", 0.25))
    # Global width multiplier per model kind ("spread", "level", "vixmax").
    width_spread: float = field(default_factory=lambda: _f("MP_WIDTH_SPREAD", 1.1))  # 7-quarter backtest: best pooled 1.0–1.1; 1.3 was overfit to 26Q2–Q4
    width_level: float = field(default_factory=lambda: _f("MP_WIDTH_LEVEL", 1.0))
    width_vixmax: float = field(default_factory=lambda: _f("MP_WIDTH_VIXMAX", 1.0))

    # Blend with the revealed Community Prediction (visible to every participant
    # after cp_reveal_time, i.e. before spot time). 7-quarter backtest (261 subs):
    # spreads gain from a partial blend (robust across calm and volatile periods);
    # levels and VIX-max are better than the CP on their own, blending hurts.
    # NOTE (2026-12-09): the bot account's API view has no aggregations for
    # Market Pulse posts, so this only takes effect if Metaculus exposes the CP.
    cp_blend_spread: float = field(default_factory=lambda: _f("MP_CP_BLEND_SPREAD", 0.3))
    cp_blend_level: float = field(default_factory=lambda: _f("MP_CP_BLEND_LEVEL", 0.0))
    cp_blend_vixmax: float = field(default_factory=lambda: _f("MP_CP_BLEND_VIXMAX", 0.0))

    def cp_blend_for(self, kind: str) -> float:
        return {"spread": self.cp_blend_spread, "level": self.cp_blend_level,
                "vixmax": self.cp_blend_vixmax}.get(kind, 0.0)

    state_path: str = field(default_factory=lambda: _env("MP_STATE_PATH", "state/market_pulse.json"))
    paused: bool = field(default_factory=lambda: _b("MP_PAUSED", False))
