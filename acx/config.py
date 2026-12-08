"""
ACX-only settings. Every value can be overridden by an environment variable
(GitHub: Settings → Secrets and variables → Actions → *Variables*). No secrets here.

Facts known on 2026-12-08 (official sources):
  - Contest opens "early 2027"; ~35 questions; $10,000 forecaster prize pool.
  - AI forecasting agents are allowed and eligible for prizes.
  - The 2027 tournament page, slug and snapshot deadline are NOT announced yet.
Past pattern: slugs ACX2025 / ACX2026; snapshot deadlines Jan 21 (2024),
Jan 31 (2025), Jan 17 23:59 PT (2026).
→ ACX_TOURNAMENT defaults to the guess "ACX2027"; ACX_SNAPSHOT_DEADLINE must be
  set once Metaculus announces it (until then the bot still forecasts as soon as
  questions appear; it just can't count down to the deadline).
"""
from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone

from config import Settings, _env, _env_bool, _env_float, _env_int


def _env_dt(name: str, default: str = "") -> datetime | None:
    raw = _env(name, default)
    if not raw or raw.lower() in {"none", "unknown"}:
        return None
    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError(f"{name} must include a time zone offset, e.g. 2027-01-17T23:59:00-08:00")
    return dt.astimezone(timezone.utc)


@dataclass(frozen=True)
class AcxSettings:
    # Comma-separated candidates, tried in order; the first slug that exists is used.
    # Official slug unknown until launch, so common spellings are tried.
    tournament: str = field(default_factory=lambda: _env("ACX_TOURNAMENT", "ACX2027,acx2027,acx-2027,ACX-2027"))
    # Snapshot that decides contest rankings. ISO-8601 WITH offset, e.g.
    # 2027-01-17T23:59:00-08:00. Unknown until Metaculus announces it.
    snapshot_deadline: datetime | None = field(default_factory=lambda: _env_dt("ACX_SNAPSHOT_DEADLINE"))
    # The workflow stops doing anything after this date (safety net if the
    # deadline variable is never set).
    active_until: datetime | None = field(
        default_factory=lambda: _env_dt("ACX_ACTIVE_UNTIL", "2027-03-01T00:00:00+00:00")
    )

    # ---- long-horizon pipeline ----
    # 4 chains = each of the 2 models forecasts twice (balanced ensemble). Set
    # ACX_DEBATE_ROUNDS=2 to add the calibration-audit round (~+60% cost).
    n_chains: int = field(default_factory=lambda: _env_int("ACX_N_CHAINS", 4))
    debate_rounds: int = field(default_factory=lambda: _env_int("ACX_DEBATE_ROUNDS", 1))
    # Odd-numbered chains swap forecaster and critic models → a 2-model ensemble.
    alternate_roles: bool = field(default_factory=lambda: _env_bool("ACX_ALTERNATE_ROLES", True))

    # ---- calibration (a year is long: tighter tails than the short-term bot) ----
    binary_min: float = field(default_factory=lambda: _env_float("ACX_BINARY_MIN", 0.03))
    binary_max: float = field(default_factory=lambda: _env_float("ACX_BINARY_MAX", 0.97))
    extreme_low: float = field(default_factory=lambda: _env_float("ACX_EXTREME_LOW", 0.07))
    extreme_high: float = field(default_factory=lambda: _env_float("ACX_EXTREME_HIGH", 0.93))
    mc_min_option: float = field(default_factory=lambda: _env_float("ACX_MC_MIN_OPTION", 0.02))

    # ---- cost ----
    max_run_cost_usd: float = field(default_factory=lambda: _env_float("ACX_MAX_RUN_COST_USD", 25.0))
    # Hard cap across ALL runs for the contest (tracked in state/acx_ledger.json).
    max_total_cost_usd: float = field(default_factory=lambda: _env_float("ACX_MAX_TOTAL_COST_USD", 25.0))
    question_timeout_s: int = field(default_factory=lambda: _env_int("ACX_QUESTION_TIMEOUT_S", 2400))
    max_concurrent_questions: int = field(default_factory=lambda: _env_int("ACX_MAX_CONCURRENT_QUESTIONS", 2))

    # ---- deadline safety ----
    # Inside this window before the snapshot, missing questions trigger alerts and
    # "given up" questions are retried anyway (in the cheap single-call mode).
    alert_hours: float = field(default_factory=lambda: _env_float("ACX_ALERT_HOURS", 72))
    # When this close to the snapshot, post the final forecast list (once).
    final_report_hours: float = field(default_factory=lambda: _env_float("ACX_FINAL_REPORT_HOURS", 48))

    @property
    def tournament_candidates(self) -> list[str]:
        return [t.strip() for t in self.tournament.split(",") if t.strip()]

    def hours_to_deadline(self, now: datetime | None = None) -> float | None:
        if self.snapshot_deadline is None:
            return None
        now = now or datetime.now(timezone.utc)
        return (self.snapshot_deadline - now).total_seconds() / 3600


def core_settings(acx: AcxSettings) -> Settings:
    """The shared Settings object, with the ACX-specific overrides applied."""
    return dataclasses.replace(
        Settings(),
        n_chains=acx.n_chains,
        binary_min=acx.binary_min,
        binary_max=acx.binary_max,
        extreme_low=acx.extreme_low,
        extreme_high=acx.extreme_high,
        mc_min_option=acx.mc_min_option,
        max_run_cost_usd=acx.max_run_cost_usd,
        question_timeout_s=acx.question_timeout_s,
        max_concurrent_questions=acx.max_concurrent_questions,
    )


STATE_PATH = os.getenv("ACX_STATE_PATH", "state/acx_state.json")
LEDGER_PATH = os.getenv("ACX_LEDGER_PATH", "state/acx_ledger.json")
