"""
All tunable settings in one place. Every value can be overridden with an
environment variable (locally via .env, on GitHub via Settings → Secrets and
variables → Actions → *Variables* tab). Secrets (API keys) are NEVER stored here.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    val = os.getenv(name)
    return val.strip() if val and val.strip() else default


def _env_int(name: str, default: int) -> int:
    return int(_env(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(_env(name, str(default)))


def _env_bool(name: str, default: bool) -> bool:
    return _env(name, str(default)).lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # ---- Which tournaments ------------------------------------------------
    # Seasonal tournament(s): comma-separated slugs or numeric ids.
    # Fall 2026 = "fall-futureeval-2026" (id 33121). The Spring 2027 slug is our
    # GUESS from the naming pattern (summer-futureeval-2026, fall-futureeval-2026);
    # listing it now means the bot picks up Spring's first question automatically if
    # the guess is right. A slug that doesn't exist yet is just skipped.
    # When Spring is announced, VERIFY the slug and set the GitHub variable
    # SEASONAL_TOURNAMENT (e.g. "spring-futureeval-2027") — no code change needed.
    seasonal_tournament: str = field(
        default_factory=lambda: _env(
            "SEASONAL_TOURNAMENT",
            "fall-futureeval-2026,spring-futureeval-2027,spring-aib-2027",
        )
    )
    # "minibench" always points at the currently active MiniBench round.
    minibench_tournament: str = field(
        default_factory=lambda: _env("MINIBENCH_TOURNAMENT", "minibench")
    )
    test_tournament: str = "bot-testing-area"

    # ---- Models (litellm names, routed through OpenRouter by default) ------
    # Forecaster and critic are deliberately from different model families so the
    # critic doesn't share the forecaster's blind spots.
    forecaster_model: str = field(
        default_factory=lambda: _env("FORECASTER_MODEL", "openrouter/openai/gpt-6.2-sol")
    )
    critic_model: str = field(
        default_factory=lambda: _env(
            "CRITIC_MODEL", "openrouter/anthropic/claude-sonnet-5.5"
        )
    )
    parser_model: str = field(
        default_factory=lambda: _env(
            # Parse failures are the #1 error source reported by top bot makers,
            # so the parser uses a strong model (parsing calls are short and cheap).
            "PARSER_MODEL", "openrouter/anthropic/claude-sonnet-5.5"
        )
    )
    # LLM-based web research in addition to AskNews. "none" disables it.
    research_model: str = field(
        default_factory=lambda: _env("RESEARCH_MODEL", "openrouter/openai/gpt-6-luna")
    )
    # Use the provider's built-in web search (OpenRouter web plugin, engine "native").
    # Official FutureEval survey: OpenAI web search correlated positively with score.
    # 2026-12-08 comparison on 10 practice questions: gpt-6-luna + native search
    # (~$0.044/question) found the same key facts as gpt-6.2-sol (~$0.12) and more
    # concrete benchmarks than Perplexity sonar-pro (~$0.012).
    research_native_search: bool = field(
        default_factory=lambda: _env_bool("RESEARCH_NATIVE_SEARCH", True)
    )
    search_context_size: str = field(default_factory=lambda: _env("SEARCH_CONTEXT", "high"))
    llm_timeout_s: int = field(default_factory=lambda: _env_int("LLM_TIMEOUT_S", 180))
    # New OpenRouter accounts are limited to ~20 requests/min per model and reject
    # calls when in-flight reservations exceed the balance: retry patiently.
    llm_allowed_tries: int = field(default_factory=lambda: _env_int("LLM_ALLOWED_TRIES", 6))
    # Cap on output tokens per call (incl. reasoning). Without a cap, OpenRouter
    # reserves credit for the model's max (65k tokens) on every call.
    max_output_tokens: int = field(
        default_factory=lambda: _env_int("MAX_OUTPUT_TOKENS", 8000)
    )

    # ---- Pipeline shape ----------------------------------------------------
    # Independent forecaster→critic→revise chains per question; final = median.
    n_chains: int = field(default_factory=lambda: _env_int("N_CHAINS", 3))
    max_concurrent_questions: int = field(
        default_factory=lambda: _env_int("MAX_CONCURRENT_QUESTIONS", 2)
    )
    question_timeout_s: int = field(
        default_factory=lambda: _env_int("QUESTION_TIMEOUT_S", 900)
    )

    # ---- Calibration guard-rails -------------------------------------------
    binary_min: float = field(default_factory=lambda: _env_float("BINARY_MIN", 0.02))
    binary_max: float = field(default_factory=lambda: _env_float("BINARY_MAX", 0.98))
    # Beyond these, a forecast is "extreme" and only allowed if ALL chains agree.
    extreme_low: float = field(default_factory=lambda: _env_float("EXTREME_LOW", 0.05))
    extreme_high: float = field(
        default_factory=lambda: _env_float("EXTREME_HIGH", 0.95)
    )
    mc_min_option: float = field(
        default_factory=lambda: _env_float("MC_MIN_OPTION", 0.01)
    )

    # ---- Cost & retry control ----------------------------------------------
    max_run_cost_usd: float = field(
        default_factory=lambda: _env_float("MAX_RUN_COST_USD", 15.0)
    )
    # After this many failed full-pipeline attempts on one question, fall back
    # to a simpler single-call forecast so the question is not missed.
    full_attempts_before_fallback: int = field(
        default_factory=lambda: _env_int("FULL_ATTEMPTS_BEFORE_FALLBACK", 2)
    )
    max_attempts_per_question: int = field(
        default_factory=lambda: _env_int("MAX_ATTEMPTS_PER_QUESTION", 5)
    )

    # ---- Kill switch ---------------------------------------------------------
    # Set GitHub variable BOT_PAUSED=true to stop all forecasting immediately.
    paused: bool = field(default_factory=lambda: _env_bool("BOT_PAUSED", False))


# Approximate OpenRouter prices (USD per token) used ONLY when litellm doesn't
# know a model's price, so per-question cost is never silently $0.
# Source: openrouter.ai/api/v1/models (checked 2026-12). Override by editing.
FALLBACK_PRICES: dict[str, tuple[float, float]] = {
    "openrouter/openai/gpt-6.2-sol": (2e-6, 1e-5),
    "openrouter/openai/gpt-6.2-astra": (8e-6, 4e-5),
    "openrouter/openai/gpt-6-luna": (1e-7, 5e-7),
    "openrouter/anthropic/claude-sonnet-5.5": (2e-6, 1e-5),
    "openrouter/anthropic/claude-haiku-5.5": (1e-7, 5e-7),
    "openrouter/anthropic/claude-fable-5.2": (8e-6, 4e-5),
}
