"""
Entry point.

  uv run python run_bot.py --mode tournament        # seasonal + MiniBench (what the schedule runs)
  uv run python run_bot.py --mode minibench
  uv run python run_bot.py --mode seasonal
  uv run python run_bot.py --mode test              # official bot-testing-area (1 question per type)
  uv run python run_bot.py --mode url --url https://www.metaculus.com/questions/12345/
  add --dry-run to do everything except submitting.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import dotenv

dotenv.load_dotenv()

from bot_helpers import silence_noisy_dependencies  # noqa: E402

silence_noisy_dependencies()

import litellm  # noqa: E402
import requests  # noqa: E402
from forecasting_tools import ForecastReport, MetaculusClient, MetaculusQuestion  # noqa: E402

from config import FALLBACK_PRICES, Settings  # noqa: E402
from debate_bot import BudgetExceeded, DebateBot  # noqa: E402
from state import BotState  # noqa: E402

logger = logging.getLogger("run_bot")


def _real(name: str) -> bool:
    v = os.getenv(name, "").strip()
    return bool(v) and v not in {"REPLACE_ME", "1234567890"}


def _fmt_usd(v) -> str:
    return f"${v:.2f}" if isinstance(v, (int, float)) else "unknown"


def check_env(settings: Settings) -> list[str]:
    problems = []
    if not _real("METACULUS_TOKEN"):
        problems.append("METACULUS_TOKEN is missing.")
    models = [settings.forecaster_model, settings.critic_model, settings.parser_model]
    if any(m.startswith("openrouter/") for m in models) and not _real("OPENROUTER_API_KEY"):
        problems.append("OPENROUTER_API_KEY is missing but OpenRouter models are configured.")
    if not (_real("ASKNEWS_API_KEY") or (_real("ASKNEWS_CLIENT_ID") and _real("ASKNEWS_SECRET"))):
        logger.warning("AskNews keys not set — research will rely on the LLM web search only.")
    return problems


def register_fallback_prices(settings: Settings) -> None:
    """Make sure litellm can price our models so per-question cost is never a silent $0."""
    for model in {settings.forecaster_model, settings.critic_model, settings.parser_model, settings.research_model}:
        if model in litellm.model_cost and litellm.model_cost[model].get("input_cost_per_token"):
            continue
        if model in FALLBACK_PRICES:
            inp, out = FALLBACK_PRICES[model]
            litellm.register_model({model: {
                "input_cost_per_token": inp, "output_cost_per_token": out,
                "litellm_provider": "openrouter", "mode": "chat",
            }})
        else:
            logger.warning(f"No price known for {model}: its cost may show as $0 in per-question estimates.")


def openrouter_usage() -> dict | None:
    """
    Ground-truth spend (USD). `usage`/`limit_remaining` are for this API key;
    `account_balance` is what is actually left on the account (credits bought minus
    everything spent) — the number that makes calls fail when it hits zero.
    """
    if not _real("OPENROUTER_API_KEY"):
        return None
    headers = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}
    data: dict = {}
    try:
        r = requests.get("https://openrouter.ai/api/v1/key", headers=headers, timeout=15)
        r.raise_for_status()
        data = r.json().get("data", {}) or {}
    except Exception as e:
        logger.warning(f"Could not read OpenRouter key usage: {e}")
    try:
        r = requests.get("https://openrouter.ai/api/v1/credits", headers=headers, timeout=15)
        r.raise_for_status()
        c = r.json().get("data", {}) or {}
        data["account_balance"] = float(c.get("total_credits", 0)) - float(c.get("total_usage", 0))
    except Exception as e:
        logger.warning(f"Could not read OpenRouter account balance: {e}")
    return data or None


MAX_OPEN_PER_TOURNAMENT = 150  # MiniBench ~60/round; seasonal opens questions gradually
MAX_PAGES = 5
LOW_CREDIT_USD = 2.0  # below this, fail the run so GitHub e-mails you


def fetch_all_pages(client: MetaculusClient, tournament: str) -> list[MetaculusQuestion]:
    """
    The SDK's get_all_open_questions_from_tournament() returns only the FIRST page
    (100 posts). Already-forecast questions stay open and keep occupying that page,
    so newer questions could be silently missed. We page through everything.
    """
    grab = getattr(client, "_grab_filtered_questions_with_offset", None)
    if grab is None:  # SDK changed (or a test double) → fall back to the public method
        return client.get_all_open_questions_from_tournament(tournament)
    from forecasting_tools import ApiFilter

    api_filter = ApiFilter(
        allowed_tournaments=[tournament], allowed_statuses=["open"], group_question_mode="unpack_subquestions"
    )
    page_size = getattr(client, "MAX_QUESTIONS_FROM_QUESTION_API_PER_REQUEST", 100)
    out: dict[int | None, MetaculusQuestion] = {}
    for page in range(MAX_PAGES):
        qs, found_any = grab(api_filter, page * page_size)
        for q in qs:
            out.setdefault(q.id_of_question, q)
        if not found_any:
            break
    else:
        logger.warning(f"{tournament}: stopped after {MAX_PAGES} pages")
    return list(out.values())


def fetch_questions(client: MetaculusClient, tournaments: list[str]) -> tuple[list[MetaculusQuestion], list[str]]:
    """
    Fetch open questions per tournament with two safety nets against ever
    forecasting on questions outside the tournament (e.g. if the API ignored an
    unknown tournament filter):
      - for named tournaments (not the 'minibench' alias, whose questions carry the
        per-round slug), keep only questions that list that exact slug;
      - refuse a tournament returning an implausible number of open questions.
    """
    questions: dict[int | None, MetaculusQuestion] = {}
    errors = []
    for t in tournaments:
        try:
            qs = fetch_all_pages(client, t)
        except Exception as e:
            logger.error(f"Could not fetch questions from {t}: {e}")
            errors.append(f"fetch {t}: {type(e).__name__}")
            continue
        if not str(t).isdigit() and t != "minibench":
            kept = [q for q in qs if t in q.tournament_slugs]
            if len(kept) != len(qs):
                logger.warning(f"{t}: dropped {len(qs) - len(kept)} question(s) not tagged with slug '{t}'")
            qs = kept
        if len(qs) > MAX_OPEN_PER_TOURNAMENT:
            logger.error(f"{t}: {len(qs)} open questions is implausible — refusing to forecast this tournament.")
            errors.append(f"{t}: implausible question count {len(qs)}")
            continue
        logger.info(f"{t}: {len(qs)} open question(s)")
        for q in qs:
            questions.setdefault(q.id_of_question, q)
    return list(questions.values()), errors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["tournament", "minibench", "seasonal", "test", "url"], default="tournament")
    ap.add_argument("--url", help="question URL for --mode url")
    ap.add_argument("--dry-run", action="store_true", help="do everything except submitting")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = Settings()

    if settings.paused:
        print("⏸️  BOT_PAUSED is true — nothing to do.")
        return 0
    problems = check_env(settings)
    if problems:
        for p in problems:
            print(f"❌ {p}")
        return 1
    register_fallback_prices(settings)

    run_id = datetime.now(timezone.utc).strftime("%Y-%m-%d/%H%M%S")
    log_dir = Path("logs") / run_id
    state = BotState()
    submit = not args.dry_run
    bot = DebateBot(settings=settings, state=state, log_dir=log_dir, submit=submit)
    client = bot.metaculus_client

    if submit and state.pending_comments:
        bot.retry_pending_comments()

    usage_before = openrouter_usage()

    # ---------------------------------------------------------- questions --
    fetch_errors: list[str] = []
    tournaments: list[str] = []
    if args.mode == "url":
        if not args.url:
            print("--url is required for --mode url")
            return 1
        questions = [client.get_question_by_url(args.url)]
        bot.skip_previously_forecasted_questions = False
    else:
        seasonal = [t.strip() for t in settings.seasonal_tournament.split(",") if t.strip()]
        tournaments = {
            "tournament": seasonal + [settings.minibench_tournament],
            "seasonal": seasonal,
            "minibench": [settings.minibench_tournament],
            "test": [settings.test_tournament],
        }[args.mode]
        questions, fetch_errors = fetch_questions(client, tournaments)
        if args.mode == "test":
            bot.skip_previously_forecasted_questions = False

    if bot.skip_previously_forecasted_questions:
        questions = [q for q in questions if not q.already_forecasted]
    given_up = [q for q in questions if state.failures(q.id_of_question) >= settings.max_attempts_per_question]
    given_up_ids = {q.id_of_question for q in given_up}
    questions = [q for q in questions if q.id_of_question not in given_up_ids]
    far_future = datetime.max.replace(tzinfo=timezone.utc)
    questions.sort(key=lambda q: q.close_time or far_future)  # most urgent first
    logger.info(f"{len(questions)} question(s) to forecast; {len(given_up)} given up after repeated failures.")

    # Already filtered above; turning the library's own filter off keeps `results`
    # aligned 1:1 with `questions`.
    bot.skip_previously_forecasted_questions = False
    results: list[ForecastReport | BaseException] = []
    if questions:
        results = asyncio.run(bot.forecast_questions(questions, return_exceptions=True))
    state.save()
    usage_after = openrouter_usage()

    # ----------------------------------------------------------- summary --
    lines = [f"## Forecast run {run_id} UTC ({args.mode}{', DRY RUN' if not submit else ''})", ""]
    lines.append(f"Models: forecaster `{settings.forecaster_model}`, critic `{settings.critic_model}`, chains={settings.n_chains}")
    lines.append("")
    lines.append("| status | question | forecast | est. cost |")
    lines.append("|---|---|---|---|")
    persistent_failures = 0
    for q, r in zip(questions, results, strict=True):
        title = (q.question_text or "")[:80].replace("|", "/")
        link = f"[{title}]({q.page_url})"
        if isinstance(r, ForecastReport):
            pred = DebateBot._readable(r)
            if isinstance(pred, float):
                pred = f"{pred:.1%}"
            elif isinstance(pred, dict) and "declared_percentiles" not in pred:
                pred = ", ".join(f"{k}: {v:.0%}" for k, v in pred.items())
            elif isinstance(pred, dict) and "declared_percentiles" in pred:
                pts = dict(pred["declared_percentiles"])
                med = min(pts.items(), key=lambda kv: abs(kv[0] - 0.5))[1] if pts else None
                if med is None:
                    pred = "distribution"
                elif type(q).__name__ == "DateQuestion":
                    pred = "median≈" + datetime.fromtimestamp(med, tz=timezone.utc).strftime("%Y-%m-%d")
                else:
                    pred = f"median≈{med:.4g}"
            status = "✅ submitted" if submit else "🧪 dry run"
            lines.append(f"| {status} | {link} | {str(pred)[:120]} | ${r.price_estimate or 0:.3f} |")
        elif isinstance(r, BudgetExceeded):
            lines.append(f"| ⏭️ budget | {link} | — | — |")
        else:
            n = state.failures(q.id_of_question)
            if n >= 2:
                persistent_failures += 1
            msg = str(r).replace("\n", " ").replace("|", "/")[:150]
            lines.append(f"| ❌ failed ({n}x) | {link} | {type(r).__name__}: {msg} | — |")
    for q in given_up:
        persistent_failures += 1
        lines.append(f"| 🛑 given up | [{(q.question_text or '')[:80]}]({q.page_url}) | needs a human look | — |")
    if not questions and not given_up:
        lines.append("| ℹ️ | no new open questions | | |")

    est_total = sum(r.price_estimate or 0 for r in results if isinstance(r, ForecastReport))
    lines.append("")
    lines.append(f"Estimated LLM cost this run: **${est_total:.3f}**")
    if usage_before and usage_after:
        spent = (usage_after.get("usage") or 0) - (usage_before.get("usage") or 0)
        lines.append(
            f"OpenRouter actual spend this run: **${spent:.3f}** · account balance: "
            f"{_fmt_usd(usage_after.get('account_balance'))} · key limit left: "
            f"{_fmt_usd(usage_after.get('limit_remaining'))}"
        )
    low_credit = False
    u = usage_after or {}
    balances = [v for v in (u.get("account_balance"), u.get("limit_remaining")) if isinstance(v, (int, float))]
    remaining = min(balances) if balances else None
    if isinstance(remaining, (int, float)) and remaining < LOW_CREDIT_USD:
        low_credit = True
        lines.append(
            f"🚨 OpenRouter credit almost empty (${remaining:.2f} left). New questions will fail "
            "until you top up at https://openrouter.ai/settings/credits"
        )
    if fetch_errors:
        lines.append("")
        lines.append("Fetch errors: " + "; ".join(fetch_errors))
    if state.pending_comments:
        lines.append(f"⚠️ {len(state.pending_comments)} comment(s) still pending retry.")

    summary = "\n".join(lines)
    print("\n" + summary + "\n")
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "summary.md").write_text(summary)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(summary + "\n")

    # Non-zero exit (→ GitHub e-mails you) only for problems that need attention,
    # not for one-off hiccups that the next run will retry.
    # A not-yet-existing tournament slug is expected; only alarm if EVERY fetch failed.
    all_fetches_failed = bool(tournaments) and len(fetch_errors) == len(tournaments)
    return 1 if (persistent_failures or all_fetches_failed or low_credit) else 0


if __name__ == "__main__":
    sys.exit(main())
