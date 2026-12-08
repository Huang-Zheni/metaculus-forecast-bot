"""
ACX 2027 entry point.

  uv run python -m acx.run_acx                 # forecast new questions, check coverage, report, notify
  uv run python -m acx.run_acx --mode check    # coverage check + report only (no LLM spend)
  uv run python -m acx.run_acx --mode url --url https://www.metaculus.com/questions/12345/ --dry-run
  add --dry-run to do everything except submitting / notifying.

Exit code 1 (→ GitHub marks the run red and e-mails you) only when something needs
a human: a contest question still has no forecast close to the snapshot, a question
was given up after repeated failures, or the contest budget ran out with questions
still missing. Before the contest opens, runs are quiet no-ops.
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import run_bot  # loads .env and silences noisy deps (same as the main bot)
from forecasting_tools import ForecastReport, MetaculusClient, MetaculusQuestion

from acx.bot import AcxBot
from acx.config import LEDGER_PATH, STATE_PATH, AcxSettings, core_settings
from acx.ledger import Ledger
from acx.report import Coverage, IssueNotifier, build_report, decide_notifications
from debate_bot import BudgetExceeded
from state import BotState

logger = logging.getLogger("acx")

MAX_PLAUSIBLE_QUESTIONS = 120  # ~35 questions; group questions unpack into a few more


def fetch_contest_questions(client: MetaculusClient, tournament: str) -> list[MetaculusQuestion]:
    """All open questions of the contest, paged, and only those really tagged with it."""
    qs = run_bot.fetch_all_pages(client, tournament)
    if not str(tournament).isdigit():
        t = tournament.lower()
        kept = [q for q in qs if t in {s.lower() for s in (q.tournament_slugs or [])}]
        if len(kept) != len(qs):
            logger.warning(f"{tournament}: dropped {len(qs) - len(kept)} question(s) not tagged with it")
        qs = kept
    if len(qs) > MAX_PLAUSIBLE_QUESTIONS:
        raise RuntimeError(f"{tournament}: {len(qs)} open questions is implausible — refusing to forecast.")
    return qs


def resolve_tournament(client: MetaculusClient, acx: AcxSettings) -> tuple[str, list[MetaculusQuestion]]:
    """First candidate slug that exists and has questions; raises if every candidate errored."""
    errors, missing = [], 0
    for t in acx.tournament_candidates:
        try:
            qs = fetch_contest_questions(client, t)
        except Exception as e:
            if "does not exist" in str(e):
                missing += 1
            else:
                errors.append(f"{t}: {str(e)[:200]}")
            continue
        if qs:
            return t, qs
    if errors and missing + len(errors) == len(acx.tournament_candidates):
        raise RuntimeError("; ".join(errors))  # real API problem, not "not created yet"
    logger.info(f"None of {acx.tournament_candidates} exists or has open questions yet.")
    return acx.tournament_candidates[0], []


def coverage_of(questions: list[MetaculusQuestion]) -> Coverage:
    return Coverage(open_questions=[
        {"id": q.id_of_question, "title": q.question_text, "url": q.page_url, "forecasted": bool(q.already_forecasted)}
        for q in questions
    ])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["run", "check", "url"], default="run")
    ap.add_argument("--url", help="question URL for --mode url (e.g. a practice question)")
    ap.add_argument("--dry-run", action="store_true", help="do everything except submitting and notifying")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    acx = AcxSettings()
    settings = core_settings(acx)
    now = datetime.now(timezone.utc)

    if settings.paused:
        print("⏸️  BOT_PAUSED is true — nothing to do.")
        return 0
    if acx.active_until and now > acx.active_until and args.mode != "url":
        print(f"ACX contest window ended ({acx.active_until:%Y-%m-%d}); nothing to do.")
        return 0
    problems = run_bot.check_env(settings)
    if problems:
        for p in problems:
            print(f"❌ {p}")
        return 1
    run_bot.register_fallback_prices(settings)

    submit = not args.dry_run
    run_id = now.strftime("%Y-%m-%d/%H%M%S")
    log_dir = Path("logs") / "acx" / run_id
    state = BotState(Path(STATE_PATH))
    ledger = Ledger(Path(LEDGER_PATH))
    bot = AcxBot(acx=acx, state=state, ledger=ledger, log_dir=log_dir, submit=submit)
    client = bot.metaculus_client
    hours = acx.hours_to_deadline(now)
    urgent = hours is not None and 0 < hours <= acx.alert_hours
    after_snapshot = hours is not None and hours <= 0

    if submit and state.pending_comments:
        bot.retry_pending_comments()

    # ------------------------------------------------------------ questions --
    if args.mode == "url":
        if not args.url:
            print("--url is required for --mode url")
            return 1
        questions = [client.get_question_by_url(args.url)]
        contest_qs: list[MetaculusQuestion] = []
    else:
        try:
            slug, contest_qs = resolve_tournament(client, acx)
            acx = dataclasses.replace(acx, tournament=slug)
        except Exception as e:
            logger.error(f"Could not fetch {acx.tournament}: {e}")
            contest_qs = []
            if urgent:
                print(f"❌ Could not fetch the contest questions {hours:.0f}h before the snapshot: {e}")
                return 1
        if not contest_qs:
            print(f"ℹ️  No open questions in '{acx.tournament}' yet (contest not open, or slug wrong). Nothing to do.")
            if urgent:
                print("❌ …but the snapshot is close. Check ACX_TOURNAMENT is the right slug!")
                return 1
            return 0
        questions = [] if args.mode == "check" else [q for q in contest_qs if not q.already_forecasted]
        if after_snapshot:
            logger.info("Snapshot has passed: forecasts no longer count for the contest; not forecasting.")
            questions = []

    # Questions given up after repeated failures are retried anyway near the snapshot,
    # in the cheap single-call mode, rather than left blank.
    given_up = [q for q in questions if state.failures(q.id_of_question) >= settings.max_attempts_per_question]
    if urgent:
        for q in given_up:
            state.attempts[str(q.id_of_question)] = settings.full_attempts_before_fallback
        given_up = []
    gid = {q.id_of_question for q in given_up}
    questions = [q for q in questions if q.id_of_question not in gid]

    bot.skip_previously_forecasted_questions = False  # filtered above
    results: list = []
    if questions:
        logger.info(f"Forecasting {len(questions)} ACX question(s).")
        results = asyncio.run(bot.forecast_questions(questions, return_exceptions=True))
    state.save()
    ledger.save()

    newly_submitted = sum(1 for r in results if isinstance(r, ForecastReport)) if submit else 0
    failed = [(q, r) for q, r in zip(questions, results) if not isinstance(r, ForecastReport)]

    # ------------------------------------------------------------- coverage --
    if args.mode == "url":
        coverage = coverage_of([])
    else:
        try:
            coverage = coverage_of(fetch_contest_questions(client, acx.tournament))
        except Exception as e:
            logger.error(f"Coverage re-check failed: {e}")
            coverage = coverage_of(contest_qs)

    report = build_report(acx, ledger, coverage)
    lines = [f"## ACX run {run_id} UTC ({args.mode}{', DRY RUN' if not submit else ''})", ""]
    if results:
        lines.append(f"This run: {newly_submitted if submit else len(results) - len(failed)} forecast(s) "
                     f"{'submitted' if submit else 'produced (dry run)'}, {len(failed)} failed.")
        for q, r in failed:
            tag = "budget" if isinstance(r, BudgetExceeded) or "budget" in str(r).lower() else type(r).__name__
            lines.append(f"- ❌ [{(q.question_text or '')[:80]}]({q.page_url}) — {tag}: {str(r)[:150]}")
    for q in given_up:
        lines.append(f"- 🛑 given up after repeated failures: [{(q.question_text or '')[:80]}]({q.page_url})")
    summary = "\n".join(lines) + "\n\n" + report
    print("\n" + summary)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "summary.md").write_text(summary)
    Path("logs/acx").mkdir(parents=True, exist_ok=True)
    Path("logs/acx/report.md").write_text(report)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(summary + "\n")

    # -------------------------------------------------------- notifications --
    if submit and args.mode != "url":
        notifier = IssueNotifier()
        for event in decide_notifications(acx, ledger, coverage, newly_submitted, now):
            if event == "new_submissions":
                body = f"✅ 這次執行新提交了 {newly_submitted} 題。\n\n" + report
            elif event == "missing_alert":
                body = (f"🚨 距離拍照截止還有 {hours:.0f} 小時，還有 {len(coverage.missing)} 題沒有提交！"
                        "機器人會每小時重試；如果一直失敗，請到 Actions 看錯誤或手動預測。\n\n" + report)
            else:
                body = "📋 **拍照截止前的最終預測清單**\n\n" + build_report(acx, ledger, coverage, "（截止前最終版）")
            if notifier.post(body):
                ledger.mark_sent(event)
        last = ledger.sent("given_up_alert")
        if given_up and (last is None or (now - last).total_seconds() >= 24 * 3600):
            names = "\n".join(f"- [{q.question_text}]({q.page_url})" for q in given_up)
            if notifier.post(f"🛑 以下題目連續失敗 {settings.max_attempts_per_question} 次，暫停重試"
                             f"（距離拍照截止 {acx.alert_hours:.0f} 小時內會自動再試）：\n{names}"):
                ledger.mark_sent("given_up_alert")
        ledger.save()

    needs_human = bool(given_up) or (urgent and bool(coverage.missing))
    return 1 if needs_human else 0


if __name__ == "__main__":
    sys.exit(main())
