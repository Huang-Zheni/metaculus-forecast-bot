"""
Market Pulse entry point (separate from run_bot.py; shares only the bot account and models).

  uv run python run_market_pulse.py                       # live: forecast/update open sub-questions
  uv run python run_market_pulse.py --dry-run             # everything except submitting
  uv run python run_market_pulse.py --backtest --tournament market-pulse-26q4,market-pulse-26q3
  uv run python run_market_pulse.py --dry-run --tournament market-pulse-26q4 --now 2026-12-06T22:00:00Z
  uv run python run_market_pulse.py --dry-run --fixture tests/fixtures/market_pulse_26q4.json --now ...

Secrets come from the environment only: METACULUS_TOKEN (bot account) and
OPENROUTER_API_KEY (LLM groups / earnings-date lookup).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import dotenv

dotenv.load_dotenv()

from bot_helpers import silence_noisy_dependencies  # noqa: E402

silence_noisy_dependencies()

from market_pulse.api import MetaculusAPI  # noqa: E402
from market_pulse.config import MPSettings  # noqa: E402
from market_pulse.runner import Runner  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--tournament", help="comma-separated slugs (default: MP_TOURNAMENTS)")
    ap.add_argument("--fixture", help="JSON file with {'results': [posts]} instead of the API")
    ap.add_argument("--now", help="pretend current time (ISO, UTC) — for dry runs/tests")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = MPSettings()
    if cfg.paused and not (args.dry_run or args.backtest):
        print("⏸️  MP_PAUSED is true — nothing to do.")
        return 0
    slugs = [s.strip() for s in (args.tournament or cfg.tournaments).split(",") if s.strip()]
    now = datetime.fromisoformat(args.now.replace("Z", "+00:00")) if args.now else datetime.now(timezone.utc)

    api = None
    if args.fixture:
        posts = json.loads(Path(args.fixture).read_text())["results"]
    else:
        if not os.getenv("METACULUS_TOKEN"):
            print("❌ METACULUS_TOKEN is missing.")
            return 1
        api = MetaculusAPI()
        statuses = ("open", "closed", "resolved") if args.backtest else ("open",)
        posts = []
        for s in slugs:
            got = api.tournament_posts(s, statuses)
            logging.info(f"{s}: {len(got)} post(s)")
            posts += got

    if args.backtest:
        from market_pulse.backtest import backtest
        rows, report = backtest(posts, cfg)
        print(report)
        out = Path("logs/market_pulse/backtest") / now.strftime("%Y-%m-%d_%H%M%S")
        out.mkdir(parents=True, exist_ok=True)
        (out / "backtest.md").write_text(report)
        (out / "rows.json").write_text(json.dumps(rows, indent=1, default=str))
        if os.getenv("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
                f.write(report + "\n")
        return 0

    groups = [p for p in posts if p.get("group_of_questions")]
    from market_pulse.data import MarketData
    md = MarketData(as_of=now) if args.now else MarketData()  # --now replays: no data from after it
    runner = Runner(cfg, api, submit=not args.dry_run and not args.fixture and not args.now, now=now, md=md)
    results = runner.run(groups)
    print(runner.summary())
    failed = [r for r in results if r.status == "failed"]
    return 1 if failed and len(failed) == len(results) else 0


if __name__ == "__main__":
    sys.exit(main())
