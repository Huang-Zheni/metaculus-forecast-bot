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


def _write_fetch_debug(api, posts: list[dict], now: datetime) -> None:
    """What the API returned (for diagnosing from the bot-logs branch)."""
    from market_pulse.spec import build_spec
    out = {"fetch": api.fetch_log, "posts": []}
    for p in posts:
        g = p.get("group_of_questions") or {}
        try:
            k = build_spec(p).kind
        except Exception as e:  # noqa: BLE001
            k = f"error {e!r}"
        out["posts"].append({"id": p.get("id"), "title": (p.get("title") or "")[:80], "status": p.get("status"),
                             "kind": k, "n_sub": len(g.get("questions") or []),
                             "group_rc_len": len(g.get("resolution_criteria") or ""),
                             "sub_status": sorted({q.get("status") for q in g.get("questions") or []} - {None}),
                             "keys": sorted(g.keys())[:20],
                             "sub0_rc_len": len(((g.get("questions") or [{}])[0]).get("resolution_criteria") or ""),
                             "resolutions": [q.get("resolution") for q in g.get("questions") or []],
                             # can the bot account see the Community Prediction? (needed for MP_CP_BLEND_*)
                             "cp_visible": [bool((((q.get("aggregations") or {}).get("recency_weighted") or {})
                                                  .get("latest") or {}).get("forecast_values"))
                                            for q in g.get("questions") or []]})
    d = Path("logs/market_pulse/fetch") / now.strftime("%Y-%m-%d_%H%M%S")
    d.mkdir(parents=True, exist_ok=True)
    (d / "fetch.json").write_text(json.dumps(out, indent=1, default=str))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--tournament", help="comma-separated slugs (default: MP_TOURNAMENTS)")
    ap.add_argument("--tune", action="store_true", help="with --backtest: try width multipliers")
    ap.add_argument("--fixture", help="JSON file with {'results': [posts]} instead of the API")
    ap.add_argument("--verify-resolutions", action="store_true",
                    help="compare computed vs official 26Q4 resolutions (tests/fixtures/market_pulse_official.json)")
    ap.add_argument("--now", help="pretend current time (ISO, UTC) — for dry runs/tests")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = MPSettings()
    if cfg.paused and not (args.dry_run or args.backtest):
        print("⏸️  MP_PAUSED is true — nothing to do.")
        return 0
    slugs = [s.strip() for s in (args.tournament or cfg.tournaments).split(",") if s.strip()]
    now = datetime.fromisoformat(args.now.replace("Z", "+00:00")) if args.now else datetime.now(timezone.utc)

    if args.verify_resolutions:
        from market_pulse.backtest import verify_resolutions
        cases = json.loads(Path("tests/fixtures/market_pulse_official.json").read_text())["cases"]
        report = verify_resolutions(cases)
        print(report)
        out = Path("logs/market_pulse/verify") / now.strftime("%Y-%m-%d_%H%M%S")
        out.mkdir(parents=True, exist_ok=True)
        (out / "verify.md").write_text(report)
        if os.getenv("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
                f.write(report + "\n")
        return 0

    api = None
    if args.fixture:
        posts = json.loads(Path(args.fixture).read_text())["results"]
    else:
        if not os.getenv("METACULUS_TOKEN"):
            print("❌ METACULUS_TOKEN is missing.")
            return 1
        api = MetaculusAPI()
        if slugs == ["auto"]:
            slugs = api.active_tournaments(now)
            logging.info(f"active Market Pulse tournaments: {slugs}")
        statuses = ("open", "closed", "resolved") if args.backtest else ("open",)
        posts = []
        for s in slugs:
            try:
                got = api.tournament_posts(s, statuses)
            except Exception as e:  # noqa: BLE001 — one bad slug must not stop the others
                logging.error(f"{s}: fetch failed: {e}")
                api.fetch_log.append({"slug": s, "error": repr(e)[:300]})
                got = []
            logging.info(f"{s}: {len(got)} post(s)")
            posts += got
        _write_fetch_debug(api, posts, now)

    if args.backtest:
        from market_pulse.backtest import backtest
        rows, report = backtest(posts, cfg)
        if args.tune:
            from market_pulse.backtest import tune
            report += "\n\n" + tune(posts, cfg)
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
