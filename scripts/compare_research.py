"""
Research-source comparison (no forecasting, nothing submitted).
For each open question in the bot-testing-area, run the current researcher and a
candidate researcher on the same prompt and save both outputs + costs to logs/.

  uv run python scripts/compare_research.py
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import dotenv  # noqa: E402

dotenv.load_dotenv()
from bot_helpers import silence_noisy_dependencies  # noqa: E402

silence_noisy_dependencies()
from forecasting_tools import MetaculusClient  # noqa: E402
from forecasting_tools.ai_models.resource_managers.monetary_cost_manager import MonetaryCostManager  # noqa: E402

import run_bot  # noqa: E402
from config import Settings  # noqa: E402
from debate_bot import DebateBot  # noqa: E402

CANDIDATES = {
    "luna_native_high": dict(RESEARCH_MODEL="openrouter/openai/gpt-6-luna", RESEARCH_NATIVE_SEARCH="true", SEARCH_CONTEXT="high"),
    "sol_native_medium": dict(RESEARCH_MODEL="openrouter/openai/gpt-6.2-sol", RESEARCH_NATIVE_SEARCH="true", SEARCH_CONTEXT="medium"),
}


async def run_one(name: str, env: dict, question) -> dict:
    os.environ.update(env)
    researcher = DebateBot._make_researcher(Settings())
    prompt = DebateBot._get_research_prompt(question, researcher)
    started = time.time()
    with MonetaryCostManager() as cm:
        try:
            text = await researcher.invoke(prompt)
            err = None
        except Exception as e:  # keep going
            text, err = "", f"{type(e).__name__}: {e}"
    return {"source": name, "seconds": round(time.time() - started, 1), "cost": cm.current_usage,
            "chars": len(text), "error": err, "text": text}


async def main() -> None:
    run_bot.register_fallback_prices(Settings())
    qs = MetaculusClient().get_all_open_questions_from_tournament("bot-testing-area")
    out_dir = Path("logs") / "research-compare" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for q in qs:
        results = []
        for name, env in CANDIDATES.items():  # sequential: avoids new-account rate limits
            results.append(await run_one(name, env, q))
        rec = {"question": q.question_text, "url": q.page_url,
               "resolution_criteria": q.resolution_criteria, "results": results}
        (out_dir / f"q{q.id_of_question}.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False, default=str))
        summary.append({"q": q.question_text[:70], **{r["source"]: {"chars": r["chars"], "cost": r["cost"], "err": r["error"]} for r in results}})
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    asyncio.run(main())
