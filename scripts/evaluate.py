"""
Score our own past forecasts once questions resolve (no LLM calls, no cost).

Reads every trace in ./bot-logs-data/logs/**.json (the bot-logs branch, checked out
by the workflow), looks up each question's resolution on Metaculus and writes
logs/reports/evaluation_<date>.md with:
  - binary: log score & Brier of the FINAL forecast vs the forecaster's DRAFT
    (median of chain drafts) -> tells us whether the critic step helps;
  - multiple choice: probability we gave to the actual outcome;
  - numeric/date: whether the outcome fell inside our 10-90% range.
Usage:  uv run python scripts/evaluate.py [path-to-logs-dir]
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import dotenv  # noqa: E402

dotenv.load_dotenv()
from bot_helpers import silence_noisy_dependencies  # noqa: E402

silence_noisy_dependencies()
from forecasting_tools import MetaculusClient  # noqa: E402


def load_traces(root: Path) -> dict[int, dict]:
    """Latest successful, really-submitted trace per question id (skip dry runs / practice)."""
    best: dict[int, dict] = {}
    for f in sorted(root.rglob("*_ok.json")):
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        if not d.get("submitted") or "bot-testing-area" in (d.get("tournaments") or []):
            continue
        qid = d.get("question_id")
        if qid is not None:
            best[qid] = d
    return best


def log_score(p_true: float) -> float:
    return math.log(max(min(p_true, 1 - 1e-9), 1e-9))


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("bot-logs-data/logs")
    traces = load_traces(root)
    client = MetaculusClient()
    rows_b, rows_mc, rows_num, pending = [], [], [], 0
    for qid, t in traces.items():
        try:
            q = client.get_question_by_url(t["url"])
        except Exception as e:
            print(f"skip {t['url']}: {e}")
            continue
        res = q.resolution_string
        if res is None or res in ("annulled", "ambiguous"):
            pending += res is None
            continue
        title = (t.get("title") or "")[:70]
        if t["type"] == "BinaryQuestion" and res in ("yes", "no"):
            y = res == "yes"
            final = float(t["final_prediction"])
            drafts = [c.get("draft_prob_regex") for c in t.get("chains", []) if c.get("draft_prob_regex") is not None]
            draft = median(drafts) if drafts else None
            pt = lambda p: p if y else 1 - p  # noqa: E731
            rows_b.append((title, res, final, draft, log_score(pt(final)),
                           log_score(pt(draft)) if draft is not None else None,
                           (final - y) ** 2))
        elif t["type"] == "MultipleChoiceQuestion" and isinstance(t.get("final_prediction"), dict):
            p = t["final_prediction"].get(res)
            if p is not None:
                rows_mc.append((title, res, p, log_score(p)))
        elif t["type"] in ("NumericQuestion", "DiscreteQuestion", "DateQuestion"):
            pts = dict((round(a, 2), b) for a, b in (t.get("final_prediction") or {}).get("declared_percentiles", []))
            try:
                val = float(res) if t["type"] != "DateQuestion" else datetime.fromisoformat(res.replace("Z", "+00:00")).timestamp()
            except Exception:
                continue
            lo, hi = pts.get(0.1), pts.get(0.9)
            inside = lo is not None and hi is not None and lo <= val <= hi
            rows_num.append((title, res, lo, hi, inside))

    out = [f"# Self-evaluation {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC", "",
           f"Questions with real forecasts: {len(traces)} · resolved & scored: "
           f"{len(rows_b) + len(rows_mc) + len(rows_num)} · still open: {pending}", ""]
    if rows_b:
        n = len(rows_b)
        lf = sum(r[4] for r in rows_b) / n
        with_d = [r for r in rows_b if r[5] is not None]
        out += ["## Binary", f"Average log score (final): **{lf:.3f}** · Brier: {sum(r[6] for r in rows_b)/n:.3f} (n={n})"]
        if with_d:
            ld = sum(r[5] for r in with_d) / len(with_d)
            lf2 = sum(r[4] for r in with_d) / len(with_d)
            verdict = "critic HELPED" if lf2 > ld else "critic did NOT help"
            out.append(f"Draft vs final on same {len(with_d)} questions: draft {ld:.3f} → final {lf2:.3f} → **{verdict}** (higher is better)")
        out += ["", "| question | outcome | final | draft | log(final) |", "|---|---|---|---|---|"]
        for r in sorted(rows_b, key=lambda r: r[4]):
            out.append(f"| {r[0]} | {r[1]} | {r[2]:.0%} | {'' if r[3] is None else f'{r[3]:.0%}'} | {r[4]:.2f} |")
        out.append("")
    if rows_mc:
        out += ["## Multiple choice", f"Average log score: **{sum(r[3] for r in rows_mc)/len(rows_mc):.3f}** (n={len(rows_mc)})",
                "", "| question | outcome | our prob |", "|---|---|---|"]
        out += [f"| {r[0]} | {r[1]} | {r[2]:.0%} |" for r in sorted(rows_mc, key=lambda r: r[3])]
        out.append("")
    if rows_num:
        hit = sum(r[4] for r in rows_num)
        out += ["## Numeric / date", f"Outcome inside our 10–90% range: **{hit}/{len(rows_num)}** (well-calibrated ≈ 80%)",
                "", "| question | outcome | p10 | p90 | inside |", "|---|---|---|---|---|"]
        out += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {'✅' if r[4] else '❌'} |" for r in rows_num]
    report = "\n".join(out)
    print(report)
    dest = Path("logs") / "reports"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"evaluation_{datetime.now(timezone.utc):%Y%m%d}.md").write_text(report)


if __name__ == "__main__":
    main()
