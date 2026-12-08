"""
The forecast list (Traditional Chinese, Markdown) and GitHub-issue notifications.

Notifications go to one issue in this repo ("ACX 2027 預測清單"); GitHub e-mails the
repo owner for every new comment, so nothing depends on anyone watching Actions.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone

import requests

from acx.config import AcxSettings
from acx.ledger import Ledger

logger = logging.getLogger(__name__)

ISSUE_TITLE = "ACX 2027 預測清單（機器人自動更新）"

TYPE_ZH = {
    "BinaryQuestion": "是非",
    "MultipleChoiceQuestion": "多選",
    "NumericQuestion": "數值",
    "DateQuestion": "日期",
}


@dataclass
class Coverage:
    """Which open contest questions our account has a standing forecast on."""
    open_questions: list[dict] = field(default_factory=list)  # {id, title, url, forecasted}

    @property
    def missing(self) -> list[dict]:
        return [q for q in self.open_questions if not q["forecasted"]]

    @property
    def total(self) -> int:
        return len(self.open_questions)


def _fmt_time(dt: datetime | None) -> str:
    if dt is None:
        return "尚未公布（請設定 ACX_SNAPSHOT_DEADLINE）"
    tw = dt.astimezone(timezone.utc).timestamp() + 8 * 3600
    return datetime.fromtimestamp(tw, tz=timezone.utc).strftime("%Y-%m-%d %H:%M") + "（台灣時間）"


def build_report(acx: AcxSettings, ledger: Ledger, coverage: Coverage, title_suffix: str = "") -> str:
    now = datetime.now(timezone.utc)
    hours = acx.hours_to_deadline(now)
    lines = [f"# ACX 2027 預測清單{title_suffix}", ""]
    lines.append(f"- 更新時間：{_fmt_time(now)}")
    lines.append(f"- 比賽：https://www.metaculus.com/tournament/{acx.tournament}/")
    lines.append(f"- 拍照截止：{_fmt_time(acx.snapshot_deadline)}"
                 + (f"，還剩 {hours:.0f} 小時" if hours is not None and hours > 0 else ""))
    covered = coverage.total - len(coverage.missing)
    lines.append(f"- 提交狀況：開放中的 {coverage.total} 題裡，已提交 **{covered}** 題"
                 + ("，全部完成 ✅" if coverage.total and not coverage.missing else ""))
    lines.append(f"- 累計 LLM 花費：約 ${ledger.total_cost_usd:.2f}（上限 ${acx.max_total_cost_usd:.0f}）")
    if coverage.missing:
        lines.append("")
        lines.append("## ⚠️ 還沒提交的題目")
        for q in coverage.missing:
            lines.append(f"- [{q['title']}]({q['url']})")

    # Order: the contest's open questions first (in API order), then anything else recorded.
    order = [str(q["id"]) for q in coverage.open_questions]
    order += [k for k in ledger.questions if k not in order]
    rows = [(k, ledger.questions[k]) for k in order if k in ledger.questions]
    if rows:
        lines += ["", "## 總表", "", "| # | 題目 | 類型 | 我們的預測 | 各鏈預測 |", "|---|---|---|---|---|"]
        for i, (_, e) in enumerate(rows, 1):
            agg = e.get("aggregation") or {}
            chains = ""
            if agg.get("chain_probs"):
                chains = "、".join(f"{p:.0%}" for p in agg["chain_probs"])
            status = "" if e.get("submitted") else "（試跑，未提交）"
            title = (e.get("title") or "").replace("|", "/")
            lines.append(
                f"| {i} | [{title}]({e.get('url')}) | {TYPE_ZH.get(e.get('type'), e.get('type'))} "
                f"| **{e.get('forecast_text')}**{status} | {chains} |"
            )
        lines += ["", "## 每題理由"]
        for i, (_, e) in enumerate(rows, 1):
            lines += ["", f"### {i}. {e.get('title')}", f"預測：**{e.get('forecast_text')}**", ""]
            lines.append(e.get("summary_zh") or "（中文摘要產生失敗，以下是英文原文節錄）")
            notes = [n for n in e.get("calibration_notes") or [] if n]
            if notes:
                lines.append("")
                lines.append("校準調整：" + "；".join(notes))
            if not e.get("summary_zh"):
                lines += ["", "> " + (e.get("rationale_en") or "")[:1500].replace("\n", "\n> ")]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------- GitHub issue --
class IssueNotifier:
    def __init__(self, token: str | None = None, repo: str | None = None) -> None:
        self.token = token or os.getenv("GITHUB_TOKEN")
        self.repo = repo or os.getenv("GITHUB_REPOSITORY")

    @property
    def enabled(self) -> bool:
        return bool(self.token and self.repo)

    def _h(self) -> dict:
        return {"Authorization": f"Bearer {self.token}", "Accept": "application/vnd.github+json"}

    def _issue_number(self) -> int:
        api = f"https://api.github.com/repos/{self.repo}/issues"
        r = requests.get(api, headers=self._h(), params={"state": "open", "per_page": 100}, timeout=20)
        r.raise_for_status()
        for it in r.json():
            if it.get("title") == ISSUE_TITLE and "pull_request" not in it:
                return int(it["number"])
        r = requests.post(api, headers=self._h(), timeout=20, json={
            "title": ISSUE_TITLE,
            "body": "ACX 2027 機器人會在這裡留言：開賽後的提交結果、截止前的缺漏警告、最終預測清單。",
        })
        r.raise_for_status()
        return int(r.json()["number"])

    def post(self, body: str) -> bool:
        if not self.enabled:
            logger.info("GitHub notifier not configured (GITHUB_TOKEN / GITHUB_REPOSITORY); skipping.")
            return False
        try:
            n = self._issue_number()
            # GitHub comments are limited to 65,536 characters.
            if len(body) > 60000:
                body = body[:60000] + "\n\n…（太長被截斷，完整版在 bot-logs 分支的 logs/acx/report.md）"
            r = requests.post(
                f"https://api.github.com/repos/{self.repo}/issues/{n}/comments",
                headers=self._h(), json={"body": body}, timeout=20,
            )
            r.raise_for_status()
            return True
        except Exception as e:
            logger.error(f"Could not post GitHub notification: {e}")
            return False


def decide_notifications(
    acx: AcxSettings, ledger: Ledger, coverage: Coverage, newly_submitted: int, now: datetime | None = None
) -> list[str]:
    """Which notification events are due this run (pure; easy to test)."""
    now = now or datetime.now(timezone.utc)
    hours = acx.hours_to_deadline(now)
    events: list[str] = []
    if newly_submitted > 0:
        events.append("new_submissions")
    if coverage.missing and hours is not None and 0 < hours <= acx.alert_hours:
        last = ledger.sent("missing_alert")
        if last is None or (now - last).total_seconds() >= 6 * 3600:
            events.append("missing_alert")
    if (
        hours is not None and 0 < hours <= acx.final_report_hours
        and coverage.total > 0 and ledger.sent("final_report") is None
    ):
        events.append("final_report")
    return events
