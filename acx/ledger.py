"""
Compact record of everything the ACX bot submitted (state/acx_ledger.json, saved to
the bot-logs branch like the main bot's state). The final forecast list is built
from it, so it never depends on digging through per-run log folders.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class Ledger:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.questions: dict[str, dict[str, Any]] = {}
        self.total_cost_usd: float = 0.0
        self.notifications: dict[str, str] = {}  # event key -> ISO time sent
        self.load()

    def load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text())
            self.questions = data.get("questions", {})
            self.total_cost_usd = float(data.get("total_cost_usd", 0.0))
            self.notifications = data.get("notifications", {})
        except Exception as e:  # a corrupt ledger must never stop forecasting
            logger.error(f"Could not read ledger {self.path}: {e}. Starting fresh.")

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "total_cost_usd": round(self.total_cost_usd, 4),
            "notifications": self.notifications,
            "questions": self.questions,
        }, indent=2, ensure_ascii=False, default=str))
        tmp.replace(self.path)

    def add_cost(self, usd: float) -> None:
        self.total_cost_usd += float(usd or 0.0)

    def record(self, question_id: Any, entry: dict[str, Any]) -> None:
        entry = dict(entry)
        entry["recorded_utc"] = datetime.now(timezone.utc).isoformat()
        prev = self.questions.get(str(question_id))
        if prev and prev.get("submitted") and not entry.get("submitted"):
            return  # never let a dry run overwrite a real submission
        self.questions[str(question_id)] = entry

    # notification bookkeeping ------------------------------------------------
    def sent(self, key: str) -> datetime | None:
        v = self.notifications.get(key)
        return datetime.fromisoformat(v) if v else None

    def mark_sent(self, key: str) -> None:
        self.notifications[key] = datetime.now(timezone.utc).isoformat()
