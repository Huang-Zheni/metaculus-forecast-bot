"""
Small persistent state between scheduled runs (kept in state/state.json, which
the GitHub workflow saves to the `bot-logs` branch after each run).

- attempts:          failed attempts per question → decides fallback / give-up
- pending_comments:  forecasts that were posted but whose comment failed;
                     retried at the start of the next run (comments are required).

If the file is lost, everything still works: counters simply restart at 0.
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

STATE_PATH = Path(os.getenv("BOT_STATE_PATH", "state/state.json"))


class BotState:
    def __init__(self, path: Path = STATE_PATH) -> None:
        self.path = path
        self.attempts: dict[str, int] = {}
        self.pending_comments: dict[str, dict] = {}
        self.load()

    def load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text())
            self.attempts = {str(k): int(v) for k, v in data.get("attempts", {}).items()}
            self.pending_comments = data.get("pending_comments", {})
        except Exception as e:  # corrupt file must never stop the bot
            logger.error(f"Could not read state file {self.path}: {e}. Starting fresh.")

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "updated_utc": datetime.now(timezone.utc).isoformat(),
                    "attempts": self.attempts,
                    "pending_comments": self.pending_comments,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        tmp.replace(self.path)

    # ------------------------------------------------------------------
    def failures(self, question_id: int | None) -> int:
        return self.attempts.get(str(question_id), 0)

    def record_failure(self, question_id: int | None) -> None:
        key = str(question_id)
        self.attempts[key] = self.attempts.get(key, 0) + 1

    def clear(self, question_id: int | None) -> None:
        self.attempts.pop(str(question_id), None)

    def add_pending_comment(self, post_id: int, text: str, page_url: str | None) -> None:
        self.pending_comments[str(post_id)] = {"text": text, "page_url": page_url}

    def remove_pending_comment(self, post_id: int | str) -> None:
        self.pending_comments.pop(str(post_id), None)
