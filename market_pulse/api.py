"""
Thin Metaculus API client for Market Pulse (raw JSON, because the group
structure — labels, per-subquestion spot_scoring_time, cdf size — matters here).

  GET  /api/posts/?tournaments=<slug>&statuses=open   group posts incl. subquestions
  POST /api/questions/forecast/                       list of {question, continuous_cdf}
                                                      → all open subquestions of a group in ONE request
  POST /api/comments/create/                          private reasoning comment
"""
from __future__ import annotations

import logging
import os
import time

import requests

logger = logging.getLogger(__name__)
BASE = os.getenv("METACULUS_API_BASE", "https://www.metaculus.com/api")


class MetaculusAPI:
    def __init__(self, token: str | None = None, timeout: int = 30) -> None:
        self.token = token or os.getenv("METACULUS_TOKEN", "")
        self.timeout = timeout
        self.fetch_log: list[dict] = []  # diagnostics, written to the run logs

    @property
    def _headers(self) -> dict:
        return {"Authorization": f"Token {self.token}", "Accept": "application/json"}

    def _req(self, method: str, url: str, **kw) -> requests.Response:
        for k in range(4):
            r = requests.request(method, url, headers=self._headers, timeout=self.timeout, **kw)
            if r.status_code == 429 or r.status_code >= 500:
                wait = float(r.headers.get("Retry-After", 5 * (k + 1)))
                logger.warning(f"{method} {url} → {r.status_code}; retry in {wait}s")
                time.sleep(min(wait, 60))
                continue
            return r
        return r

    def tournament_posts(self, slug: str, statuses=("open",)) -> list[dict]:
        posts, offset = [], 0
        while True:
            params = [("tournaments", slug), ("limit", 100), ("offset", offset),
                      ("with_cp", "true"), ("include_descriptions", "true")]
            params += [("statuses", s) for s in statuses]
            r = self._req("GET", f"{BASE}/posts/", params=params)
            entry = {"slug": slug, "offset": offset, "http": r.status_code}
            self.fetch_log.append(entry)
            if r.status_code in (400, 404):  # unknown / not-yet-created tournament
                entry["body"] = r.text[:300]
                break
            r.raise_for_status()
            js = r.json()
            batch = js.get("results", [])
            entry["raw"] = len(batch)
            # The API ignores unknown tournament slugs on some versions: keep only
            # posts that really belong to this tournament.
            for p in batch:
                proj = p.get("projects") or {}
                slugs = {t.get("slug") for t in proj.get("tournament", [])} | {
                    t.get("slug") for t in proj.get("question_series", [])}
                if slug in slugs or str(slug).isdigit():
                    posts.append(p)
            entry["kept"] = len(posts)
            if not js.get("next") or not batch:
                break
            offset += len(batch)
            if offset > 1000:
                break
        return [self.post_detail(p) for p in posts]

    def post_detail(self, post: dict) -> dict:
        """
        The list endpoint omits descriptions/resolution criteria and resolutions of
        group sub-questions; the detail endpoint has them. Falls back to the list entry.
        """
        if not post.get("group_of_questions"):
            return post
        r = self._req("GET", f"{BASE}/posts/{post['id']}/", params={"with_cp": "true"})
        self.fetch_log.append({"detail": post["id"], "http": r.status_code})
        if r.status_code != 200:
            return post
        try:
            return r.json()
        except ValueError:
            return post

    def active_tournaments(self, now, prefix: str = "market-pulse") -> list[str]:
        """
        Slugs of Market Pulse tournaments that have not closed yet (so a new quarter
        is picked up without anyone confirming its slug). Falls back to the naming
        pattern market-pulse-<yy>q<n> for this and next quarter.
        """
        slugs: list[str] = []
        try:
            r = self._req("GET", f"{BASE}/projects/tournaments/")
            self.fetch_log.append({"tournament_list": r.status_code})
            if r.status_code == 200:
                js = r.json()
                items = js if isinstance(js, list) else js.get("results", [])
                for t in items:
                    slug = (t.get("slug") or "")
                    close = t.get("close_date") or t.get("forecasting_end_date")
                    if not slug.startswith(prefix):
                        continue
                    if close:
                        from datetime import datetime
                        if datetime.fromisoformat(close.replace("Z", "+00:00")) < now:
                            continue
                    slugs.append(slug)
        except Exception as e:  # noqa: BLE001
            self.fetch_log.append({"tournament_list_error": repr(e)[:200]})
        if not slugs:
            q = (now.month - 1) // 3 + 1
            nq = q % 4 + 1
            ny = now.year + (1 if q == 4 else 0)
            slugs = [f"{prefix}-{now.year % 100}q{q}", f"{prefix}-{ny % 100}q{nq}"]
        return sorted(set(slugs))

    def post_forecasts(self, forecasts: list[dict]) -> None:
        """forecasts: [{"question": id, "continuous_cdf": [...]}, ...] — one atomic request."""
        payload = [{"source": "api", **f} for f in forecasts]
        r = self._req("POST", f"{BASE}/questions/forecast/", json=payload)
        if r.status_code >= 400:
            raise RuntimeError(f"forecast POST failed {r.status_code}: {r.text[:500]}")

    def post_private_comment(self, post_id: int, text: str) -> None:
        r = self._req("POST", f"{BASE}/comments/create/", json={
            "on_post": post_id, "text": text, "is_private": True, "included_forecast": True})
        if r.status_code >= 400:
            raise RuntimeError(f"comment POST failed {r.status_code}: {r.text[:300]}")
