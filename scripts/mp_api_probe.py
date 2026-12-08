"""Temporary diagnostic: what does the bot token see for a Market Pulse group post?"""
import json, os, sys
from pathlib import Path
import requests

pid = int(sys.argv[1]) if len(sys.argv) > 1 else 46012
base = "https://www.metaculus.com/api"
tok = os.environ["METACULUS_TOKEN"]
out = {}
variants = {
    "plain": {},
    "accept_lang_en": {"Accept-Language": "en"},
    "browser_ua": {"User-Agent": "Mozilla/5.0", "Accept-Language": "en-US,en;q=0.9"},
}
for name, extra in variants.items():
    for url in (f"{base}/posts/{pid}/", f"{base}/posts/{pid}/?include_descriptions=true"):
        r = requests.get(url, headers={"Authorization": f"Token {tok}", **extra}, timeout=30)
        try:
            j = r.json(); g = j.get("group_of_questions") or {}
            out[f"{name} {url[-30:]}"] = {"http": r.status_code, "rc": len(g.get("resolution_criteria") or ""),
                "desc": len(g.get("description") or ""), "res": [q.get("resolution") for q in g.get("questions", [])][:3],
                "post_keys": sorted(j.keys())[:40]}
        except Exception as e:
            out[f"{name} {url[-30:]}"] = {"http": r.status_code, "err": repr(e), "body": r.text[:200]}
try:
    from forecasting_tools import MetaculusClient
    qs = MetaculusClient().get_question_by_post_id(pid, group_question_mode="unpack_subquestions")
    q = qs[0] if isinstance(qs, list) else qs
    out["sdk"] = {"rc": len(q.resolution_criteria or ""), "res": q.resolution_string, "bg": len(q.background_info or "")}
except Exception as e:
    out["sdk"] = {"err": repr(e)[:300]}
r = requests.get(f"{base}/users/me/", headers={"Authorization": f"Token {tok}"}, timeout=30)
try:
    me = r.json(); out["me"] = {k: me.get(k) for k in ("id", "username", "is_bot", "is_staff")}
except Exception:
    out["me"] = r.status_code
Path("logs/market_pulse/probe").mkdir(parents=True, exist_ok=True)
Path(f"logs/market_pulse/probe/{pid}.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
