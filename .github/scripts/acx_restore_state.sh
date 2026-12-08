#!/usr/bin/env bash
# Pull the ACX state files (failure counters, ledger of submissions) from the
# bot-logs branch. Separate files from the main bot's state/state.json, so the
# two workflows never overwrite each other's state.
set -uo pipefail
mkdir -p state
if git fetch -q --depth 1 origin bot-logs 2>/dev/null; then
  for f in acx_state.json acx_ledger.json; do
    git show "FETCH_HEAD:state/$f" > "state/$f" 2>/dev/null || rm -f "state/$f"
  done
fi
echo "ACX state restored: $(ls state/acx_*.json 2>/dev/null | tr '\n' ' ' || true)"
