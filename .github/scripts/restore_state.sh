#!/usr/bin/env bash
# Pull state/state.json (failure counters, pending comments) from the bot-logs branch.
set -uo pipefail
mkdir -p state
if git fetch -q --depth 1 origin bot-logs 2>/dev/null; then
  git show FETCH_HEAD:state/state.json > state/state.json 2>/dev/null || rm -f state/state.json
fi
echo "state restored: $( [ -f state/state.json ] && echo yes || echo 'none (fresh start)')"
