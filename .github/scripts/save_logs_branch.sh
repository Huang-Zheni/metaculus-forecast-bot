#!/usr/bin/env bash
# Append logs/ and state/ to the `${LOG_BRANCH:-bot-logs}` branch (kept separate from your code).
# Uses a temporary git index, so the checked-out code is never touched.
set -uo pipefail
[ -d logs ] || [ -d state ] || { echo "nothing to save"; exit 0; }
git config user.name "forecast-bot"
git config user.email "forecast-bot@users.noreply.github.com"
export GIT_INDEX_FILE="$(mktemp -u)"
for attempt in 1 2 3; do
  rm -f "$GIT_INDEX_FILE"
  PARENT=()
  if git fetch -q --depth 1 origin ${LOG_BRANCH:-bot-logs} 2>/dev/null; then
    git read-tree FETCH_HEAD
    PARENT=(-p FETCH_HEAD)
  else
    git read-tree --empty
  fi
  # add only paths that exist: a missing path makes git add abort and commit nothing
  for p in logs state; do [ -e "$p" ] && git add -f --ignore-removal -- "$p"; done
  TREE=$(git write-tree)
  if [ ${#PARENT[@]} -gt 0 ] && [ "$TREE" = "$(git rev-parse FETCH_HEAD^{tree})" ]; then
    echo "nothing new to save"; exit 0
  fi
  COMMIT=$(git commit-tree "$TREE" "${PARENT[@]}" -m "forecast logs: run ${GITHUB_RUN_ID:-local}")
  if git push -q origin "$COMMIT:refs/heads/${LOG_BRANCH:-bot-logs}"; then
    echo "saved logs to ${LOG_BRANCH:-bot-logs} ($COMMIT)"; exit 0
  fi
  sleep $((attempt * 5))
done
echo "::warning::could not push logs to ${LOG_BRANCH:-bot-logs} branch (they are still in the run's artifact)"
