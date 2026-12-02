#!/usr/bin/env bash
# Bonus, asynchronous loop: keep the laptop and Param Rudra in step while both run.
#   push  laptop -> Rudra : new rollout chunks (data/async/rollouts)
#   pull  Rudra -> laptop : new policy versions (data/async/policies; adapters only, the laptop converts to GGUF)
#
#   bash scripts/async_sync.sh <user>@<rudra-login>:~/rl-final [seconds between syncs, default 60]
# Needs ssh keys to the login node.  Stop with Ctrl-C.
set -euo pipefail
REMOTE="${1:?usage: async_sync.sh user@host:/path/to/repo [interval]}"
EVERY="${2:-60}"
cd "$(dirname "$0")/.."
mkdir -p data/async/rollouts data/async/policies
while true; do
  rsync -a --exclude tmp --exclude '.tasks_*' data/async/rollouts/ "$REMOTE/data/async/rollouts/" || echo "push failed"
  rsync -a --exclude '*.gguf' "$REMOTE/data/async/policies/" data/async/policies/ || echo "pull failed"
  echo "$(date +%T) synced: $(ls data/async/rollouts | grep -c '^chunk_.*\.jsonl$' || true) chunks, latest $(cat data/async/policies/LATEST 2>/dev/null || echo 0)"
  sleep "$EVERY"
done
