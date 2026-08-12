#!/usr/bin/env bash
set -u

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR" || exit 1

mkdir -p logs
export TMPDIR="/private/tmp"

DURATION_SECONDS="${AUTO_APPLY_DURATION_SECONDS:-14400}"
SLEEP_SECONDS="${AUTO_APPLY_SLEEP_SECONDS:-45}"
END_TS=$(( $(date +%s) + DURATION_SECONDS ))
STAMP="$(date +%Y-%m-%d_%H-%M-%S)"
RUN_LOG="logs/auto_apply_4h_${STAMP}.log"

echo "AUTO_APPLY_START $(date)" >> "$RUN_LOG"
echo "ROOT_DIR=$ROOT_DIR" >> "$RUN_LOG"
echo "DURATION_SECONDS=$DURATION_SECONDS" >> "$RUN_LOG"
echo "SLEEP_SECONDS=$SLEEP_SECONDS" >> "$RUN_LOG"

run_number=0

while [ "$(date +%s)" -lt "$END_TS" ]; do
  run_number=$((run_number + 1))
  echo "" >> "$RUN_LOG"
  echo "===== RUN ${run_number} START $(date) =====" >> "$RUN_LOG"

  npm run start:compiled >> "$RUN_LOG" 2>&1
  status=$?

  echo "===== RUN ${run_number} END $(date) status=${status} =====" >> "$RUN_LOG"

  if [ "$(date +%s)" -ge "$END_TS" ]; then
    break
  fi

  sleep "$SLEEP_SECONDS"
done

echo "AUTO_APPLY_END $(date)" >> "$RUN_LOG"
