#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# End-to-end launcher for the free-tier SWE Tinker ArtRL example (ScaleAI/SWE-bench_Pro).
# Usage:
#   examples/swe_tinker_free/run.sh [--smoke] [--dry-run] [--detach] [--base DIR] [--author claude|codex] [train args...]
set -euo pipefail

PY=${PY:-python3}
BASE=${BASE:-exp/swe-artrl}
AUTHOR=${AUTHOR:-claude}
DRY=0
SMOKE=0
DETACH=0
TRAIN_ARGS=()

while [ $# -gt 0 ]; do
  case "$1" in
    --smoke) SMOKE=1; shift ;;
    --dry-run) DRY=1; shift ;;
    --detach) DETACH=1; shift ;;
    --base) BASE=$2; shift 2 ;;
    --base=*) BASE=${1#*=}; shift ;;
    --author) AUTHOR=$2; shift 2 ;;
    --author=*) AUTHOR=${1#*=}; shift ;;
    *) TRAIN_ARGS+=("$1"); shift ;;
  esac
done

PREP_ARGS=(roots "$BASE")
if [ "$SMOKE" -eq 1 ]; then
  TRAIN_ARGS+=(--steps 4 --groups 2 --k 4 --eval-every 2)
  PREP_ARGS+=(--train 16 --eval 4)
fi

if [ "$DRY" -eq 1 ]; then
  echo "[art-rl swe] dry-run mode (BASE=$BASE)"
  if [ -f "$BASE/experiment.json" ]; then
    "$PY" -m examples.swe_tinker_free.train --base "$BASE" --dry-run "${TRAIN_ARGS[@]}"
  else
    echo "DRY: would prepare $BASE via $PY -m examples.swe_tinker_free.prepare ${PREP_ARGS[*]}"
    echo "DRY: would run $PY -m examples.swe_tinker_free.train --base $BASE ${TRAIN_ARGS[*]}"
    echo "DRY: would run $PY -m examples.swe_tinker_free.author --base $BASE --author $AUTHOR"
  fi
  exit 0
fi

# Default to a local open-daytona pool when no explicit DAYTONA_API_KEY is set.
if [ -z "${DAYTONA_API_KEY:-}" ] && command -v open-daytona >/dev/null 2>&1; then
  if ! open-daytona status >/dev/null 2>&1; then
    open-daytona up
  fi
  eval "$(open-daytona env)"
fi

if [ ! -f "$BASE/experiment.json" ]; then
  "$PY" -m examples.swe_tinker_free.prepare "${PREP_ARGS[@]}"
fi

if [ "$DETACH" -eq 1 ]; then
  mkdir -p logs/swe_tinker_free
  "$PY" -m examples.swe_tinker_free.author --base "$BASE" --author "$AUTHOR" >logs/swe_tinker_free/author.log 2>&1 &
  AUTH_PID=$!
  nohup "$PY" -m examples.swe_tinker_free.train --base "$BASE" "${TRAIN_ARGS[@]}" >logs/swe_tinker_free/train.log 2>&1 &
  echo "[art-rl swe] detached trainer PID=$! author PID=$AUTH_PID (logs in logs/swe_tinker_free/)"
  exit 0
fi

"$PY" -m examples.swe_tinker_free.author --base "$BASE" --author "$AUTHOR" &
AUTH_PID=$!
trap 'kill $AUTH_PID 2>/dev/null || true' EXIT
"$PY" -m examples.swe_tinker_free.train --base "$BASE" "${TRAIN_ARGS[@]}"
"$PY" -m examples.swe_tinker_free.report "$BASE" || true
