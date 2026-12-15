#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Start training, dedicated TB evaluation, and evolution from one configuration.
# Runs detached process groups (no systemd or sudo needed) by default; set TRL_USE_SYSTEMD=1
# to run as systemd user units when a user session is available.
set -euo pipefail
trap 'echo "start failed at line $LINENO; check the run config and the output above" >&2' ERR
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CONFIG=$(realpath "${1:?usage: start.sh /path/to/run.env [--dry-run]}")
MODE=${2:-}
case "$MODE" in ''|--dry-run) ;; *) echo "unknown option: $MODE" >&2; exit 2 ;; esac
set -a
. "$HERE/rltrain.env"
. "$CONFIG"
set +a
: "${TRL_PROFILE:?set TRL_PROFILE in the run config}"
: "${TRL_BASE:?set a separate experiment root in the run config}"
: "${TRL_VENV:?set TRL_VENV in the run config}"
: "${TRL_MODEL:?set TRL_MODEL in the run config}"
: "${SWE_TB2_VAL_DATA:?set SWE_TB2_VAL_DATA in the run config}"
PROFILE=$HERE/profiles/$TRL_PROFILE.env
test -f "$PROFILE"
# launch_9b.sh checkpoints to $TRL_CKPT_ROOT/<run name>. Check it here: the
# trainer starts after evolution is already running.
if [ -z "${RL_RESUME_FROM:-}${SWE_CKPT_FOLDER:-}${TRL_CKPT_ROOT:-}" ] && ! grep -q '^TRL_CKPT_ROOT=.' "$PROFILE"; then
    echo "set TRL_CKPT_ROOT (host-local checkpoint root) in the run config or the profile, or SWE_CKPT_FOLDER" >&2
    exit 2
fi
TRL_TT=$(sed -n 's/^TRL_TT=//p' "$PROFILE")
export TRL_TT
test -d "$TRL_TT"
test -x "$TRL_VENV/bin/python"
test -s "$TRL_MODEL/config.json"
test -s "$TRL_BASE/data/mix/live.jsonl"
test -s "$SWE_TB2_VAL_DATA"
test "${SWE_VAL_SAMPLES:-0}" -eq 89
test "${SWE_TB2_VAL_K:-0}" -eq 5
test "${SWE_NUM_EVAL_GENERATORS:-0}" -eq 1
test "${SWE_EVAL_GEN_DP:-0}" -eq 1
test -s "${SYNTH_ENV_FILE:?set SYNTH_ENV_FILE in the run config}"
test -x "$TRL_BASE/bin/codex"
test -x "$TRL_BASE/bin/jq"
[ -f "$HOME/.config/daytona/env" ] && . "$HOME/.config/daytona/env"
: "${DAYTONA_API_KEY:?set DAYTONA_API_KEY or configure ~/.config/daytona/env}"
EVO=$TRL_TT/evolve
# shellcheck source=unit_name.sh
. "$HERE/unit_name.sh"
UNIT_SUFFIX=$(art_rl_unit_suffix "$TRL_BASE")
TRAIN_UNIT=train-$UNIT_SUFFIX
EVOLVE_UNIT=evolve-$UNIT_SUFFIX
TRAIN_DIR=$TRL_BASE/trainer
TRAIN_PID=$TRAIN_DIR/train.pid
TRAIN_EXIT=$TRAIN_DIR/train.exit
TRAIN_LOG=$TRAIN_DIR/launcher.log

has_systemd_user() {
    command -v systemctl >/dev/null 2>&1 \
        && command -v systemd-run >/dev/null 2>&1 \
        && systemctl --user show-environment >/dev/null 2>&1
}

USE_SYSTEMD=0
if [ "${TRL_USE_SYSTEMD:-0}" = 1 ]; then
    has_systemd_user || { echo "TRL_USE_SYSTEMD=1 requested but no systemd user session is active" >&2; exit 2; }
    USE_SYSTEMD=1
fi

if [ "$USE_SYSTEMD" = 1 ]; then
    for unit in "$TRAIN_UNIT" "$EVOLVE_UNIT"; do
        if systemctl --user is-active --quiet "$unit"; then
            echo "$unit is already running; use a different root or stop it deliberately" >&2
            exit 2
        fi
    done
else
    if [ -f "$TRAIN_PID" ]; then
        existing_pid=$(head -1 "$TRAIN_PID" 2>/dev/null || true)
        if [ -n "$existing_pid" ] && kill -0 "$existing_pid" 2>/dev/null; then
            echo "trainer is already running (pid=$existing_pid); use a different root or stop it deliberately" >&2
            exit 2
        fi
        rm -f "$TRAIN_PID"
    fi
fi

echo "root=$TRL_BASE profile=$TRL_PROFILE GPUs=$RL_GPUS TB=89x5 interval=$SWE_VAL_INTERVAL"
echo "trainer: $TRL_BASE/runs/latest/stdout.log"
echo "evolution: $TRL_BASE/evolution/loop.log"
if [ "$MODE" = --dry-run ]; then
    bash "$HERE/launch_9b.sh" --dry-run
    echo "dry run: evolution and background training processes were not started"
    exit 0
fi
[ -d "$TRL_TT/backbone/torchtitan/core/torchtitan" ] \
    || { echo "missing core TorchTitan at $TRL_TT/backbone/torchtitan/core/torchtitan" >&2; exit 2; }

bash "$EVO/restart_evolve.sh" "${EVOLVE_WORKERS:-2}" 120

if [ "$USE_SYSTEMD" = 1 ]; then
    systemctl --user is-active --quiet "$EVOLVE_UNIT"
    # Expand positional arguments in the service shell, not in this launcher.
    # shellcheck disable=SC2016
    if ! systemd-run --user --unit="$TRAIN_UNIT" --collect --working-directory="$TRL_TT" \
        bash -c 'set -a; . "$1"; . "$2"; set +a; exec bash "$3"' \
        -- "$HERE/rltrain.env" "$CONFIG" "$HERE/launch_9b.sh"; then
        systemctl --user stop "$EVOLVE_UNIT"
        exit 1
    fi
    sleep 2
    if ! systemctl --user is-active --quiet "$TRAIN_UNIT"; then
        systemctl --user stop "$EVOLVE_UNIT"
        journalctl --user -u "$TRAIN_UNIT" -n 20 --no-pager
        exit 1
    fi
    echo "started $TRAIN_UNIT and $EVOLVE_UNIT"
    exit 0
fi

stop_detached_evolve() {
    local epid_file="$TRL_BASE/evolution/loop.pid" epid
    if [ -f "$epid_file" ]; then
        epid=$(head -1 "$epid_file" 2>/dev/null || true)
        if [ -n "$epid" ] && kill -0 "$epid" 2>/dev/null; then
            kill -TERM -- "-$epid" 2>/dev/null || kill -TERM "$epid" 2>/dev/null || true
        fi
        rm -f "$epid_file"
    fi
    bash "$EVO/restart_evolve.sh" --stop >/dev/null 2>&1 || true
}

mkdir -p "$TRAIN_DIR"
rm -f "$TRAIN_EXIT"
LAUNCH_PY=$(command -v python3 || printf '%s' "$TRL_VENV/bin/python")
if ! "$LAUNCH_PY" - "$TRL_TT" "$HERE/rltrain.env" "$CONFIG" "$HERE/launch_9b.sh" "$TRAIN_LOG" "$TRAIN_PID" "$TRAIN_EXIT" <<'PYEOF'
import os
import subprocess
import sys

tt_dir, rltrain_env, cfg_path, launch_sh, log_path, pid_path, exit_path = sys.argv[1:8]
os.makedirs(os.path.dirname(log_path), exist_ok=True)
cmd = [
    "bash",
    "-c",
    'set -a; . "$1"; . "$2"; set +a; bash "$3"; rc=$?; printf "%s\\n" "$rc" > "$4"; exit "$rc"',
    "--",
    rltrain_env,
    cfg_path,
    launch_sh,
    exit_path,
]
with open(log_path, "ab") as logf:
    proc = subprocess.Popen(
        cmd,
        cwd=tt_dir,
        stdin=subprocess.DEVNULL,
        stdout=logf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
with open(pid_path, "w", encoding="utf-8") as pf:
    pf.write(f"{proc.pid}\n")
PYEOF
then
    stop_detached_evolve
    exit 1
fi
sleep 2
if [ -f "$TRAIN_EXIT" ]; then
    rc=$(head -1 "$TRAIN_EXIT" 2>/dev/null || echo 1)
    rm -f "$TRAIN_PID"
    if [ "$rc" != 0 ]; then
        stop_detached_evolve
        tail -20 "$TRAIN_LOG" 2>/dev/null >&2 || true
        exit 1
    fi
    echo "started detached trainer (completed fast exit=0)"
    exit 0
fi
TPID=$(head -1 "$TRAIN_PID" 2>/dev/null || true)
if [ -z "$TPID" ] || ! kill -0 "$TPID" 2>/dev/null; then
    rm -f "$TRAIN_PID"
    stop_detached_evolve
    tail -20 "$TRAIN_LOG" 2>/dev/null >&2 || true
    exit 1
fi
echo "started detached trainer pid=$TPID (stop: kill -- -$TPID) and evolve loop"
