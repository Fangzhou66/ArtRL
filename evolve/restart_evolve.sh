#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# (Re)start or stop the evolve loop for one experiment root (detached by default; no systemd or sudo needed).
#
#   TRL_PROFILE=example TRL_BASE=<root> SYNTH_ENV_FILE=<env file> TT_DAYTONA_CPU=1 TT_DAYTONA_MEM_GB=2 \
#     TT_DAYTONA_DISK_GB=2 restart_evolve.sh [--stop | workers interval]
#
# Everything derives from TRL_PROFILE and TRL_BASE through evolve_env.sh: the checkout is the profile's,
# the log is <root>/evolution/loop.log, the environment snapshot is <root>/evolution/loop.env, and the
# PID is recorded in <root>/evolution/loop.pid (and <root>/evolution/loop.lock when active). Set
# TRL_USE_SYSTEMD=1 when a systemd user session is available to run as a systemd user unit instead.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
STOP_ONLY=0
if [ "${1:-}" = "--stop" ]; then
  STOP_ONLY=1
  shift
fi
WORKERS=${1:-16}
INTERVAL=${2:-120}
# Explicit recipe/caller env controls all rewriter flags (EVOLVE_PRESET=none).
export EVOLVE_PRESET=${EVOLVE_PRESET:-none}
# shellcheck disable=SC1091
. "$HERE/evolve_env.sh" || exit 2
EV=$TRL_BASE/evolution
LOCK=$EV/loop.lock
PIDFILE=$EV/loop.pid
ENVFILE=$EV/loop.env
"$PY" -c 'import sys; sys.exit(sys.prefix == sys.base_prefix)' 2>/dev/null \
  || { echo "$PY is not a virtualenv python; set TRL_VENV to the training venv"; exit 1; }

has_systemd_user() {
  command -v systemctl >/dev/null 2>&1 \
    && command -v systemd-run >/dev/null 2>&1 \
    && systemctl --user show-environment >/dev/null 2>&1
}

# The loop alive over this root, if any: lock or pidfile names its host and pid.
OLD=
if [ -f "$LOCK" ]; then
  host=$(sed -n 's/^host=\([^ ]*\) .*/\1/p' "$LOCK" | head -1)
  pid=$(sed -n 's/.* pid=\([0-9]*\) .*/\1/p' "$LOCK" | head -1)
  if [ "$host" = "$(hostname)" ] && [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null \
     && tr '\0' '\n' < "/proc/$pid/cmdline" 2>/dev/null | grep -qE '(reproduce_loop|run_loop)\.py$'; then
    OLD=$pid
  elif [ -n "$host" ] && [ "$host" != "$(hostname)" ] \
       && [ $(( $(date +%s) - $(stat -c %Y "$LOCK" 2>/dev/null || echo 0) )) -lt 90 ]; then
    echo "a loop on $host holds $LOCK (heartbeat under 90 s); stop it there first"; exit 1
  fi
fi
if [ -z "$OLD" ] && [ -f "$PIDFILE" ]; then
  pid=$(head -1 "$PIDFILE" 2>/dev/null || true)
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
    OLD=$pid
  fi
fi

if [ -n "$OLD" ]; then
  PGID=$(ps -o pgid= -p "$OLD" | tr -d ' ')
  # A signal to group 0 or -1 reaches every process of the user; never that.
  [ "${PGID:-0}" -gt 1 ] 2>/dev/null || { echo "refusing to signal process group '$PGID'"; exit 1; }
  echo "stopping loop pid $OLD (pgid $PGID) over $TRL_BASE"
  kill -TERM -- "-$PGID"
  for _ in $(seq 1 30); do kill -0 "$OLD" 2>/dev/null || break; sleep 2; done
  kill -0 "$OLD" 2>/dev/null && { echo "still alive, SIGKILL"; kill -KILL -- "-$PGID"; sleep 2; }
  "$PY" "$EVO/finalize_interrupted_traces.py" --stopped-loop-pid "$OLD" \
    || echo "warning: some session or rewrite records could not be finalized"
fi
rm -f "$PIDFILE"

if [ "$STOP_ONLY" = 1 ]; then
  if [ "${TRL_USE_SYSTEMD:-0}" = 1 ] && has_systemd_user; then
    systemctl --user stop "$UNIT" 2>/dev/null || true
  fi
  exit 0
fi

# Snapshot env for both systemd EnvironmentFile and detached session relaunch.
umask 077
env | python3 -c '
import sys
keep = ("PATH", "HOME", "LANG", "LC_", "SYNTH_", "TRL_", "PYTHONPATH", "SWE_", "TMAX_",
        "TT_DAYTONA_", "DAYTONA_", "OPENAI_", "CODEX_", "EVOLVE_", "ANTHROPIC_", "TOOL_",
        "http_proxy", "https_proxy", "no_proxy", "all_proxy",
        "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY")
for line in sys.stdin.read().split("\n"):
    if "=" not in line:
        continue
    k, v = line.split("=", 1)
    if not k.startswith(keep) or not k.replace("_", "a").isalnum():
        continue
    v = v.replace("\\", "\\\\").replace("\"", "\\\"")
    print(f"{k}=\"{v}\"")
' > "$ENVFILE.new" || exit 1
mv "$ENVFILE.new" "$ENVFILE"

if [ "${TRL_USE_SYSTEMD:-0}" = 1 ] && has_systemd_user; then
  systemctl --user stop "$UNIT" 2>/dev/null
  systemd-run --user --unit="$UNIT" --collect --working-directory="$TRL_BASE" \
    -p EnvironmentFile="$ENVFILE" \
    bash -c "exec $PY $EVO/run_loop.py --reproduce --interval $INTERVAL --workers $WORKERS >> $LOG 2>&1"
  sleep 8
  echo "unit $UNIT: $(systemctl --user is-active "$UNIT")"
  systemctl --user show "$UNIT" -p MainPID -p ActiveEnterTimestamp
  tail -3 "$LOG"
  exit 0
fi

LAUNCH_PY=$(command -v python3 || printf '%s' "$PY")
"$LAUNCH_PY" - "$TRL_BASE" "$ENVFILE" "$LOG" "$PIDFILE" "$PY" "$EVO/run_loop.py" "$INTERVAL" "$WORKERS" <<'PYEOF'
import os
import subprocess
import sys

base, envfile, log_path, pid_path, py_bin, script, interval, workers = sys.argv[1:9]
os.makedirs(os.path.dirname(log_path), exist_ok=True)
cmd = [
    "bash",
    "-c",
    'set -a; . "$1"; set +a; exec "$2" "$3" --reproduce --interval "$4" --workers "$5"',
    "--",
    envfile,
    py_bin,
    script,
    interval,
    workers,
]
with open(log_path, "ab") as logf:
    proc = subprocess.Popen(
        cmd,
        cwd=base,
        stdin=subprocess.DEVNULL,
        stdout=logf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
with open(pid_path, "w", encoding="utf-8") as pf:
    pf.write(f"{proc.pid}\n")
PYEOF
sleep 2
PID=$(head -1 "$PIDFILE" 2>/dev/null || true)
if [ -n "$PID" ] && kill -0 "$PID" 2>/dev/null; then
  echo "evolve started pid=$PID log=$LOG (stop: kill -- -$PID)"
else
  echo "evolve loop failed to stay up; see $LOG" >&2
  exit 1
fi
tail -3 "$LOG" 2>/dev/null || true
