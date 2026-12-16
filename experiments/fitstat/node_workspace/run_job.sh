#!/bin/bash
# Runs inside the tmux window opened by launch.sh: env, nice 19, log, exit code.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"; NAME=$1; cd "$WORKDIR" || exit 1
{ echo "[$(date +%FT%T)] start $NAME on $(hostname)"; cat "$W/jobs/$NAME.sh"
  nice -n 19 bash "$W/jobs/$NAME.sh"; rc=$?
  echo "[$(date +%FT%T)] exit $rc"; echo $rc > "$W/logs/$NAME.exit"; } 2>&1 | tee -a "$W/logs/$NAME.log"
