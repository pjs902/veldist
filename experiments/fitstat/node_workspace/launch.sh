#!/bin/bash
# Detached job launcher (survives ssh drops): runs a command in its own window of this project's tmux session.
# usage: $W/launch.sh NAME 'command ...'     or the command on stdin: printf '%s\n' 'cmd1' 'cmd2' | $W/launch.sh NAME
# job file $W/jobs/NAME.sh, log $W/logs/NAME.log, exit code $W/logs/NAME.exit when it ends. Watch: tmux attach -t $SESSION
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
NAME=$1; shift
[ -z "$NAME" ] && { echo "usage: $0 NAME 'command'"; exit 2; }
[ "$SESSION" = 0 ] && { echo "refusing: session 0 is the user's"; exit 2; }
mkdir -p "$W/jobs" "$W/logs"
tmux has-session -t "$SESSION" 2>/dev/null || tmux new-session -d -s "$SESSION" -n home -c "$W"
tmux list-windows -t "$SESSION" -F '#W' | grep -qx "$NAME" && { echo "window $NAME already exists in $SESSION"; exit 3; }
[ -e "$W/logs/$NAME.log" ] && { echo "log $W/logs/$NAME.log exists: pick a new NAME"; exit 3; }
if [ $# -gt 0 ]; then printf '%s\n' "$*" > "$W/jobs/$NAME.sh"; else cat > "$W/jobs/$NAME.sh"; fi
tmux new-window -d -t "$SESSION" -n "$NAME" -c "$WORKDIR" "$W/run_job.sh $NAME"
echo "launched $NAME in tmux $SESSION (job $W/jobs/$NAME.sh, log $W/logs/$NAME.log)"
