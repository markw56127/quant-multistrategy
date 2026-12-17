#!/bin/bash
# Launcher for the scheduled jobs. Lives OUTSIDE the iCloud-synced Desktop so it can always be
# read. Records every run (start, whether the job script is readable, exit code, stderr tail)
# in ~/Library/Logs/trading_model/runner.log: scheduled runs died silently during sleep
# wake-ups from 2026-12-09, before any of the job's own logging started.
#   run_job.sh <label> <workdir> <script> [args...]
LOG="$HOME/Library/Logs/trading_model/runner.log"
label="$1"; workdir="$2"; shift 2
script="$1"
ts() { date "+%Y-%m-%d %H:%M:%S"; }
assert=$(pmset -g assertions 2>/dev/null | grep -E "^ *(UserIsActive|PreventUserIdleSystemSleep|PreventSystemSleep) " | tr -s ' ' | tr '\n' ';')
readable=$(/opt/homebrew/Caskroom/miniforge/base/envs/trading-model/bin/python -c "import sys; open(sys.argv[1]).read(1); print('yes')" "$workdir/$script" 2>&1 | tail -1 | cut -c1-80)
echo "$(ts) START $label readable=$readable cwd_ok=$(cd "$workdir" 2>/dev/null && echo yes || echo NO) [$assert]" >> "$LOG"
ERR=$(mktemp -t tm_err)
cd "$workdir" && /usr/bin/caffeinate -i -s /opt/homebrew/Caskroom/miniforge/base/envs/trading-model/bin/python "$@" 2> >(tee "$ERR" >&2)
code=$?
sleep 1
echo "$(ts) END   $label exit=$code stderr_tail=$(tail -c 300 "$ERR" | tr '\n' ' ')" >> "$LOG"
rm -f "$ERR"
exit $code
