#!/bin/bash
# Overnight probe: which of these work during a sleep wake-up? Desktop read, Desktop write,
# non-iCloud read, network. One line per run in ~/Library/Logs/trading_model/probe.log.
LOG="$HOME/Library/Logs/trading_model/probe.log"
D="$HOME/Desktop/trading_model/options_data"
r1=$(/opt/homebrew/Caskroom/miniforge/base/envs/trading-model/bin/python -c "open('$D/collect_intraday.py').read(1); print('ok')" 2>&1 | tail -1 | cut -c1-80)
r2=$(/opt/homebrew/Caskroom/miniforge/base/envs/trading-model/bin/python -c "import os; p='$D/.probe_write'; open(p,'w').write('x'); os.remove(p); print('ok')" 2>&1 | tail -1 | cut -c1-80)
r3=$(/opt/homebrew/Caskroom/miniforge/base/envs/trading-model/bin/python -c "open('$HOME/Library/Application Support/trading_model/run_job.sh').read(1); print('ok')" 2>&1 | tail -1 | cut -c1-80)
r4=$(/opt/homebrew/Caskroom/miniforge/base/envs/trading-model/bin/python -c "import socket; socket.getaddrinfo('query1.finance.yahoo.com', 443); print('ok')" 2>/dev/null || echo FAIL)
r5=$(cd "$D" && /opt/homebrew/Caskroom/miniforge/base/envs/trading-model/bin/python -c "import netwait, safeio; print('ok')" 2>&1 | tail -1 | cut -c1-80)
awake=$(pmset -g assertions 2>/dev/null | grep -E "^ *UserIsActive" | awk '{print $2}')
echo "$(date '+%F %T') desktop_read=$r1 desktop_write=$r2 local_read=$r3 network=$r4 py_import_from_desktop=$r5 user_active=$awake" >> "$LOG"
