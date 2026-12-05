#!/usr/bin/env bash
# Wait up to ~9.5 min; relaunch run_rest.sh if the machine restarted; print progress.
cd /home/claude/ms/code
LOG=work_real/run_rest.log
end=$((SECONDS + 570))
while [ $SECONDS -lt $end ]; do
  grep -q "=== .* ALLDONE" <(tail -5 $LOG) && break
  if ! pgrep -f run_rest.sh >/dev/null; then
    echo "$(date -u +%T) not running -> relaunch (uptime: $(uptime -p))"
    setsid nohup ./run_rest.sh >> $LOG 2>&1 < /dev/null & disown
    sleep 5
  fi
  sleep 20
done
date -u +%T
grep -E '^\{"step"|resumed|scored|cached|Killed|Traceback|^===' $LOG | tail -2 | cut -c1-160
ls work_real/runs/convlstm_mono 2>/dev/null | tr '\n' ' '; echo
