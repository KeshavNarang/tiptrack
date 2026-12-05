#!/usr/bin/env bash
# Pull generated results from Drive into the repo and the report (tables and figures come only from finished runs).
set -e
D="$HOME/Library/CloudStorage/GoogleDrive-mrkeshavnarang@gmail.com/My Drive/tiptrack_final"
cd "$(dirname "$0")"
mkdir -p results report/tables report/figs
rsync -a --exclude tips/ "$D/results/" results/
cp results/tab_*.tex report/tables/ 2>/dev/null || true
for f in qualitative_vanish lambda_sweep tip_growth_vs_depth; do
  [ -f "results/figures/$f.pdf" ] && cp "results/figures/$f.pdf" report/figs/ || true
done
ls results | wc -l
