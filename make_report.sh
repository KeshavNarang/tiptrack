#!/usr/bin/env bash
# Rebuild results/ from finished runs on Drive, refresh the evidence brief, copy tables/figures into report/, compile.
set -e
cd "$(dirname "$0")"
W="$HOME/Library/CloudStorage/GoogleDrive-mrkeshavnarang@gmail.com/My Drive/tiptrack_final/work"
mkdir -p results/figures report/tables report/figs
[ -f results/label_vanish_frames.csv ] || cp "$W/../results/label_vanish_frames.csv" results/
.venv/bin/python run_all.py report --data cache --work "$W" --results results
.venv/bin/python diagnostics.py --work "$W" --results results > /dev/null
cp results/tab_report_main.tex results/tab_report_ablate.tex report/tables/ 2>/dev/null || true
for f in qualitative_vanish lambda_sweep tip_growth_vs_depth; do [ -f "results/figures/$f.pdf" ] && cp "results/figures/$f.pdf" report/figs/; done
(cd report && tectonic -X compile main.tex 2>&1 | grep -iE "error|warning: .*undefined" || true)
pdfinfo report/main.pdf | grep Pages
