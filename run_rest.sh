#!/usr/bin/env bash
set -u
cd /home/claude/ms/code
W=/home/claude/ms/weights/resnet34-43635321.pth
IDX=work_real/frames.csv; LAB=work_real/labels; R=work_real/runs
SPLIT="--test HL06-R010,HL06-R040,HL11-R010,HL11-R040,HL15-R010,HL15-R040 --val HL06-R009,HL06-R039,HL11-R009,HL11-R039,HL15-R009,HL15-R039"
COMMON="--index $IDX --labels $LAB --weights_path $W --scale 1 --patch 192 --tile 1024 --bs 8 --steps 1000 --val_every 1000 --log_every 50 --val_stride 4 $SPLIT"
stamp(){ echo "=== $(date -u +%H:%M:%S) $*"; }
[ -f $R/convlstm/eval_test.json ] || { stamp convlstm; python3 tiptrack.py train --model convlstm --k 2 $COMMON --out $R/convlstm && python3 tiptrack.py eval --index $IDX --run $R/convlstm --fig; }
[ -f $R/stack/eval_test.json ]    || { stamp stack; python3 tiptrack.py train --model stack --k 2 $COMMON --out $R/stack && python3 tiptrack.py eval --index $IDX --run $R/stack; }
[ -f $R/convlstm_mono/eval_test.json ] || { stamp mono; python3 tiptrack.py train --model convlstm --k 2 --mono 1.0 $COMMON --out $R/convlstm_mono && python3 tiptrack.py eval --index $IDX --run $R/convlstm_mono --fig; }
stamp summary; python3 tiptrack.py summary --runs $R/sato $R/unet $R/stack $R/convlstm $R/convlstm_mono --out work_real/milestone
stamp ALLDONE
