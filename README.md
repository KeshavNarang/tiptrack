# TipTrack: temporally consistent root segmentation on GLO-Roots time-lapse images

CS230 final project. Data: Dinneny Lab GLO-Roots Col-0 time series (HL06, HL11, HL15; rhizotrons
R006-R010 and R036-R040; 489 frames, 16-bit 4096x2048). The data is not in this repository.

| File | Purpose |
|---|---|
| `tiptrack.py` | Milestone pipeline (index, Sato pseudo-labels, U-Net / stacked / ConvLSTM training, eval) |
| `shrink.py` | 2x downsampling; `--sum16` builds the compact lossless cache used by the final suite |
| `run_all.py` | Final experiment suite: one resumable runner (prepare / run / report / list) |
| `analysis.py` | Statistics (rhizotron bootstrap CIs, Wilcoxon + Holm), LaTeX/CSV tables, figures, tip tracking |
| `TipTrack_final.ipynb` | Colab launcher (`make_notebook.py` regenerates it) |
| `DECISIONS.md` | Design-decision log |
| `results/` | Generated tables and figures from the GPU run |
| `results_label_only/` | Training-free pseudo-label analysis (computed locally) |
| `run_rest.sh`, `watch.sh`, `tiptrack_milestone.ipynb` | Milestone run scripts (kept for provenance) |

## Reproduce

```bash
python shrink.py Col0_TL cache/Col0_TL --sum16 -j 8      # 7.6 GB -> 0.6 GB, lossless under per-frame normalization
python run_all.py prepare --data cache                    # index, Sato labels, ridge z-maps
python run_all.py list                                    # the suite, in priority order
python run_all.py run --data cache --work work --results results   # resumable; skips finished runs
python run_all.py run --data cache --work smoke/work --results smoke/results --smoke --steps 6 --bs 2 --patch 64 --tile 128
```

Protocol (same as the milestone): Sato pseudo-labels (sigma {1,1.5}, hysteresis in robust z-units
10/4, min component 30 px); per-frame 1st/99.8th percentile normalization; 2x downsample; split by
rhizotron per experiment: R009+R039 val, R010+R040 test, rest train (294/102/93 frames).
All Dice/IoU/clDice numbers are agreement with pseudo-labels. The vanish rate is label-free.
