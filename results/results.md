# TipTrack results (auto-generated; every cell comes from a finished run)


## Pseudo-label temporal consistency (no training)

| Labels | Vanish (all) | Vanish (test) [95% CI] | Vanish / Sato area (test) | Area vs. Sato |
|---|---|---|---|---|
| Sato pseudo-labels (milestone) | 0.166 | 0.146 [0.108, 0.195] | 0.146 | +0.0% |
| Temporal fusion, $z_{carry}$=3 | 0.119 | 0.107 [0.072, 0.156] | 0.117 | +7.5% |
| Temporal fusion, $z_{carry}$=2 (used) | 0.092 | 0.082 [0.053, 0.122] | 0.098 | +16.9% |
| Temporal fusion, $z_{carry}$=1 | 0.065 | 0.057 [0.036, 0.085] | 0.077 | +30.2% |


## Main results (test: R010+R040 of HL06/HL11/HL15, 93 frames; mean over seeds, rhizotron-bootstrap 95% CI, ± = s.d. over seeds)

| Method | Seeds | Dice ↑ | Pooled Dice ↑ | clDice ↑ | Vanish ↓ | Vanish/label ↓ | Skel. vanish ↓ |
|---|---|---|---|---|---|---|---|
| U-Net (single frame) | 1 | 0.903 [0.893, 0.913] | 0.916 [0.905, 0.925] | 0.934 | 0.144 [0.100, 0.204] | 0.143 | 0.140 |
| Stacked frames, centre init | 1 | 0.775 [0.733, 0.836] | 0.853 [0.822, 0.879] | 0.828 | 0.176 [0.154, 0.199] | 0.619 | 0.175 |
| ConvLSTM | 0 | -- | -- | -- | -- | -- | -- |
| ConvLSTM + mono (λ=1) | 0 | -- | -- | -- | -- | -- | -- |


Paired (seed-averaged per-frame) differences vs. U-Net; Wilcoxon signed-rank on frames, Holm-corrected over the 2x3 tests.

| Comparison vs. U-Net | $\Delta$Dice [95% CI] | $p_{Holm}$ | $\Delta$Vanish [95% CI] | $p_{Holm}$ | $n$ frames |
|---|---|---|---|---|---|
| Stacked frames, centre init | -0.128 [-0.168, -0.069] | <0.001 | 0.033 [-0.021, 0.069] | 0.343 | 93 |


## Label refinement: training on fused / self-trained labels (test; seed-matched comparison, Holm over table)

| Model | Training labels | Seeds | Dice vs. Sato | Dice vs. fused | Vanish ↓ | Vanish/label ↓ | $\Delta$Vanish vs. Sato-trained ($p$) |
|---|---|---|---|---|---|---|---|
| U-Net | Sato | 1 | 0.903 | 0.850 | 0.144 | 0.143 | -- |


## Stratified errors (test, seed-averaged). Early = first half of each series; seam = rows within ±32 px of H/2; faint/bright = label pixels below/above the frame's median label-pixel intensity

| Method | Dice early | Dice late | Dice seam | Dice off-seam | Recall faint | Recall bright | Vanish early | Vanish late |
|---|---|---|---|---|---|---|---|---|
| U-Net (single frame) | 0.898 | 0.907 | 0.883 | 0.903 | 0.787 | 0.957 | 0.115 | 0.179 |
| Stacked frames, centre init | 0.693 | 0.861 | 0.661 | 0.775 | 0.832 | 0.976 | 0.203 | 0.144 |


## Tip tracking on test predictions (no training; skeleton endpoints, Hungarian linking, gate 60 px; moving = displacement > 3 px; median ± IQR per 256-px depth bin, bins with ≥5 links)

| Model | Tips / frame | Tip link rate | Mean track length (frames) | Tracks $\geq$3 frames | Moving links | Median growth (px/day) |
|---|---|---|---|---|---|---|
| U-Net (baseline) | 491.3 | 0.909 | 5.50 | 0.683 | 24592 | 18.2 |


![tips](figures/tip_growth_vs_depth.png)


## Runtime

| run | gpu | steps | train_min | eval_min |
|---|---|---|---|---|
| unet_base_s0 | NVIDIA A100-SXM4-40GB | 3000 | 2.4 | 3.4 |
| stackc_base_s0 | NVIDIA L4 | 3000 | 3.2 | 3.3 |

