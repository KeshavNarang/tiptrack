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
| U-Net (single frame) | 2 | 0.854 [0.836, 0.882] ± 0.067 | 0.891 [0.877, 0.903] | 0.894 | 0.171 [0.150, 0.196] | 0.687 | 0.168 |
| Stacked frames, centre init | 2 | 0.859 [0.851, 0.873] ± 0.031 | 0.879 [0.863, 0.897] | 0.905 | 0.152 [0.121, 0.189] | 0.194 | 0.153 |
| ConvLSTM | 2 | 0.857 [0.841, 0.878] ± 0.065 | 0.888 [0.872, 0.904] | 0.898 | 0.172 [0.151, 0.199] | 0.350 | 0.170 |
| ConvLSTM + mono (λ=1) | 2 | 0.842 [0.825, 0.871] ± 0.009 | 0.879 [0.853, 0.903] | 0.899 | 0.161 [0.141, 0.187] | 0.287 | 0.157 |


Paired (seed-averaged per-frame) differences vs. U-Net; Wilcoxon signed-rank on frames, Holm-corrected over the 2x3 tests.

| Comparison vs. U-Net | $\Delta$Dice [95% CI] | $p_{Holm}$ | $\Delta$Vanish [95% CI] | $p_{Holm}$ | $n$ frames |
|---|---|---|---|---|---|
| Stacked frames, centre init (seeds 0,1) | 0.004 [-0.014, 0.017] | <0.001 | -0.018 [-0.034, -0.004] | <0.001 | 93 |
| ConvLSTM (seeds 0,1) | 0.002 [-0.007, 0.010] | <0.001 | 0.001 [-0.001, 0.003] | 0.035 | 93 |
| ConvLSTM + mono (λ=1) (seeds 0,1) | -0.012 [-0.030, 0.002] | <0.001 | -0.010 [-0.016, -0.004] | 0.030 | 93 |


## Report table: main

| Method | Seeds | Dice [95\% CI] | Dice (late) | Pooled Dice | Vanish [95\% CI] ↓ | Vanish (late) ↓ | Van./label ↓ | Val. thr. |
|---|---|---|---|---|---|---|---|---|
| Sato pseudo-labels (reference) | -- | -- | -- | -- | 0.146 [0.108, 0.195] | 0.147 | 0.146 | -- |
| Temporally fused labels | -- | -- | -- | -- | 0.082 [0.053, 0.122] | 0.087 | 0.098 | -- |
| U-Net (single frame) | 2 | 0.854 [0.836, 0.882] | 0.896 | 0.891 | 0.171 [0.150, 0.196] | 0.147 | 0.687 | 0.50/0.95 |
| Stacked frames, centre init | 2 | 0.859 [0.851, 0.873] | 0.885 | 0.879 | 0.152 [0.121, 0.189] | 0.144 | 0.194 | 0.70/0.95 |
| ConvLSTM | 2 | 0.857 [0.841, 0.878] | 0.889 | 0.888 | 0.172 [0.151, 0.199] | 0.151 | 0.350 | 0.45/0.95 |
| ConvLSTM + mono (λ=1) | 2 | 0.842 [0.825, 0.871] | 0.881 | 0.879 | 0.161 [0.141, 0.187] | 0.141 | 0.287 | 0.95/0.95 |


## Report table: ablations (Holm over all rows)

| Variant (seed 0) | Dice | Dice (late) | Vanish ↓ | Vanish (late) ↓ | Val. thr. | $\Delta$Dice ($p_{Holm}$) | $\Delta$Vanish ($p_{Holm}$) |
|---|---|---|---|---|---|---|---|
| \textit{ConvLSTM + mono, Sato labels} | 0.849 | 0.884 | 0.160 | 0.139 | 0.95 | -- | -- |
| \quad Fused labels | 0.836 | 0.872 | 0.139 | 0.120 | 0.95 | -0.013 (0.008) | -0.021 (<0.001) |
| \quad Fused + self-training | 0.843 | 0.868 | 0.130 | 0.115 | 0.90 | -0.005 (0.405) | -0.030 (<0.001) |
| \textit{U-Net, Sato labels} | 0.902 | 0.913 | 0.143 | 0.153 | 0.50 | -- | -- |
| \quad Fused labels | 0.833 | 0.869 | 0.136 | 0.117 | 0.90 | -0.069 (<0.001) | -0.007 (0.038) |
| \textit{Stacked frames, centre init} | 0.880 | 0.887 | 0.141 | 0.151 | 0.70 | -- | -- |
| \quad Average init (milestone) | 0.774 | 0.830 | 0.165 | 0.134 | 0.95 | -0.106 (<0.001) | +0.025 (0.456) |
| \textit{Paired frames, λ=0 (control)} | 0.824 | 0.880 | 0.181 | 0.142 | 0.95 | -- | -- |
| \quad λ=1 | 0.849 | 0.884 | 0.160 | 0.139 | 0.95 | +0.024 (<0.001) | -0.021 (0.035) |


## Architecture ablations (test, seed 0; Δ vs. first row, frame-level Wilcoxon, Holm within table)

| Variant (seed 0) | Dice ↑ | clDice ↑ | Vanish ↓ | Vanish/label ↓ | $\Delta$Dice ($p_{Holm}$) | $\Delta$Vanish ($p_{Holm}$) |
|---|---|---|---|---|---|---|
| ConvLSTM k=2, bottleneck (reference) | 0.902 | 0.934 | 0.141 | 0.134 | -- | -- |
| Stacked frames, average init (milestone) | 0.774 | 0.839 | 0.165 | 0.508 | -0.128 (<0.001) | +0.025 (0.576) |


## Loss ablations (test, seed 0; Δ vs. first row, frame-level Wilcoxon, Holm within table)

| Variant (seed 0) | Dice ↑ | clDice ↑ | Vanish ↓ | Vanish/label ↓ | $\Delta$Dice ($p_{Holm}$) | $\Delta$Vanish ($p_{Holm}$) |
|---|---|---|---|---|---|---|
| ConvLSTM, no mono loss (reference) | 0.902 | 0.934 | 0.141 | 0.134 | -- | -- |
| λ=1 | 0.849 | 0.903 | 0.160 | 0.275 | -0.054 (<0.001) | +0.019 (0.356) |
| λ=0 (paired frames, no mono) | 0.824 | 0.875 | 0.181 | 0.573 | -0.078 (<0.001) | +0.040 (0.343) |


## Label refinement: training on fused / self-trained labels (test; seed-matched comparison, Holm over table)

| Model | Training labels | Seeds | Dice vs. Sato | Dice vs. fused | Vanish ↓ | Vanish/label ↓ | $\Delta$Vanish vs. Sato-trained ($p$) |
|---|---|---|---|---|---|---|---|
| U-Net | Sato | 2 | 0.854 | 0.820 | 0.171 | 0.687 | -- |
| U-Net | Temporal fusion | 1 | 0.833 | 0.842 | 0.136 | 0.318 | -0.007 (0.013) |
| ConvLSTM | Sato | 2 | 0.857 | 0.822 | 0.172 | 0.350 | -- |
| ConvLSTM + mono | Sato | 2 | 0.842 | 0.829 | 0.161 | 0.287 | -- |
| ConvLSTM + mono | Temporal fusion | 1 | 0.836 | 0.841 | 0.139 | 0.253 | -0.021 (<0.001) |
| ConvLSTM + mono | Fusion + self-training | 1 | 0.843 | 0.860 | 0.130 | 0.258 | -0.030 (<0.001) |


## Stratified errors (test, seed-averaged). Early = first quarter of each series; seam = rows within ±32 px of H/2; faint/bright = label pixels below/above the frame's median label-pixel intensity

| Method | Dice early | Dice late | Dice seam | Dice off-seam | Recall faint | Recall bright | Vanish early | Vanish late |
|---|---|---|---|---|---|---|---|---|
| U-Net (single frame) | 0.746 | 0.896 | 0.843 | 0.855 | 0.803 | 0.966 | 0.225 | 0.147 |
| Stacked frames, centre init | 0.792 | 0.885 | 0.854 | 0.859 | 0.738 | 0.952 | 0.171 | 0.144 |
| ConvLSTM | 0.774 | 0.889 | 0.866 | 0.857 | 0.780 | 0.950 | 0.220 | 0.151 |
| ConvLSTM + mono (λ=1) | 0.742 | 0.881 | 0.836 | 0.843 | 0.831 | 0.975 | 0.207 | 0.141 |


![lambda sweep](figures/lambda_sweep.png)


## Tip tracking on test predictions (no training; skeleton endpoints, Hungarian linking, gate 60 px; moving = displacement > 3 px; median ± IQR per 256-px depth bin, bins with ≥5 links)

| Model | Tips / frame | Tip link rate | Mean track length (frames) | Tracks $\geq$3 frames | Moving links | Median growth (px/day) |
|---|---|---|---|---|---|---|
| U-Net (baseline) | 371.2 | 0.932 | 6.17 | 0.816 | 18344 | 19.2 |
| Best on val: Stacked frames, centre init | 358.2 | 0.928 | 6.09 | 0.813 | 17215 | 19.1 |


![tips](figures/tip_growth_vs_depth.png)


![qualitative](figures/qualitative_vanish.png)


## Runtime

| run | gpu | steps | train_min | eval_min |
|---|---|---|---|---|
| unet_base_s0 | NVIDIA A100-SXM4-40GB | 3000 | 2.4 | 3.3 |
| stackc_base_s0 | NVIDIA L4 | 3000 | 3.2 | 3.4 |
| clstm_base_s0 | NVIDIA L4 | 3000 | 5.0 | 3.4 |
| clstmmono_base_s0 | NVIDIA L4 | 3000 | 7.2 | 3.8 |
| unet_fused_s0 | NVIDIA L4 | 3000 | 3.0 | 3.2 |
| clstmmono_fused_s0 | NVIDIA L4 | 3000 | 7.3 | 3.7 |
| unet_base_s1 | NVIDIA L4 | 3000 | 2.6 | 3.3 |
| stackc_base_s1 | NVIDIA L4 | 3000 | 3.4 | 3.4 |
| clstm_base_s1 | NVIDIA L4 | 3000 | 5.0 | 3.7 |
| clstmmono_base_s1 | NVIDIA L4 | 3000 | 7.5 | 3.7 |
| clstmmono_self_s0 | NVIDIA L4 | 3000 | 7.3 | 3.8 |
| clstmpair_l0_s0 | NVIDIA L4 | 3000 | 7.5 | 3.9 |
| stacka_base_s0 | NVIDIA L4 | 3000 | 5.1 | 3.4 |

