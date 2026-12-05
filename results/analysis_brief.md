# Evidence brief for the Analysis section (auto-generated from finished runs)

Finished runs: 13 (clstm_base_s0, clstm_base_s1, clstmmono_base_s0, clstmmono_base_s1, clstmmono_fused_s0, clstmmono_self_s0, clstmpair_l0_s0, stacka_base_s0, stackc_base_s0, stackc_base_s1, unet_base_s0, unet_base_s1, unet_fused_s0)

## 1. Two training outcomes, visible on validation

Runs whose validation-selected threshold is >= 0.9: 10; < 0.9: 3.

- Early-frame (first quarter) test Dice: 0.707 (thr >= 0.9) vs 0.871 (thr < 0.9).
- Later-frame test Dice: 0.871 vs 0.904.
- Predicted / label area in early frames: 0.87 vs 0.87.


| run                |   thr |   val_dice |   test_dice |   early_dice |   late_dice |   early_area_ratio |
|:-------------------|------:|-----------:|------------:|-------------:|------------:|-------------------:|
| clstm_base_s0      |  0.45 |      0.867 |       0.902 |        0.876 |       0.913 |              0.898 |
| clstm_base_s1      |  0.95 |      0.742 |       0.811 |        0.672 |       0.865 |              0.792 |
| clstmmono_base_s0  |  0.95 |      0.773 |       0.849 |        0.758 |       0.884 |              0.824 |
| clstmmono_base_s1  |  0.95 |      0.757 |       0.836 |        0.726 |       0.878 |              0.834 |
| clstmmono_fused_s0 |  0.95 |      0.764 |       0.836 |        0.743 |       0.872 |              0.858 |
| clstmmono_self_s0  |  0.9  |      0.78  |       0.843 |        0.779 |       0.868 |              0.893 |
| clstmpair_l0_s0    |  0.95 |      0.749 |       0.824 |        0.679 |       0.88  |              0.851 |
| stacka_base_s0     |  0.95 |      0.705 |       0.774 |        0.63  |       0.83  |              0.985 |
| stackc_base_s0     |  0.7  |      0.855 |       0.88  |        0.862 |       0.887 |              0.817 |
| stackc_base_s1     |  0.95 |      0.764 |       0.837 |        0.721 |       0.882 |              0.81  |
| unet_base_s0       |  0.5  |      0.867 |       0.902 |        0.874 |       0.913 |              0.885 |
| unet_base_s1       |  0.95 |      0.738 |       0.807 |        0.618 |       0.88  |              0.954 |
| unet_fused_s0      |  0.9  |      0.766 |       0.833 |        0.741 |       0.869 |              0.858 |


## 2. Model vanishing follows the signal's own day-to-day drops

- clstm_base_s0: Spearman rho(model vanish, label vanish) = 0.84; rho(model vanish, label-area drop t->t+1) = 0.58 (n = 87 transitions)

- clstm_base_s1: Spearman rho(model vanish, label vanish) = 0.51; rho(model vanish, label-area drop t->t+1) = -0.04 (n = 87 transitions)

- clstmmono_base_s0: Spearman rho(model vanish, label vanish) = 0.76; rho(model vanish, label-area drop t->t+1) = 0.25 (n = 87 transitions)

- clstmmono_base_s1: Spearman rho(model vanish, label vanish) = 0.72; rho(model vanish, label-area drop t->t+1) = 0.25 (n = 87 transitions)

- clstmmono_fused_s0: Spearman rho(model vanish, label vanish) = 0.74; rho(model vanish, label-area drop t->t+1) = 0.23 (n = 87 transitions)

- clstmmono_self_s0: Spearman rho(model vanish, label vanish) = 0.76; rho(model vanish, label-area drop t->t+1) = 0.26 (n = 87 transitions)

- clstmpair_l0_s0: Spearman rho(model vanish, label vanish) = 0.68; rho(model vanish, label-area drop t->t+1) = 0.18 (n = 87 transitions)

- stacka_base_s0: Spearman rho(model vanish, label vanish) = 0.56; rho(model vanish, label-area drop t->t+1) = 0.06 (n = 87 transitions)

- stackc_base_s0: Spearman rho(model vanish, label vanish) = 0.83; rho(model vanish, label-area drop t->t+1) = 0.58 (n = 87 transitions)

- stackc_base_s1: Spearman rho(model vanish, label vanish) = 0.69; rho(model vanish, label-area drop t->t+1) = 0.26 (n = 87 transitions)

- unet_base_s0: Spearman rho(model vanish, label vanish) = 0.81; rho(model vanish, label-area drop t->t+1) = 0.54 (n = 87 transitions)

- unet_base_s1: Spearman rho(model vanish, label vanish) = 0.58; rho(model vanish, label-area drop t->t+1) = 0.11 (n = 87 transitions)

- unet_fused_s0: Spearman rho(model vanish, label vanish) = 0.75; rho(model vanish, label-area drop t->t+1) = 0.23 (n = 87 transitions)


## 3. Where the errors are (test, per run)

| run                |   recall_faint |   recall_bright |   dice_seam |   dice_offseam |   vanish_early |   vanish_late |
|:-------------------|---------------:|----------------:|------------:|---------------:|---------------:|--------------:|
| clstm_base_s0      |          0.792 |           0.955 |       0.899 |          0.902 |          0.113 |         0.153 |
| clstm_base_s1      |          0.769 |           0.945 |       0.833 |          0.811 |          0.327 |         0.15  |
| clstmmono_base_s0  |          0.823 |           0.972 |       0.833 |          0.849 |          0.208 |         0.139 |
| clstmmono_base_s1  |          0.84  |           0.979 |       0.839 |          0.836 |          0.207 |         0.142 |
| clstmmono_fused_s0 |          0.853 |           0.982 |       0.789 |          0.837 |          0.183 |         0.12  |
| clstmmono_self_s0  |          0.888 |           0.987 |       0.822 |          0.844 |          0.164 |         0.115 |
| clstmpair_l0_s0    |          0.825 |           0.974 |       0.807 |          0.824 |          0.274 |         0.142 |
| stacka_base_s0     |          0.836 |           0.974 |       0.784 |          0.774 |          0.238 |         0.134 |
| stackc_base_s0     |          0.688 |           0.934 |       0.853 |          0.881 |          0.116 |         0.151 |
| stackc_base_s1     |          0.788 |           0.971 |       0.855 |          0.837 |          0.227 |         0.137 |
| unet_base_s0       |          0.785 |           0.956 |       0.883 |          0.902 |          0.119 |         0.153 |
| unet_base_s1       |          0.822 |           0.975 |       0.803 |          0.807 |          0.332 |         0.141 |
| unet_fused_s0      |          0.86  |           0.983 |       0.776 |          0.835 |          0.18  |         0.117 |


## 4. Is vanish rate confounded by predicted area?

| run                |   rho_vanish_vs_area_ratio |   mean_area_ratio |   vanish |   vanish_per_label |   vanish_skel |
|:-------------------|---------------------------:|------------------:|---------:|-------------------:|--------------:|
| clstm_base_s0      |                     -0.365 |             0.951 |    0.141 |              0.134 |         0.136 |
| clstm_base_s1      |                      0.594 |             0.981 |    0.203 |              0.565 |         0.204 |
| clstmmono_base_s0  |                      0.323 |             1.028 |    0.16  |              0.275 |         0.157 |
| clstmmono_base_s1  |                      0.33  |             1.07  |    0.161 |              0.3   |         0.157 |
| clstmmono_fused_s0 |                      0.426 |             1.081 |    0.139 |              0.253 |         0.137 |
| clstmmono_self_s0  |                      0.436 |             1.154 |    0.13  |              0.258 |         0.126 |
| clstmpair_l0_s0    |                      0.436 |             1.034 |    0.181 |              0.573 |         0.184 |
| stacka_base_s0     |                      0.45  |             1.217 |    0.165 |              0.508 |         0.17  |
| stackc_base_s0     |                     -0.331 |             0.864 |    0.141 |              0.126 |         0.14  |
| stackc_base_s1     |                      0.469 |             0.983 |    0.164 |              0.261 |         0.166 |
| unet_base_s0       |                     -0.361 |             0.933 |    0.143 |              0.142 |         0.139 |
| unet_base_s1       |                      0.525 |             1.027 |    0.198 |              1.232 |         0.197 |
| unet_fused_s0      |                      0.559 |             1.106 |    0.136 |              0.318 |         0.134 |

If rho is negative, over-predicting models get a lower vanish rate partly by dilution; compare vanish_per_label and vanish_skel.


## 5. Seed spread (identical configuration, different seed)

- clstm_base: clstm_base_s0: Dice 0.902, late 0.913, vanish 0.141, thr 0.45; clstm_base_s1: Dice 0.811, late 0.865, vanish 0.203, thr 0.95

- clstmmono_base: clstmmono_base_s0: Dice 0.849, late 0.884, vanish 0.160, thr 0.95; clstmmono_base_s1: Dice 0.836, late 0.878, vanish 0.161, thr 0.95

- stackc_base: stackc_base_s0: Dice 0.880, late 0.887, vanish 0.141, thr 0.70; stackc_base_s1: Dice 0.837, late 0.882, vanish 0.164, thr 0.95

- unet_base: unet_base_s0: Dice 0.902, late 0.913, vanish 0.143, thr 0.50; unet_base_s1: Dice 0.807, late 0.880, vanish 0.198, thr 0.95


## 6. Self-training label change
Teacher predictions (gated by ridge z >= 2) changed training-label area by +0.8% over 18 training rhizotrons (max +3.0% on one rhizotron).
