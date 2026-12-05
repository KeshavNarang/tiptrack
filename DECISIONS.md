# Design-decision log

What was tried while getting TipTrack working, and why it changed. Entries marked **[milestone]** are
reconstructed from the milestone code (`tiptrack.py`, `shrink.py`, `run_rest.sh`, `watch.sh`) and
the milestone notebook. **[final]** entries are decisions made for the final suite (`run_all.py`,
`analysis.py`). Where an entry relies on a measurement, the file that holds it is named.

## Data and preprocessing

1. **[milestone] Pseudo-labels from a Sato ridge filter.** `pseudolabel` was written to use RootPainter
   masks where they exist and fall back to Sato. All training labels in the milestone came from the
   Sato fallback, so every Dice/IoU/clDice is *agreement with pseudo-labels*, not accuracy against
   human annotation. The Sato row is blanked in the milestone table because it would be scored against itself.
2. **[milestone] Hysteresis thresholds in robust z-units (median/MAD of the ridge response),**
   high 10 / low 4, min component 30 px. Absolute thresholds label noise in the early, nearly empty
   frames. A per-frame robust scale keeps empty frames empty (docstring of `sato_mask`).
3. **[milestone] Per-frame 1st/99.8th percentile normalization.** Luminescence counts are heavy-tailed
   and vary across days. Measured on the raw TIFFs: the 99.8th percentile is typically 8-43 counts,
   but at least one frame (HL11-R007) has a 99.8th percentile of ~11,300, so global normalization would
   wash out the series.
4. **[milestone] 2x downsampling (`shrink.py`, 2x2 block mean).** The milestone ran on CPU (1000 steps),
   and full-resolution 4096x2048 frames did not fit the time and memory budget.
5. **[final] Lossless, compact cache.** `shrink.py --sum16` stores the 2x2 block *sum* as zlib-compressed
   uint16. All downstream steps use per-frame percentile normalization, which is invariant to the factor
   of 4, so this is exactly equivalent to the block mean (max raw count is ~11.6k, so the sum fits in uint16).
   7.6 GB of raw TIFFs become 0.6 GB. Sato labels and ridge z-maps are precomputed once (`run_all.py prepare`).
6. **[milestone] HL15 folder naming.** HL15's R036-R040 folders end in `_registered`, not `_aligned`.
   Experiment and rhizotron IDs are parsed from the filename (`FNAME_RE`), not the folder name,
   so all 489 frames are indexed (294/102/93 train/val/test).
7. **[milestone] Explicit split.** `default_split` treats R006-R040 of an experiment as one list and
   would hold out only R039/R040. The milestone passed `--val`/`--test` explicitly: R009+R039 val,
   R010+R040 test, per experiment. The final suite hard-codes the same split.
8. **[final] Stitching seam location was checked, not assumed.** For every frame, `prepare` records the
   row with the largest jump in row-mean intensity (`cache/prep/seam_check.json`): row 1022-1023 (= H/2
   at 2x-down) in 139 frames, and rows 2035-2037 (bottom edge) in 272 frames. The seam stratum is
   rows H/2 ± 32.

## Training

9. **[milestone] Root-biased crops.** Roots cover about 1% of pixels, so half the crops are centred on a
   label pixel. Otherwise most batches are empty background.
10. **[milestone] Grayscale ImageNet init.** RGB conv1 weights are summed into one input channel.
    (In the milestone they were loaded from a local torchvision checkpoint. The final suite uses smp's
    ImageNet weights, which do the same summation for `in_channels=1`.)
11. **[milestone] Frequent checkpoints plus a watchdog.** The milestone machine restarted mid-run.
    `watch.sh` relaunched `run_rest.sh`, which skipped finished runs. The final runner keeps that design:
    `done.json` marks a finished run, and `ckpt.pt` (every 500 steps, written atomically) holds model,
    optimizer, scheduler and all RNG states. A kill/resume cycle was tested in the smoke test.
12. **[final] Resume bug found in the smoke test.** Checkpoints were loaded with `map_location=<gpu>`,
    which moved the CPU RNG state onto the device and crashed on resume. They are now loaded to CPU.
13. **[final] Final checkpoint instead of best-on-val checkpoint.** The milestone saved the checkpoint
    with the best val Dice. The final suite uses a cosine schedule that ends at lr=0 and keeps the last
    weights. Validation is then used for exactly one thing, the threshold (below), so it is not used
    twice for selection.
14. **[final] Decision threshold chosen on validation.** The grid is 0.20-0.80 in steps of 0.05, maximizing
    val Dice against the labels the run was trained on. Self-trained runs use the fused labels on val,
    because the teacher never predicts on val or test. The milestone used a fixed 0.5. The val Dice at 0.5
    is also stored (`eval_val.json`).
15. **[final] Steps and crops.** 3000 steps, 256x256 crops, batch 8, Adam 3e-4 with cosine decay
    (milestone: 1000 steps, 192 crops, on CPU). bf16 autocast on GPU.
16. **[final] Cheaper monotonic loss.** The milestone ran the ConvLSTM twice, on windows t-k..t and
    t-k+1..t+1 (2(k+1) encoder passes). The final model encodes t-k..t+1 once (k+2 passes) and reads
    the causal hidden state at t and at t+1. Side effect: during training, the t+1 output has seen k+1
    previous frames instead of k. The loss is unchanged: seg(t) + seg(t+1) + λ·mean(relu(p_t − p_{t+1})).
17. **[final] λ=0 "paired" control.** Mono runs see two labelled frames per sample, so a gain could
    come from the extra supervision rather than the monotonic term. The λ=0 run uses the identical
    paired pipeline with the mono term switched off.
18. **[final] Better first-layer init for stacked frames.** Milestone: the pretrained filter was spread
    evenly over the k+1 input frames (`/ (k+1)`), which blurs the current frame with history at init.
    Final: the current frame gets the full pretrained filter and history channels start at zero, so the
    stacked model *equals* the single-frame U-Net at init and has to learn to use the history. Both
    inits are run (main table vs. architecture ablation).

## Labels

19. **[final] Temporal pseudo-label fusion.** F_0 = S_0. F_t = S_t ∪ (F_{t−1} ∩ {z_t ≥ c}), then
    components under 30 px are removed. Roots persist, so yesterday's label is kept wherever today's ridge
    response still clears a lower bar than the hysteresis low (4). c = 2 was fixed *before* training
    (half the low threshold). c ∈ {1, 3} are reported as sensitivity (`tab_label_vanish.tex`). Fusion
    lowers label vanish by construction, so the label-vanish table describes the labels and is not
    evidence for the model. What matters is whether models trained on fused labels vanish less than
    models trained on Sato labels, measured against the *same* reference.
20. **[final] Self-training gated by ridge evidence.** Teacher = ConvLSTM + mono trained on fused labels.
    Its train-set predictions are added only where z_t ≥ c, then temporal fusion is applied again.
    The gate keeps the teacher from adding pixels with no image support (confirmation bias). There is one round only.

## Evaluation

21. **[milestone] Vanish rate.** The fraction of predicted root pixels at t with no prediction within 1 px at
    t+1 (1 px tolerates registration jitter). It is label-free.
22. **[final] Area-normalized vanish.** Vanish rate divides by predicted area, so over-predicting lowers it.
    Two more variants are reported: vanished px / Sato-label area at t ("vanish/label"), and skeleton vanish
    (centre-line pixels only, so root thickness does not matter).
23. **[final] Statistics.** There are 6 test rhizotrons (2 per experiment × 3 experiments). 95% CIs come from a
    rhizotron-level cluster bootstrap (2000 resamples) of the frame-weighted mean. Seeds are averaged per
    frame first. Paired tests use the Wilcoxon signed-rank test on per-frame differences, Holm-corrected
    within each table. Frames within a series are correlated, so frame-level p-values are optimistic. The
    cluster-bootstrap CI of the difference is the more conservative statement.
24. **[final] Best model chosen on validation only**: lowest val vanish among seed-0 runs whose val Dice is
    within 0.02 of the U-Net (`best_model.json`). The qualitative figure and tip tracking use this model.
25. **[final] Tip tracking needs no training.** Tips are skeleton endpoints of predicted masks (skeleton
    components < 20 px dropped). Consecutive days are linked with the Hungarian algorithm, gated at 60 px
    (2x-down). Rates are reported in px/day at 2x-down because no mm/px calibration is available here.

## Changes made during the final GPU run (Dec 4)

26. **[final] Threshold grid widened to 0.95.** The first U-Net run picked 0.80, the top of the original
    0.20-0.80 grid, and validation Dice was still rising there. A threshold at the edge of the search range
    means the range is wrong, so the grid now runs to 0.95.
27. **[final] Predictions held to the label rule (components under 30 px removed).** The first U-Net scored
    test Dice 0.708 (frame mean), while the median frame scored 0.853. In the first quarter of each series it
    predicted ~11x the label area. Inspection (`diag/early_overpred.png`) showed salt-and-pepper speckle:
    on near-empty frames, percentile normalization stretches sensor noise to full contrast and the network
    fires on it. The pseudo-labels already drop components under 30 px, so predictions now get the same rule.
    U-Net test Dice went from 0.708 to 0.903 and vanish rate from 0.223 to 0.144. Unpruned Dice is still
    stored (`dice_raw`). Pooled (pixel-weighted) Dice is reported next to frame-mean Dice, because the frame mean
    gives a near-empty day the same weight as a mature one.
28. **[final] 16-px region-of-interest margin.** With pruning, the ConvLSTM and stacked models still
    over-predicted 3x on early frames. Inspection (`diag/clstm_q1.png`) showed thin lines along the bottom
    and left frame edges. Registration leaves all-zero bands of up to 11 rows and 8 columns, and the step at
    their edge looks like a ridge that is present *every day*. Temporal models learn that persistence means
    root, so they pick it up and the single-frame U-Net largely does not. Border pixels cannot be roots, so
    every model's predictions are zeroed within 16 px of the frame edge. Disclosure: this artifact was found
    while diagnosing test-set predictions. The fix is model-agnostic and applied to all runs, but it was not
    chosen on validation.
29. **[final] Faint roots are penalized by pseudo-label Dice.** In mature frames, the pixels the ConvLSTM
    adds beyond the U-Net mostly lie on faint but visible roots (`diag/clstm_early.png`, HL11-R040 t=9-11).
    The Sato label area of that rhizotron *shrinks* from 37.9k to 22.3k px over those days as luminescence
    dims. Dice against these labels counts recovered faint roots as false positives.
30. **[final] One GPU session, breadth-first order.** Colab allowed only one concurrent GPU session, so
    the planned second worker (run claims in `claim.json`, reverse order) could not run. The runner still
    supports it. Runs were reordered: main models seed 0, label refinement, seed 1, then the key ablations,
    then seed 2. If time runs out, every question then has at least one answer.
31. **[final] Bug found on the GPU.** macOS `tar` added AppleDouble `._*.tif` files to the cache, which
    crashed the indexer on Linux. Names starting with `._` are now skipped.
