#!/usr/bin/env python3
"""Evidence brief for the report's Analysis section, computed from finished runs only.

  python diagnostics.py --work <W> --results <R>      # writes <R>/analysis_brief.md

Each numbered finding states the number and where it comes from; nothing is typed in by hand.
"""
import argparse, json, os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def load(work):
    runs = {}
    for d in sorted(Path(work, "runs").iterdir()):
        if (d / "done.json").exists():
            f = pd.read_csv(d / "test_frames.csv")
            f["early"] = f.t / (f["T"] - 1).clip(lower=1) <= 0.25
            v = json.load(open(d / "eval_val.json"))
            runs[d.name] = (f, v)
    return runs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", required=True); p.add_argument("--results", required=True)
    a = p.parse_args()
    runs = load(a.work)
    out = ["# Evidence brief for the Analysis section (auto-generated from finished runs)\n",
           f"Finished runs: {len(runs)} ({', '.join(runs)})\n"]

    # 1. validation threshold is bimodal and predicts early-frame failure
    rows = []
    for n, (f, v) in runs.items():
        rows.append(dict(run=n, thr=v["threshold"], val_dice=v["val_dice"], test_dice=f.dice.mean(),
                         early_dice=f[f.early].dice.mean(), late_dice=f[~f.early].dice.mean(),
                         early_area_ratio=(f[f.early].pred_area.sum() / max(f[f.early].lab_area.sum(), 1))))
    T = pd.DataFrame(rows).round(3)
    hi = T[T.thr >= 0.9]; lo = T[T.thr < 0.9]
    out.append("## 1. Two training outcomes, visible on validation\n")
    out.append(f"Runs whose validation-selected threshold is >= 0.9: {len(hi)}; < 0.9: {len(lo)}.\n")
    if len(hi) and len(lo):
        out.append(f"- Early-frame (first quarter) test Dice: {hi.early_dice.mean():.3f} (thr >= 0.9) vs {lo.early_dice.mean():.3f} (thr < 0.9).\n"
                   f"- Later-frame test Dice: {hi.late_dice.mean():.3f} vs {lo.late_dice.mean():.3f}.\n"
                   f"- Predicted / label area in early frames: {hi.early_area_ratio.mean():.2f} vs {lo.early_area_ratio.mean():.2f}.\n")
    out.append("\n" + T.to_markdown(index=False) + "\n")

    # 2. model vanishing follows label (signal) vanishing
    out.append("\n## 2. Model vanishing follows the signal's own day-to-day drops\n")
    lab_f = Path(a.results) / "label_vanish_frames.csv"
    if lab_f.exists():
        L = pd.read_csv(lab_f)
        L = L[(L.labels == "sato") & (L.split == "test")][["rz", "t", "vanish"]].rename(columns={"vanish": "lab_vanish"})
        for n, (f, _) in runs.items():
            f = f.sort_values(["rz", "t"]).copy()
            f["area_drop"] = 1 - f.groupby("rz").lab_area.shift(-1) / f.lab_area.clip(lower=1)
            m = f.merge(L, on=["rz", "t"]).dropna(subset=["vanish", "lab_vanish", "area_drop"])
            if len(m) > 5:
                out.append(f"- {n}: Spearman rho(model vanish, label vanish) = {spearmanr(m.vanish, m.lab_vanish).correlation:.2f}; "
                           f"rho(model vanish, label-area drop t->t+1) = {spearmanr(m.vanish, m.area_drop).correlation:.2f} (n = {len(m)} transitions)\n")

    # 3. where errors are: faint vs bright, seam, early vs late
    out.append("\n## 3. Where the errors are (test, per run)\n")
    S = []
    for n, (f, _) in runs.items():
        S.append(dict(run=n, recall_faint=f.recall_faint.mean(), recall_bright=f.recall_bright.mean(),
                      dice_seam=f.dice_seam.mean(), dice_offseam=f.dice_offseam.mean(),
                      vanish_early=f[f.early].vanish.mean(), vanish_late=f[~f.early].vanish.mean()))
    out.append(pd.DataFrame(S).round(3).to_markdown(index=False) + "\n")

    # 4. is vanish rate confounded by predicted area?
    out.append("\n## 4. Is vanish rate confounded by predicted area?\n")
    C = []
    for n, (f, _) in runs.items():
        g = f.dropna(subset=["vanish"])
        g = g[g.lab_area > 0]
        C.append(dict(run=n, rho_vanish_vs_area_ratio=spearmanr(g.vanish, g.pred_area / g.lab_area).correlation,
                      mean_area_ratio=(g.pred_area / g.lab_area).median(), vanish=g.vanish.mean(), vanish_per_label=g.vanish_per_label.mean(),
                      vanish_skel=g.vanish_skel.mean()))
    out.append(pd.DataFrame(C).round(3).to_markdown(index=False) + "\n")
    out.append("If rho is negative, over-predicting models get a lower vanish rate partly by dilution; compare vanish_per_label and vanish_skel.\n")

    # 5. seed spread for identical configurations
    out.append("\n## 5. Seed spread (identical configuration, different seed)\n")
    base = {}
    for n, (f, v) in runs.items():
        k = n.rsplit("_s", 1)[0]
        base.setdefault(k, []).append((n, f.dice.mean(), f[~f.early].dice.mean(), f.vanish.mean(), v["threshold"]))
    for k, lst in base.items():
        if len(lst) > 1:
            out.append(f"- {k}: " + "; ".join(f"{n}: Dice {d:.3f}, late {dl:.3f}, vanish {va:.3f}, thr {t:.2f}" for n, d, dl, va, t in lst) + "\n")

    st = Path(a.work, "labels_selftrain_stats.json")
    if st.exists():
        d = json.load(open(st)); f_ = sum(v["area_fused"] for v in d.values()); s_ = sum(v["area_self"] for v in d.values())
        mx = max(100 * (v["area_self"] / max(v["area_fused"], 1) - 1) for v in d.values())
        out.append(f"\n## 6. Self-training label change\nTeacher predictions (gated by ridge z >= 2) changed training-label area by {100 * (s_ / f_ - 1):+.1f}% "
                   f"over {len(d)} training rhizotrons (max {mx:+.1f}% on one rhizotron).\n")

    Path(a.results, "analysis_brief.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
