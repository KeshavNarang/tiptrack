"""Tables, statistics and figures for the TipTrack report. Called by run_all.py after every run.

Every number written here is computed from files produced by finished runs (W/runs/<name>/done.json,
test_frames.csv, eval_val.json, masks_test.npz) or from the pseudo-labels; cells for runs that have
not finished print as "--".
"""
import csv, json, math
from collections import defaultdict
from pathlib import Path

import numpy as np

B_BOOT = 2000
TIP_GATE = 60       # px at 2x-down: max tip displacement between consecutive frames
TIP_MIN_SKEL = 20   # skeleton components shorter than this are ignored for tips
TIP_MOVE = 3        # px: a link counts as a moving tip above this displacement
QUAL_CROP = 320


def report(a, D=None):
    import pandas as pd
    import run_all as RA
    res = Path(a.results); res.mkdir(parents=True, exist_ok=True); (res / "figures").mkdir(exist_ok=True)
    work = Path(a.work)
    S = {c["name"]: c for c in RA.suite()}
    runs, frames = [], []
    for name, c in S.items():
        rd = work / "runs" / name
        if not (rd / "done.json").exists():
            continue
        done = json.load(open(rd / "done.json")); val = json.load(open(rd / "eval_val.json"))
        tr = json.load(open(rd / "train.json"))
        df = pd.read_csv(rd / "test_frames.csv"); df["run"] = name
        frames.append(df)
        runs.append(dict(run=name, prio=c["prio"], group=c["group"], row=c["row"], seed=c["seed"], labels=c["labels"],
                         threshold=val["threshold"], val_ref=val["val_ref"], val_dice=val["val_dice"], val_vanish=val["val_vanish"],
                         **{f"test_{m}": float(np.nanmean(df[m])) for m in METRICS if m in df},
                         train_min=done["train_sec"] / 60, eval_min=done["eval_sec"] / 60, gpu=tr.get("gpu"), steps=tr["steps"],
                         smoke=done.get("smoke", False)))
    R = pd.DataFrame(runs)
    F = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    md = ["# TipTrack results (auto-generated; every cell comes from a finished run)\n"]
    if len(R) and R["smoke"].any():
        md.append("**SMOKE TEST OUTPUT: tiny subset, a few steps. Not results.**\n")
    if len(R):
        R.to_csv(res / "runs_summary.csv", index=False)
        R[["run", "prio", "gpu", "steps", "train_min", "eval_min"]].to_csv(res / "runtime.csv", index=False)
        F.to_csv(res / "test_frames_all.csv", index=False)
    md += label_tables(a, D, res)
    if len(R):
        md += main_tables(R, F, res)
        md += report_tables(R, F, res)
        md += ablation_table(R, F, res, "arch", "clstm_base_s0", "ConvLSTM k=2, bottleneck (reference)", "tab_arch")
        md += ablation_table(R, F, res, "loss", "clstm_base_s0", "ConvLSTM, no mono loss (reference)", "tab_loss",
                             extra=[("clstmmono_base_s0", "$\\lambda$=1")])
        md += refinement_table(R, F, res)
        md += strata_table(R, F, res)
        md += lambda_figure(R, F, res)
        best = select_best(R, res)
        md += tip_tables(a, R, res, best)
        md += qualitative(a, D, R, F, res, best)
        md += ["\n## Runtime\n", to_md(R[["run", "gpu", "steps", "train_min", "eval_min"]].round(1))]
    open(res / "results.md", "w").write("\n".join(md) + "\n")
    print(f"report -> {res}/results.md ({len(R)} finished runs)", flush=True)


METRICS = ["dice", "iou", "cldice", "dice_fused", "vanish", "vanish_per_label", "vanish_skel",
           "dice_seam", "dice_offseam", "recall", "recall_faint", "recall_bright"]


# ----------------------------------------------------------------------------- stats
def seed_avg(F, names):
    """Per-frame metrics averaged over the given runs (seeds)."""
    sub = F[F.run.isin(names)]
    return sub.groupby(["rz", "t"], as_index=False)[[c for c in sub.columns if c in METRICS + ["T"]]].mean()


def cluster_boot(df, col, rng=None):
    """Rhizotron-level bootstrap of the frame-weighted mean; returns mean, lo, hi."""
    d = df[["rz", col]].dropna()
    if not len(d):
        return (float("nan"),) * 3
    g = d.groupby("rz")[col].agg(["sum", "count"])
    s, n = g["sum"].values, g["count"].values
    rng = rng or np.random.default_rng(0)
    idx = rng.integers(0, len(s), size=(B_BOOT, len(s)))
    boots = s[idx].sum(1) / n[idx].sum(1)
    return float(s.sum() / n.sum()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def pooled_dice(df, rng=None):
    """Pixel-pooled Dice (2*sum inter / sum(pred+label)) with rhizotron-level bootstrap CI.
    Frame-mean Dice weights a near-empty early frame like a mature one; pooled Dice weights by root area."""
    d = df.copy()
    if "inter" not in d:
        d["inter"] = d["recall"] * d["lab_area"]
    g = d.groupby("rz").agg(i=("inter", "sum"), s=("pred_area", "sum"), l=("lab_area", "sum"))
    num, den = 2 * g.i.values, (g.s + g.l).values
    rng = rng or np.random.default_rng(0)
    idx = rng.integers(0, len(num), size=(B_BOOT, len(num)))
    b = num[idx].sum(1) / den[idx].sum(1)
    return float(num.sum() / den.sum()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def paired(fa, fb, col):
    """Paired difference a-b on common frames: mean, cluster-bootstrap CI, frame-level Wilcoxon p, n."""
    from scipy.stats import wilcoxon
    m = fa[["rz", "t", col]].merge(fb[["rz", "t", col]], on=["rz", "t"], suffixes=("_a", "_b")).dropna()
    if len(m) < 3:
        return dict(diff=float("nan"), lo=float("nan"), hi=float("nan"), p=float("nan"), n=len(m))
    m["d"] = m[f"{col}_a"] - m[f"{col}_b"]
    mean, lo, hi = cluster_boot(m, "d")
    try:
        p = float(wilcoxon(m["d"]).pvalue) if (m["d"] != 0).any() else 1.0
    except ValueError:
        p = float("nan")
    return dict(diff=mean, lo=lo, hi=hi, p=p, n=len(m))


def holm(ps):
    ps = np.asarray(ps, float); out = np.full(len(ps), np.nan)
    ok = ~np.isnan(ps); idx = np.argsort(np.where(ok, ps, np.inf)); m = ok.sum(); run = 0.0
    for r, i in enumerate(idx[:m]):
        run = max(run, min(1.0, (m - r) * ps[i])); out[i] = run
    return out


# ----------------------------------------------------------------------------- formatting
def f3(x):
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def fci(m, lo, hi):
    return "--" if math.isnan(m) else f"{m:.3f} [{lo:.3f}, {hi:.3f}]"


def fp(p):
    return "--" if p is None or math.isnan(p) else ("<0.001" if p < 1e-3 else f"{p:.3f}")


def to_md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out) + "\n"


def write_tex(path, header, rows, align=None):
    align = align or "l" + "c" * (len(header) - 1)
    L = [r"\begin{tabular}{" + align + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for r in rows:
        L.append(r"\midrule" if r == "MIDRULE" else " & ".join(str(x).replace("%", r"\%") for x in r) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(path, "w").write("\n".join(L) + "\n")


def md_table(header, rows):
    out = ["| " + " | ".join(h.replace("$\\lambda$", "λ").replace("$\\uparrow$", "↑").replace("$\\downarrow$", "↓") for h in header) + " |",
           "|" + "---|" * len(header)]
    for r in rows:
        if r != "MIDRULE":
            out.append("| " + " | ".join(str(x).replace("$\\lambda$", "λ") for x in r) + " |")
    return "\n".join(out) + "\n"


def names_for(R, prefix_row, group, labels="base"):
    return list(R[(R.row == prefix_row) & (R.group == group) & (R.labels == labels)].run)


# ----------------------------------------------------------------------------- label tables
def label_tables(a, D, res):
    import run_all as RA
    import pandas as pd
    f = res / "label_vanish_frames.csv"
    if not f.exists():
        if D is None:
            D = RA.Data(a.data, smoke=a.smoke)
        rows = []
        for rz in D.idx:
            S, Z = D.lab["base"][rz], D.zq[rz]
            sets = {"sato": S}
            for c in (1.0, 2.0, 3.0):
                sets[f"fused_c{c:g}"] = D.lab["fused"][rz] if c == RA.CARRY_Z else RA.temporal_fuse(S, Z, c)
            for nm, L in sets.items():
                for t in range(len(L) - 1):
                    v = RA.vanished(L[t], L[t + 1])
                    rows.append(dict(rz=rz, split=RA.split_of(rz), t=t, labels=nm, area=int(L[t].sum()), sato_area=int(S[t].sum()),
                                     vanish=float(v.sum() / L[t].sum()) if L[t].any() else float("nan"),
                                     vanish_per_label=float(v.sum() / S[t].sum()) if S[t].any() else float("nan")))
        RA.write_csv(f, rows)
    L = pd.read_csv(f)
    hdr = ["Labels", "Vanish (all)", "Vanish (test) [95% CI]", "Vanish / Sato area (test)", "Area vs. Sato"]
    out = []
    for nm, lab in (("sato", "Sato pseudo-labels (milestone)"), ("fused_c3", "Temporal fusion, $z_{carry}$=3"),
                    ("fused_c2", "Temporal fusion, $z_{carry}$=2 (used)"), ("fused_c1", "Temporal fusion, $z_{carry}$=1")):
        d = L[L.labels == nm]
        if not len(d):
            continue
        te = d[d.split == "test"]
        out.append([lab, f3(float(np.nanmean(d.vanish))), fci(*cluster_boot(te, "vanish")), f3(float(np.nanmean(te.vanish_per_label))),
                    f"{100 * (d.area.sum() / max(d.sato_area.sum(), 1) - 1):+.1f}%"])
    write_tex(res / "tab_label_vanish.tex", hdr, out)
    return ["\n## Pseudo-label temporal consistency (no training)\n", md_table(hdr, out)]


# ----------------------------------------------------------------------------- main table
MAIN_ROWS = ["U-Net (single frame)", "Stacked frames, centre init", "ConvLSTM", "ConvLSTM + mono ($\\lambda$=1)"]


def main_tables(R, F, res):
    hdr = ["Method", "Seeds", "Dice $\\uparrow$", "Pooled Dice $\\uparrow$", "clDice $\\uparrow$", "Vanish $\\downarrow$", "Vanish/label $\\downarrow$", "Skel. vanish $\\downarrow$"]
    rows, avg = [], {}
    for row in MAIN_ROWS:
        ns = names_for(R, row, "main")
        if not ns:
            rows.append([row, 0] + ["--"] * 6); continue
        fa = seed_avg(F, ns); avg[row] = fa
        sd = R[R.run.isin(ns)]
        sdd = f" ± {sd.test_dice.std():.3f}" if len(ns) > 1 else ""
        fsum = F[F.run.isin(ns)].groupby(["rz", "t"], as_index=False)[["pred_area", "lab_area", "recall"] + (["inter"] if "inter" in F else [])].mean()
        rows.append([row, len(ns), fci(*cluster_boot(fa, "dice")) + sdd, fci(*pooled_dice(fsum)), f3(fa.cldice.mean()),
                     fci(*cluster_boot(fa, "vanish")), f3(fa.vanish_per_label.mean()), f3(fa.vanish_skel.mean())])
    write_tex(res / "tab_main.tex", hdr, rows, "lccccccc")
    out = ["\n## Main results (test: R010+R040 of HL06/HL11/HL15, 93 frames; mean over seeds, rhizotron-bootstrap 95% CI, ± = s.d. over seeds)\n",
           md_table(hdr, rows)]
    # significance vs U-Net
    base = avg.get(MAIN_ROWS[0])
    hdr2 = ["Comparison vs. U-Net", "$\\Delta$Dice [95% CI]", "$p_{Holm}$", "$\\Delta$Vanish [95% CI]", "$p_{Holm}$", "$n$ frames"]
    comps = []
    if base is not None:
        u = R[(R.row == MAIN_ROWS[0]) & (R.group == "main")]
        for row in MAIN_ROWS[1:]:
            if row in avg:  # seed-matched: average only seeds both models have
                r_ = R[(R.row == row) & (R.group == "main")]
                common = sorted(set(r_.seed) & set(u.seed))
                if not common:
                    continue
                fa_ = seed_avg(F, list(r_[r_.seed.isin(common)].run)); fb_ = seed_avg(F, list(u[u.seed.isin(common)].run))
                comps.append((row + f" (seeds {','.join(map(str, common))})", paired(fa_, fb_, "dice"), paired(fa_, fb_, "vanish")))
    ph = holm([c[1]["p"] for c in comps] + [c[2]["p"] for c in comps])
    rows2 = []
    for i, (row, d, v) in enumerate(comps):
        rows2.append([row, fci(d["diff"], d["lo"], d["hi"]), fp(ph[i]), fci(v["diff"], v["lo"], v["hi"]), fp(ph[len(comps) + i]), d["n"]])
    write_tex(res / "tab_main_stats.tex", hdr2, rows2)
    with open(res / "stats_main.json", "w") as f:
        json.dump([dict(row=r, dice=d, vanish=v) for r, d, v in comps], f, indent=1)
    out += ["\nPaired (seed-averaged per-frame) differences vs. U-Net; Wilcoxon signed-rank on frames, Holm-corrected over the 2x3 tests.\n",
            md_table(hdr2, rows2)]
    return out


def ablation_table(R, F, res, group, ref, ref_label, fname, extra=()):
    hdr = ["Variant (seed 0)", "Dice $\\uparrow$", "clDice $\\uparrow$", "Vanish $\\downarrow$", "Vanish/label $\\downarrow$",
           "$\\Delta$Dice ($p_{Holm}$)", "$\\Delta$Vanish ($p_{Holm}$)"]
    done = set(R.run)
    items = [(ref, ref_label)] + list(extra) + [(n, R[R.run == n].row.iloc[0]) for n in R[(R.group == group) & (R.seed == 0)].run]
    items = [(n, l) for n, l in items if n in done]
    if not items:
        return []
    fr = {n: F[F.run == n] for n, _ in items}
    comps = [(n, paired(fr[n], fr[ref], "dice"), paired(fr[n], fr[ref], "vanish")) for n, _ in items if n != ref and ref in done]
    ph = holm([c[1]["p"] for c in comps] + [c[2]["p"] for c in comps])
    cm = {n: (d, v, ph[i], ph[len(comps) + i]) for i, (n, d, v) in enumerate(comps)}
    rows = []
    for n, lab in items:
        f = fr[n]
        if n in cm:
            d, v, pd_, pv = cm[n]
            dd, dv = f"{d['diff']:+.3f} ({fp(pd_)})", f"{v['diff']:+.3f} ({fp(pv)})"
        else:
            dd = dv = "--"
        rows.append([lab, f3(f.dice.mean()), f3(f.cldice.mean()), f3(f.vanish.mean()), f3(f.vanish_per_label.mean()), dd, dv])
    write_tex(res / f"{fname}.tex", hdr, rows)
    title = {"arch": "Architecture ablations", "loss": "Loss ablations"}[group]
    return [f"\n## {title} (test, seed 0; Δ vs. first row, frame-level Wilcoxon, Holm within table)\n", md_table(hdr, rows)]


def refinement_table(R, F, res):
    hdr = ["Model", "Training labels", "Seeds", "Dice vs. Sato", "Dice vs. fused", "Vanish $\\downarrow$", "Vanish/label $\\downarrow$", "$\\Delta$Vanish vs. Sato-trained ($p$)"]
    pairs = [("U-Net (single frame)", "U-Net"), ("ConvLSTM", "ConvLSTM"), ("ConvLSTM + mono ($\\lambda$=1)", "ConvLSTM + mono")]
    rows, ps, slots = [], [], []
    for main_row, lab_row in pairs:
        base_ns = names_for(R, main_row, "main")
        base_ns0 = [n for n in base_ns if R[R.run == n].seed.iloc[0] in set(R[(R.row == lab_row) & (R.group == "labels")].seed)]
        for lset, lname in (("base", "Sato"), ("fused", "Temporal fusion"), ("selftrain", "Fusion + self-training")):
            ns = base_ns if lset == "base" else names_for(R, lab_row, "labels", lset)
            if not ns:
                continue
            fa = seed_avg(F, ns)
            cell = "--"
            if lset != "base" and base_ns:
                seeds = set(R[R.run.isin(ns)].seed)
                bn = [n for n in base_ns if R[R.run == n].seed.iloc[0] in seeds]
                if bn:
                    v = paired(fa, seed_avg(F, bn), "vanish"); ps.append(v["p"]); slots.append(len(rows)); cell = v
            rows.append([lab_row, lname, len(ns), f3(fa.dice.mean()), f3(fa.dice_fused.mean()), f3(fa.vanish.mean()),
                         f3(fa.vanish_per_label.mean()), cell])
    ph = holm(ps)
    for i, s in enumerate(slots):
        v = rows[s][-1]; rows[s][-1] = f"{v['diff']:+.3f} ({fp(ph[i])})"
    if not rows:
        return []
    write_tex(res / "tab_label_refinement.tex", hdr, rows)
    return ["\n## Label refinement: training on fused / self-trained labels (test; seed-matched comparison, Holm over table)\n",
            md_table(hdr, rows)]


def strata_table(R, F, res):
    hdr = ["Method", "Dice early", "Dice late", "Dice seam", "Dice off-seam", "Recall faint", "Recall bright", "Vanish early", "Vanish late"]
    rows = []
    for row in MAIN_ROWS:
        ns = names_for(R, row, "main")
        if not ns:
            continue
        fa = seed_avg(F, ns)
        early = fa.t / (fa["T"] - 1).clip(lower=1) <= 0.25  # first quarter of each series (near-empty frames)
        rows.append([row, f3(fa[early].dice.mean()), f3(fa[~early].dice.mean()), f3(fa.dice_seam.mean()), f3(fa.dice_offseam.mean()),
                     f3(fa.recall_faint.mean()), f3(fa.recall_bright.mean()), f3(fa[early].vanish.mean()), f3(fa[~early].vanish.mean())])
    if not rows:
        return []
    write_tex(res / "tab_strata.tex", hdr, rows)
    return ["\n## Stratified errors (test, seed-averaged). Early = first quarter of each series; seam = rows within ±32 px of H/2; "
            "faint/bright = label pixels below/above the frame's median label-pixel intensity\n", md_table(hdr, rows)]


def lambda_figure(R, F, res):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pts = []
    for n, lam in (("clstmpair_l0_s0", 0), ("clstmmono_l0.1_s0", 0.1), ("clstmmono_l0.3_s0", 0.3), ("clstmmono_base_s0", 1), ("clstmmono_l3_s0", 3)):
        f = F[F.run == n]
        if len(f):
            pts.append((lam, f.dice.mean(), f.vanish.mean()))
    if len(pts) < 2:
        return []
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.6))
    lam = [p[0] for p in pts]; x = [max(l, 0.03) for l in lam]
    ax[0].plot(x, [p[1] for p in pts], "o-", color="#3b6ea8"); ax[0].set_ylabel("test Dice")
    ax[1].plot(x, [p[2] for p in pts], "o-", color="#c0504d"); ax[1].set_ylabel("test vanish rate")
    for a_ in ax:
        a_.set_xscale("log"); a_.set_xticks(x); a_.set_xticklabels([f"{l:g}" for l in lam]); a_.set_xlabel("$\\lambda$ (mono loss)")
        a_.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(res / "figures" / "lambda_sweep.pdf"); plt.savefig(res / "figures" / "lambda_sweep.png", dpi=150); plt.close()
    return ["\n![lambda sweep](figures/lambda_sweep.png)\n"]


def select_best(R, res):
    """Best temporal model chosen on VALIDATION only: lowest val vanish among seed-0 runs with val Dice >= U-Net val Dice - 0.02."""
    u = R[R.run == "unet_base_s0"]
    if not len(u):
        return None
    cand = R[(R.seed == 0) & (R.run != "unet_base_s0") & (R.val_dice >= float(u.val_dice.iloc[0]) - 0.02) & R.val_vanish.notna()]
    if not len(cand):
        return None
    best = cand.sort_values("val_vanish").iloc[0]
    json.dump({"best": best.run, "rule": select_best.__doc__, "val_dice": best.val_dice, "val_vanish": best.val_vanish,
               "unet_val_dice": float(u.val_dice.iloc[0]), "unet_val_vanish": float(u.val_vanish.iloc[0])},
              open(res / "best_model.json", "w"), indent=1)
    return best.run


# ----------------------------------------------------------------------------- tip tracking
def load_masks(work, run):
    z = np.load(Path(work) / "runs" / run / "masks_test.npz")
    return {rz: np.unpackbits(z[rz], axis=-1).astype(bool) for rz in z.files}


def tips_of(m):
    from skimage.morphology import skeletonize
    from skimage.measure import label
    from scipy.ndimage import convolve
    sk = skeletonize(m)
    lab = label(sk, connectivity=2); sz = np.bincount(lab.ravel()); keep = sz >= TIP_MIN_SKEL; keep[0] = False
    sk = keep[lab]
    nb = convolve(sk.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant") - 1
    return np.argwhere(sk & (nb == 1))


def track_run(work, run, hours):
    from scipy.optimize import linear_sum_assignment
    M = load_masks(work, run)
    links, stats = [], []
    for rz, ms in M.items():
        ms = ms[..., :ms.shape[-1]]
        tips = [tips_of(m) for m in ms]
        ids = [np.arange(len(tips[0]))]; nxt = len(tips[0]); lengths = defaultdict(int)
        for i in ids[0]:
            lengths[i] = 1
        for t in range(len(ms) - 1):
            a, b = tips[t], tips[t + 1]
            new = np.full(len(b), -1)
            nl = 0
            if len(a) and len(b):
                d = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
                ri, ci = linear_sum_assignment(np.where(d <= TIP_GATE, d, 1e6))
                dh = max(hours[rz][t + 1] - hours[rz][t], 1e-6)
                for i, j in zip(ri, ci):
                    if d[i, j] <= TIP_GATE:
                        new[j] = ids[t][i]; nl += 1
                        links.append(dict(rz=rz, t=t, y=int(a[i, 0]), x=int(a[i, 1]), dy=int(b[j, 0] - a[i, 0]), dx=int(b[j, 1] - a[i, 1]),
                                          dist=float(d[i, j]), rate_px_day=float(d[i, j] / dh * 24)))
            for j in range(len(b)):
                if new[j] < 0:
                    new[j] = nxt; nxt += 1
                lengths[new[j]] += 1
            ids.append(new)
            stats.append(dict(rz=rz, t=t, tips=len(a), linked=nl))
        stats.append(dict(rz=rz, t=len(ms) - 1, tips=len(tips[-1]), linked=float("nan"), track_lengths=list(lengths.values())))
    return links, stats


def tip_tables(a, R, res, best):
    import pandas as pd
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import run_all as RA
    runs = [r for r in ("unet_base_s0", best) if r and r in set(R.run)]
    if not runs:
        return []
    hours = {}
    with open(Path(a.data) / "frames.csv") as f:
        for r in csv.DictReader(f):
            hours.setdefault(r["rz"], {})[int(r["t"])] = float(r["hours"])
    hdr = ["Model", "Tips / frame", "Tip link rate", "Mean track length (frames)", "Tracks $\\geq$3 frames", "Moving links", "Median growth (px/day)"]
    rows, allinks = [], {}
    for run in runs:
        cache = res / "tips" / f"{run}.json"
        cache.parent.mkdir(exist_ok=True)
        if cache.exists():
            links, stats = json.load(open(cache))
        else:
            links, stats = track_run(a.work, run, hours)
            json.dump([links, stats], open(cache, "w"))
        st = pd.DataFrame(stats); L = pd.DataFrame(links)
        tl = [x for s in stats for x in s.get("track_lengths", [])]
        mov = L[L.dist > TIP_MOVE] if len(L) else L
        lab = "U-Net (baseline)" if run == "unet_base_s0" else f"Best on val: {R[R.run == run].row.iloc[0]}"
        valid = st.dropna(subset=["linked"])
        rows.append([lab, f"{st.tips.mean():.1f}", f3(valid.linked.sum() / max(valid.tips.sum(), 1)), f"{np.mean(tl):.2f}" if tl else "--",
                     f"{np.mean(np.array(tl) >= 3):.3f}" if tl else "--", len(mov), f"{mov.rate_px_day.median():.1f}" if len(mov) else "--"])
        allinks[lab] = mov
        if len(L):
            L.to_csv(res / "tips" / f"{run}_links.csv", index=False)
    write_tex(res / "tab_tips.tex", hdr, rows)
    fig, ax = plt.subplots(figsize=(4.2, 3))
    for (lab, mov), col in zip(allinks.items(), ["#888888", "#3b6ea8"]):
        if not len(mov):
            continue
        bins = np.arange(0, mov.y.max() + 257, 256)
        c = (bins[:-1] + bins[1:]) / 2
        g = [mov.rate_px_day[(mov.y >= lo) & (mov.y < hi)] for lo, hi in zip(bins[:-1], bins[1:])]
        ok = [i for i, x in enumerate(g) if len(x) >= 5]
        if not ok:
            continue
        med = [g[i].median() for i in ok]; q1 = [g[i].quantile(.25) for i in ok]; q3 = [g[i].quantile(.75) for i in ok]
        ax.plot([med_ for med_ in med], c[ok], "o-", color=col, label=lab.split(":")[0])
        ax.fill_betweenx(c[ok], q1, q3, color=col, alpha=.2)
    ax.invert_yaxis(); ax.set_xlabel("tip displacement rate (px/day, 2x-down)"); ax.set_ylabel("tip depth (px from top)")
    ax.legend(frameon=False, fontsize=7); ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(res / "figures" / "tip_growth_vs_depth.pdf"); plt.savefig(res / "figures" / "tip_growth_vs_depth.png", dpi=150); plt.close()
    return [f"\n## Tip tracking on test predictions (no training; skeleton endpoints, Hungarian linking, gate {TIP_GATE} px; "
            f"moving = displacement > {TIP_MOVE} px; median ± IQR per 256-px depth bin, bins with ≥5 links)\n",
            md_table(hdr, rows), "\n![tips](figures/tip_growth_vs_depth.png)\n"]


# ----------------------------------------------------------------------------- qualitative figure
def qualitative(a, D, R, F, res, best):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.ndimage import uniform_filter
    import run_all as RA
    if not best or "unet_base_s0" not in set(R.run):
        return []
    Mb, Mx = load_masks(a.work, "unet_base_s0"), load_masks(a.work, best)
    fb = F[(F.run == "unet_base_s0") & F.vanished_px.notna()]
    r = fb.sort_values("vanished_px", ascending=False).iloc[0]
    rz, t = r.rz, int(r.t)
    v = RA.vanished(Mb[rz][t], Mb[rz][t + 1])
    dens = uniform_filter(v.astype(np.float32), 64)
    cy, cx = np.unravel_index(np.argmax(dens), dens.shape)
    H, W = v.shape; c = min(QUAL_CROP, H, W)
    y0 = int(np.clip(cy - c // 2, 0, H - c)); x0 = int(np.clip(cx - c // 2, 0, W - c)); sl = (slice(y0, y0 + c), slice(x0, x0 + c))
    if D is None:
        import tiptrack as TT
        fr = RA.index_frames(Path(a.data))[rz]
        img = lambda tt: TT.normalize(TT.read_img(Path(a.data) / fr[tt]["path"]))
    else:
        img = lambda tt: D.img[rz][tt].astype(np.float32)
    I0, I1 = img(t)[sl], img(t + 1)[sl]

    def ov(M):
        m0, m1 = M[rz][t][sl], M[rz][t + 1][sl]
        van = RA.vanished(M[rz][t], M[rz][t + 1])[sl]
        o = np.dstack([I1 * 0.6] * 3)
        o[m1] = [0.85, 0.85, 0.85]; o[m0 & ~van & ~m1] = [0.5, 0.5, 0.9]; o[van] = [1.0, 0.1, 0.1]
        return o, int(van.sum()), int(m0.sum())
    ob, vb, nb = ov(Mb); ox, vx, nx = ov(Mx)
    fig, ax = plt.subplots(1, 4, figsize=(11, 2.75))
    g = lambda im: np.clip(im, 0, 1) ** 0.5
    ax[0].imshow(g(I0), cmap="gray"); ax[0].set_title(f"frame t (day {D.idx[rz][t]['hours'] / 24:.1f})" if D else "frame t", fontsize=9)
    ax[1].imshow(g(I1), cmap="gray"); ax[1].set_title("frame t+1", fontsize=9)
    ax[2].imshow(ob); ax[2].set_title(f"U-Net: {vb}/{nb} px vanish", fontsize=9)
    ax[3].imshow(ox); ax[3].set_title(f"{R[R.run == best].row.iloc[0].split(',')[0].replace('$', '').replace(chr(92) + 'lambda', 'λ')}: {vx}/{nx} px vanish", fontsize=9)
    for x in ax:
        x.axis("off")
    # crop location and selection rule are saved to qualitative_vanish.json; the caption carries the legend
    fig.subplots_adjust(left=0.005, right=0.995, top=0.88, bottom=0.01, wspace=0.03)
    plt.savefig(res / "figures" / "qualitative_vanish.pdf"); plt.savefig(res / "figures" / "qualitative_vanish.png", dpi=170); plt.close()
    json.dump(dict(rz=rz, t=t, crop=[y0, x0, c], baseline="unet_base_s0", best=best, rule="frame with most U-Net vanished px on test"),
              open(res / "figures" / "qualitative_vanish.json", "w"), indent=1)
    return ["\n![qualitative](figures/qualitative_vanish.png)\n"]


# ----------------------------------------------------------------------------- compact tables for the 5-page report
LABEL_ROWS = [("sato", "Sato pseudo-labels (reference)"), ("fused_c2", "Temporally fused labels")]


def report_tables(R, F, res):
    """tab_report_main.tex (main comparison, seeds averaged) and tab_report_ablate.tex (seed-0 ablations vs. a reference)."""
    import pandas as pd
    out = []
    L = pd.read_csv(res / "label_vanish_frames.csv") if (res / "label_vanish_frames.csv").exists() else None
    rows = []
    if L is not None:
        for nm, lab in LABEL_ROWS:
            te = L[(L.labels == nm) & (L.split == "test")]
            if len(te):
                tl = te[te.t / te.groupby("rz").t.transform("max").clip(lower=1) > 0.25]
                rows.append([lab, "--", "--", "--", "--", fci(*cluster_boot(te, "vanish")), f3(float(np.nanmean(tl.vanish))),
                             f3(float(np.nanmean(te.vanish_per_label))), "--"])
    rows.append("MIDRULE")
    base = None; comps = []
    for row in MAIN_ROWS:
        ns = names_for(R, row, "main")
        if not ns:
            rows.append([row, "0"] + ["--"] * 7); continue
        fa = seed_avg(F, ns)
        fsum = F[F.run.isin(ns)].groupby(["rz", "t"], as_index=False)[["pred_area", "lab_area", "recall"] + (["inter"] if "inter" in F else [])].mean()
        if base is None:
            base = fa
        late = fa[fa.t / (fa["T"] - 1).clip(lower=1) > 0.25]
        thr = R[R.run.isin(ns)].threshold.tolist()
        rows.append([row, str(len(ns)), fci(*cluster_boot(fa, "dice")), f3(late.dice.mean()), f3(pooled_dice(fsum)[0]),
                     fci(*cluster_boot(fa, "vanish")), f3(late.vanish.mean()), f3(fa.vanish_per_label.mean()),
                     "/".join(f"{x:.2f}" for x in thr)])
    hdr = ["Method", "Seeds", "Dice [95\\% CI]", "Dice (late)", "Pooled Dice", "Vanish [95\\% CI] $\\downarrow$", "Vanish (late) $\\downarrow$",
           "Van./label $\\downarrow$", "Val. thr."]
    write_tex(res / "tab_report_main.tex", hdr, rows, "lcccccccc")
    out += ["\n## Report table: main\n", md_table(hdr, rows)]

    # ablations: each block compared with its own reference run, Holm over the whole table
    blocks = [("ConvLSTM + mono, Sato labels", "clstmmono_base_s0", ["clstmmono_fused_s0", "clstmmono_self_s0"]),
              ("U-Net, Sato labels", "unet_base_s0", ["unet_fused_s0", "unet_nf_s0"]),
              ("U-Net, Sato labels, seed 1", "unet_base_s1", ["unet_nf_s1"]),
              ("ConvLSTM, $k$=2, bottleneck", "clstm_base_s0", ["clstm_k1_s0", "clstm_k4_s0", "clstm_ms_s0", "clstm_bidir_s0"]),
              ("Stacked frames, centre init", "stackc_base_s0", ["stacka_base_s0"]),
              ("Paired frames, $\\lambda$=0 (control)", "clstmpair_l0_s0", ["clstmmono_l0.1_s0", "clstmmono_l0.3_s0",
                                                                            "clstmmono_base_s0", "clstmmono_l3_s0", "clstmmono_warm_s0"]),
              ("ConvLSTM (topology-loss ref.)", "clstm_base_s0", ["clstm_cldice_s0"])]
    done = set(R.run)
    label = {"clstmmono_fused_s0": "Fused labels", "clstmmono_self_s0": "Fused + self-training", "unet_fused_s0": "Fused labels",
             "clstm_k1_s0": "$k$=1", "clstm_k4_s0": "$k$=4", "clstm_ms_s0": "Multi-scale ConvLSTM", "clstm_bidir_s0": "Bidirectional (uses $t$+1)",
             "stacka_base_s0": "Average init (milestone)", "clstmpair_l0_s0": "Paired frames, $\\lambda$=0", "clstmmono_l0.1_s0": "$\\lambda$=0.1",
             "clstmmono_l0.3_s0": "$\\lambda$=0.3", "clstmmono_base_s0": "$\\lambda$=1", "clstmmono_l3_s0": "$\\lambda$=3",
             "clstmmono_warm_s0": "$\\lambda$=1, warm-up", "clstm_cldice_s0": "Soft-clDice loss", "unet_nf_s0": "Normalization floor", "unet_nf_s1": "Normalization floor"}
    items = []
    for title, ref, names in blocks:
        got = [n for n in names if n in done]
        if ref in done and got:
            items.append((title, ref, got))
    if not items:
        return out
    tests = []
    for title, ref, got in items:
        fr = F[F.run == ref]
        for n in got:
            f = F[F.run == n]
            tests.append((n, paired(f, fr, "dice"), paired(f, fr, "vanish")))
    ph = holm([t[1]["p"] for t in tests] + [t[2]["p"] for t in tests]); k = len(tests)
    P = {t[0] + "|" + str(i): None for i, t in enumerate(tests)}
    rows = []; i = 0
    for title, ref, got in items:
        rf = F[F.run == ref]
        late = lambda f: f[f.t / (f["T"] - 1).clip(lower=1) > 0.25]
        thr = lambda n: f"{float(R[R.run == n].threshold.iloc[0]):.2f}"
        rows.append(["\\textit{" + title + "}", f3(rf.dice.mean()), f3(late(rf).dice.mean()), f3(rf.vanish.mean()), f3(late(rf).vanish.mean()), thr(ref), "--", "--"])
        for n in got:
            f = F[F.run == n]; _, d, v = tests[i]
            rows.append(["\\quad " + label.get(n, n), f3(f.dice.mean()), f3(late(f).dice.mean()), f3(f.vanish.mean()), f3(late(f).vanish.mean()), thr(n),
                         f"{d['diff']:+.3f} ({fp(ph[i])})", f"{v['diff']:+.3f} ({fp(ph[k + i])})"])
            i += 1
    hdr = ["Variant (seed 0)", "Dice", "Dice (late)", "Vanish $\\downarrow$", "Vanish (late) $\\downarrow$", "Val. thr.",
           "$\\Delta$Dice ($p_{Holm}$)", "$\\Delta$Vanish ($p_{Holm}$)"]
    write_tex(res / "tab_report_ablate.tex", hdr, rows, "lccccccc")
    out += ["\n## Report table: ablations (Holm over all rows)\n", md_table(hdr, rows)]
    return out
