#!/usr/bin/env python3
"""TipTrack milestone pipeline: GLO-Roots time-lapse root segmentation.

Subcommands
  index        scan Col0_TL/<EXP>/<RHIZO>_aligned/*.tif and write frames.csv
  pseudolabel  build per-frame training masks (RootPainter masks if given, else Sato ridge filter)
  train        train a model: unet | stack | convlstm, optional monotonic-growth loss
  eval         full-frame inference on held-out rhizotrons; Dice/IoU/clDice + vanishing rate
  sato_eval    evaluate the classical (non-learned) Sato baseline on the same held-out frames

Run `python tiptrack.py <cmd> -h` for options.
"""
import argparse, csv, json, math, os, random, re, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------- io

FNAME_RE = re.compile(r"(?P<exp>[A-Za-z]+\d+)-(?P<rhizo>R\d+)-(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})-(?P<hm>\d{4})")


def read_img(path):
    path = str(path)
    if path.lower().endswith((".tif", ".tiff")):
        import tifffile
        im = tifffile.imread(path)
    else:
        from skimage.io import imread
        im = imread(path)
    im = np.asarray(im)
    if im.ndim == 3:  # RGB(A) or multi-page -> grayscale
        im = im[..., :3].mean(-1) if im.shape[-1] in (3, 4) else im.max(0)
    return im.astype(np.float32)


def read_mask(path):
    m = read_img(path)
    return (m > (m.max() / 2 if m.max() > 0 else 0.5)).astype(np.uint8)


def write_mask(path, m):
    from skimage.io import imsave
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    imsave(str(path), (m > 0).astype(np.uint8) * 255, check_contrast=False)


def normalize(im, lo=1.0, hi=99.8):
    """Per-frame percentile normalization to [0, 1]. Luminescence is heavy-tailed."""
    a, b = np.percentile(im, [lo, hi])
    if b <= a:
        b = a + 1.0
    return np.clip((im - a) / (b - a), 0, 1).astype(np.float32)


def load_index(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["t"] = int(r["t"])
    return rows


def by_rhizo(rows):
    g = defaultdict(list)
    for r in rows:
        g[r["rhizotron"]].append(r)
    for k in g:
        g[k].sort(key=lambda r: r["t"])
    return dict(g)


def default_split(rhizos):
    """Per experiment: last rhizotron -> test, second-to-last -> val, rest -> train."""
    per_exp = defaultdict(list)
    for k in sorted(rhizos):
        per_exp[k.split("-")[0]].append(k)
    split = {}
    for exp, ks in per_exp.items():
        for i, k in enumerate(ks):
            if len(ks) >= 3 and i == len(ks) - 1:
                split[k] = "test"
            elif len(ks) >= 3 and i == len(ks) - 2:
                split[k] = "val"
            else:
                split[k] = "train"
    return split


# ----------------------------------------------------------------------------- index

def cmd_index(a):
    root = Path(a.root)
    files = sorted(p for p in root.rglob(a.glob) if p.is_file())
    if not files:
        sys.exit(f"No files matching {a.glob} under {root}")
    rows, seen, dup = [], set(), 0
    for p in files:
        m = FNAME_RE.search(p.name)
        if m:
            exp, rz = m["exp"], m["rhizo"]
            stamp = f"{m['y']}{m['m']}{m['d']}{m['hm']}"
        else:  # fall back to folder names and file order
            exp = p.parent.parent.name
            rz = p.parent.name.replace("_aligned", "")
            stamp = p.stem
        key = (exp, rz, stamp)
        if key in seen:
            dup += 1
            continue
        seen.add(key)
        rows.append({"rhizotron": f"{exp}-{rz}", "stamp": stamp, "path": str(p)})
    g = defaultdict(list)
    for r in rows:
        g[r["rhizotron"]].append(r)
    out = []
    for k, rs in g.items():
        rs.sort(key=lambda r: r["stamp"])
        for t, r in enumerate(rs):
            r["t"] = t
            out.append(r)
    split = default_split(g.keys())
    for r in out:
        r["split"] = split[r["rhizotron"]]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["rhizotron", "t", "stamp", "split", "path"])
        w.writeheader()
        w.writerows(out)
    shape = read_img(out[0]["path"]).shape
    print(f"{len(out)} frames, {len(g)} rhizotrons, frame shape {shape}, skipped {dup} duplicate timestamps")
    for k in sorted(g):
        print(f"  {k:14s} {len(g[k]):4d} frames  {split[k]}")


# ----------------------------------------------------------------------------- pseudo-labels

def sato_mask(im, sigmas=(1, 1.5), k_hi=10.0, k_lo=4.0, min_size=30):
    """Classical ridge-filter segmentation (non-learned baseline and fallback pseudo-labels).
    Thresholds are in robust z-units of the ridge response (median/MAD), so empty frames stay empty."""
    from skimage.filters import sato, apply_hysteresis_threshold
    from skimage.measure import label
    r = sato(normalize(im), sigmas=sigmas, black_ridges=False)
    med = np.median(r); mad = np.median(np.abs(r - med)) * 1.4826 + 1e-8
    m = apply_hysteresis_threshold((r - med) / mad, k_lo, k_hi)
    lab = label(m, connectivity=2)
    sizes = np.bincount(lab.ravel()); keep = sizes >= min_size; keep[0] = False
    return keep[lab].astype(np.uint8)


def match_mask(mask_dir, frame_path):
    stem = Path(frame_path).stem
    for ext in (".png", ".tif", ".tiff", ".jpg"):
        for cand in (Path(mask_dir) / (stem + ext), *Path(mask_dir).rglob(stem + ext)):
            if cand.exists():
                return cand
    return None


def _pl_one(job):
    path, dst, mask_dir = job
    src = match_mask(mask_dir, path) if mask_dir else None
    write_mask(dst, read_mask(src) if src is not None else sato_mask(read_img(path)))
    return src is not None


def cmd_pseudolabel(a):
    from multiprocessing import Pool
    rows = load_index(a.index)
    out = Path(a.out)
    jobs = [(r["path"], out / (Path(r["path"]).stem + ".png"), a.mask_dir) for r in rows]
    jobs = [j for j in jobs if a.overwrite or not j[1].exists()]
    n_rp = n = 0
    with Pool(a.workers) as pool:
        for n, used_rp in enumerate(pool.imap_unordered(_pl_one, jobs, chunksize=2), 1):
            n_rp += used_rp
            if n % 50 == 0:
                print(f"  {n}/{len(jobs)}", flush=True)
    print(f"labels -> {out}  (RootPainter masks: {n_rp}, Sato fallback: {n - n_rp})")


# ----------------------------------------------------------------------------- models

def load_encoder_weights(encoder, path, in_ch):
    """Load a torchvision-format ImageNet ResNet checkpoint; RGB conv1 is summed to grayscale and spread over in_ch frames."""
    import torch
    sd = torch.load(path, map_location="cpu")
    sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
    w = sd["conv1.weight"].sum(1, keepdim=True)
    sd["conv1.weight"] = w.repeat(1, in_ch, 1, 1) / in_ch
    encoder.load_state_dict(sd, strict=True)


def build_model(kind, k, encoder, weights, weights_path=None):
    import torch, torch.nn as nn
    import segmentation_models_pytorch as smp
    if weights_path:
        weights = None
        m = build_model(kind, k, encoder, None)
        load_encoder_weights(m.encoder, weights_path, k + 1 if kind == "stack" else 1)
        return m

    if kind == "unet":
        return smp.Unet(encoder, encoder_weights=weights, in_channels=1, classes=1)
    if kind == "stack":  # frames t-k..t as input channels
        return smp.Unet(encoder, encoder_weights=weights, in_channels=k + 1, classes=1)

    class ConvLSTMCell(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.g = nn.Conv2d(2 * c, 4 * c, 3, padding=1)
        def forward(self, x, h, c):
            i, f, o, g = self.g(torch.cat([x, h], 1)).chunk(4, 1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
            h = torch.sigmoid(o) * torch.tanh(c)
            return h, c

    class ConvLSTMUNet(nn.Module):
        """Shared CNN encoder per frame; ConvLSTM over time at the bottleneck; skips from frame t."""
        def __init__(self):
            super().__init__()
            base = smp.Unet(encoder, encoder_weights=weights, in_channels=1, classes=1)
            self.encoder, self.decoder, self.head = base.encoder, base.decoder, base.segmentation_head
            self.cell = ConvLSTMCell(self.encoder.out_channels[-1])
        def forward(self, x):  # x: B, T, H, W
            B, T = x.shape[:2]
            h = c = None
            for t in range(T):
                feats = self.encoder(x[:, t:t + 1])
                z = feats[-1]
                if h is None:
                    h = torch.zeros_like(z); c = torch.zeros_like(z)
                h, c = self.cell(z, h, c)
            feats = list(feats[:-1]) + [h + feats[-1]]
            try:
                d = self.decoder(feats)
            except TypeError:
                d = self.decoder(*feats)
            return self.head(d)

    return ConvLSTMUNet()


def forward(model, kind, x):
    """x: B, T, H, W with T = k+1 (last = frame t)."""
    if kind == "unet":
        return model(x[:, -1:])
    if kind == "stack":
        return model(x)
    return model(x)


# ----------------------------------------------------------------------------- data

class Frames:
    """Caches normalized frames and labels per rhizotron (optionally downscaled)."""
    def __init__(self, rows, label_dir, scale):
        self.g = by_rhizo(rows)
        self.label_dir, self.scale = Path(label_dir) if label_dir else None, scale
        self.cache = {}

    def _rs(self, im, order):
        if self.scale == 1:
            return im
        from skimage.transform import rescale
        return rescale(im, self.scale, order=order, preserve_range=True, anti_aliasing=(order > 0)).astype(im.dtype)

    def img(self, rz, t):
        key = ("i", rz, t)
        if key not in self.cache:
            self.cache[key] = self._rs(normalize(read_img(self.g[rz][t]["path"])), 1).astype(np.float16)
        return self.cache[key].astype(np.float32)

    def lab(self, rz, t, label_dir=None):
        d = Path(label_dir) if label_dir else self.label_dir
        key = ("l", str(d), rz, t)
        if key not in self.cache:
            p = d / (Path(self.g[rz][t]["path"]).stem + ".png")
            self.cache[key] = None if not p.exists() else (self._rs(read_mask(p).astype(np.float32), 0) > 0.5).astype(np.uint8)
        return self.cache[key]

    def window(self, rz, t, k):
        """Frames t-k..t (clamped at the start of the series)."""
        return np.stack([self.img(rz, max(0, s)) for s in range(t - k, t + 1)])


def sample_batch(F, rzs, k, bs, patch, mono, rng):
    """Random crops; for the monotonic loss also returns the window shifted by +1."""
    xs, ys, xs1, ys1 = [], [], [], []
    while len(xs) < bs:
        rz = rng.choice(rzs)
        T = len(F.g[rz])
        t = rng.randrange(0, T - 1 if (mono and T > 1) else T)
        y = F.lab(rz, t)
        if y is None:
            continue
        x = F.window(rz, t, k)
        H, W = y.shape
        ph, pw = min(patch, H), min(patch, W)
        # bias half the crops toward root pixels (roots are a small fraction of the frame)
        if rng.random() < 0.5 and y.any():
            yy, xx = np.nonzero(y)
            j = rng.randrange(len(yy))
            i0 = int(np.clip(yy[j] - ph // 2, 0, H - ph)); j0 = int(np.clip(xx[j] - pw // 2, 0, W - pw))
        else:
            i0 = rng.randrange(0, H - ph + 1); j0 = rng.randrange(0, W - pw + 1)
        sl = (slice(i0, i0 + ph), slice(j0, j0 + pw))
        flip = rng.random() < 0.5
        gamma = math.exp(rng.uniform(-0.3, 0.3))

        def aug(a, is_img):
            a = a[(...,) + sl].copy()
            if flip:
                a = a[..., ::-1].copy()
            if is_img:
                a = np.clip(a, 0, 1) ** gamma
            return a
        xs.append(aug(x, True)); ys.append(aug(y, False))
        if mono:
            x1 = F.window(rz, t + 1, k); y1 = F.lab(rz, t + 1)
            xs1.append(aug(x1, True)); ys1.append(aug(y1 if y1 is not None else y, False))
    import torch
    to = lambda L: torch.from_numpy(np.stack(L)).float()
    out = (to(xs), to(ys).unsqueeze(1))
    if mono:
        out += (to(xs1), to(ys1).unsqueeze(1))
    return out


# ----------------------------------------------------------------------------- losses / metrics

def seg_loss(logits, y):
    import torch.nn.functional as Fn
    p = logits.sigmoid()
    inter = (p * y).sum((1, 2, 3)); den = p.sum((1, 2, 3)) + y.sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (den + 1)
    return Fn.binary_cross_entropy_with_logits(logits, y) + dice.mean()


def mono_loss(logits_t, logits_t1):
    """Roots do not disappear: penalize probability mass at t that is gone at t+1."""
    return (logits_t.sigmoid() - logits_t1.sigmoid()).clamp(min=0).mean()


def dice_iou(p, y):
    inter = np.logical_and(p, y).sum(); s = p.sum() + y.sum(); u = np.logical_or(p, y).sum()
    return (2 * inter / s if s else 1.0), (inter / u if u else 1.0)


def cldice(p, y):
    from skimage.morphology import skeletonize
    sp, sy = skeletonize(p > 0), skeletonize(y > 0)
    tprec = (sp & (y > 0)).sum() / max(sp.sum(), 1)
    tsens = (sy & (p > 0)).sum() / max(sy.sum(), 1)
    return 2 * tprec * tsens / max(tprec + tsens, 1e-8)


def vanish_rate(m_t, m_t1, tol=1):
    """Fraction of root pixels at t with no root within `tol` px at t+1 (tolerates small registration jitter)."""
    from scipy.ndimage import binary_dilation
    if m_t.sum() == 0:
        return float("nan")
    d = binary_dilation(m_t1 > 0, iterations=tol) if tol else (m_t1 > 0)
    return float(((m_t > 0) & ~d).sum() / (m_t > 0).sum())


# ----------------------------------------------------------------------------- train

def split_rows(rows, a):
    if a.test or a.val:
        test = set(a.test.split(",")) if a.test else set()
        val = set(a.val.split(",")) if a.val else set()
        for r in rows:
            r["split"] = "test" if r["rhizotron"] in test else "val" if r["rhizotron"] in val else "train"
    return {s: sorted({r["rhizotron"] for r in rows if r["split"] == s}) for s in ("train", "val", "test")}


@__import__("functools").lru_cache(None)
def _dev():
    import torch
    return "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def predict_frame(model, kind, F, rz, t, k, tile, bs=1):
    """Sliding-window inference over a full frame; returns probability map."""
    import torch
    x = F.window(rz, t, k)  # T,H,W
    T, H, W = x.shape
    th, tw = min(tile, H), min(tile, W)
    stride = max(th // 2, 1), max(tw // 2, 1)
    ys = sorted(set(list(range(0, H - th + 1, stride[0])) + [H - th]))
    xs_ = sorted(set(list(range(0, W - tw + 1, stride[1])) + [W - tw]))
    acc = np.zeros((H, W), np.float32); cnt = np.zeros((H, W), np.float32)
    coords = [(i, j) for i in ys for j in xs_]
    model.eval()
    with torch.no_grad():
        for b in range(0, len(coords), bs):
            cs = coords[b:b + bs]
            batch = torch.from_numpy(np.stack([x[:, i:i + th, j:j + tw] for i, j in cs])).float().to(_dev())
            pr = forward(model, kind, batch).sigmoid()[:, 0].cpu().numpy()
            for (i, j), p in zip(cs, pr):
                acc[i:i + th, j:j + tw] += p; cnt[i:i + th, j:j + tw] += 1
    return acc / np.maximum(cnt, 1)


def score_rhizos(predict, F, rzs, ref_dir, every=1, cache=None):
    """Dice/IoU/clDice vs reference masks where they exist; vanishing rate on consecutive predictions.
    With `cache` (a json path), finished rhizotrons are saved and skipped on restart."""
    done = json.load(open(cache)) if cache and Path(cache).exists() else {}
    for rz in rzs:
        if rz in done:
            print(f"  {rz}: cached", flush=True); continue
        rec = {"dice": [], "iou": [], "cldice": [], "van": []}
        prev = None
        for t in range(0, len(F.g[rz]), every):
            m = predict(rz, t)
            ref = F.lab(rz, t, ref_dir)
            if ref is not None:
                d, j = dice_iou(m, ref)
                rec["dice"].append(float(d)); rec["iou"].append(float(j)); rec["cldice"].append(float(cldice(m, ref)))
            if prev is not None:
                v = vanish_rate(prev, m)
                if not math.isnan(v):
                    rec["van"].append(v)
            prev = m
        done[rz] = rec
        if cache:
            json.dump(done, open(cache, "w")); print(f"  {rz}: scored", flush=True)
    per = defaultdict(list); van = []
    for rz in rzs:
        for key in ("dice", "iou", "cldice"):
            per[key] += done[rz][key]
        van += done[rz]["van"]
    out = {k: float(np.mean(v)) for k, v in per.items() if v}
    out["n_ref_frames"] = len(per.get("dice", []))
    out["vanish_rate"] = float(np.mean(van)) if van else float("nan")
    out["_per_frame_dice"] = per.get("dice", [])
    return out


def cmd_train(a):
    import torch
    torch.manual_seed(a.seed); rng = random.Random(a.seed); np.random.seed(a.seed)
    rows = load_index(a.index)
    sp = split_rows(rows, a)
    print("split:", json.dumps(sp))
    F = Frames(rows, a.labels, a.scale)
    k = 0 if a.model == "unet" else a.k
    weights = None if a.no_pretrained else "imagenet"
    model = build_model(a.model, k, a.encoder, weights, a.weights_path).to(_dev())
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = []; best = -1; t0 = time.time(); start = 1
    ck = out / "ckpt.pt"
    if ck.exists():
        c = torch.load(ck, map_location=_dev(), weights_only=False)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"])
        rng.setstate(c["rng"]); torch.set_rng_state(c["torch_rng"]); np.random.set_state(c["np_rng"])
        log, best, start = c["log"], c["best"], c["step"] + 1
        t0 = time.time() - c["elapsed"]
        print(f"resumed from step {c['step']}", flush=True)
    mono = a.mono > 0
    for step in range(start, a.steps + 1):
        model.train()
        b = sample_batch(F, sp["train"], k, a.bs, a.patch, mono, rng)
        x, y = b[0].to(_dev()), b[1].to(_dev())
        lg = forward(model, a.model, x)
        loss = seg_loss(lg, y); lm = torch.zeros(())
        if mono:
            x1, y1 = b[2].to(_dev()), b[3].to(_dev())
            lg1 = forward(model, a.model, x1)
            loss = loss + seg_loss(lg1, y1)
            lm = mono_loss(lg, lg1); loss = loss + a.mono * lm
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % a.log_every == 0 or step == a.steps:
            rec = {"step": step, "train_loss": float(loss.detach()), "mono": float(lm.detach()), "sec": round(time.time() - t0)}
            if step % a.val_every == 0 or step == a.steps:
                pred = lambda rz, t: predict_frame(model, a.model, F, rz, t, k, a.tile) > 0.5
                vs = score_rhizos(pred, F, sp["val"], a.labels, every=a.val_stride)
                rec.update({f"val_{m}": vs[m] for m in ("dice", "cldice", "vanish_rate") if m in vs})
                if vs.get("dice", -1) > best:
                    best = vs["dice"]; torch.save(model.state_dict(), out / "best.pt")
            log.append(rec); print(json.dumps(rec), flush=True)
        if step % a.ckpt_every == 0 or step == a.steps:
            tmp = out / "ckpt.tmp"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "rng": rng.getstate(), "torch_rng": torch.get_rng_state(), "np_rng": np.random.get_state(),
                        "log": log, "best": best, "step": step, "elapsed": time.time() - t0}, tmp)
            os.replace(tmp, ck)
    torch.save(model.state_dict(), out / "last.pt")
    json.dump({"args": {x: v for x, v in vars(a).items() if x != "fn"}, "split": sp, "log": log}, open(out / "train_log.json", "w"), indent=1)
    if not (out / "best.pt").exists():
        torch.save(model.state_dict(), out / "best.pt")
    print(f"done: {out}")


# ----------------------------------------------------------------------------- eval

def cmd_eval(a):
    import torch
    rows = load_index(a.index)
    cfg = json.load(open(Path(a.run) / "train_log.json"))["args"]
    for key in ("test", "val"):
        setattr(a, key, cfg.get(key))
    sp = split_rows(rows, a)
    F = Frames(rows, cfg["labels"], cfg["scale"])
    k = 0 if cfg["model"] == "unet" else cfg["k"]
    model = build_model(cfg["model"], k, cfg["encoder"], None).to(_dev())
    model.load_state_dict(torch.load(Path(a.run) / "best.pt", map_location=_dev()))
    pred = lambda rz, t: predict_frame(model, cfg["model"], F, rz, t, k, cfg["tile"]) > 0.5
    res = score_rhizos(pred, F, sp[a.split], a.ref or cfg["labels"], cache=Path(a.run) / f"eval_{a.split}_partial.json")
    res.update({"run": a.run, "model": cfg["model"], "mono": cfg["mono"], "k": k, "split": a.split,
                "rhizotrons": sp[a.split], "reference": a.ref or f"pseudo-labels ({cfg['labels']})"})
    json.dump(res, open(Path(a.run) / f"eval_{a.split}.json", "w"), indent=1)
    print(json.dumps({x: v for x, v in res.items() if not x.startswith("_")}, indent=1))
    if a.fig:
        save_fig(F, sp[a.split][0], pred, Path(a.run) / "example.png", a.ref or cfg["labels"])


def cmd_sato_eval(a):
    rows = load_index(a.index)
    sp = split_rows(rows, a)
    F = Frames(rows, a.labels, a.scale)
    pred = lambda rz, t: sato_mask(F.img(rz, t)) > 0
    res = score_rhizos(pred, F, sp[a.split], a.ref or a.labels)
    res.update({"model": "sato", "split": a.split, "rhizotrons": sp[a.split], "reference": a.ref or "pseudo"})
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(res, open(Path(a.out) / f"eval_{a.split}.json", "w"), indent=1)
    print(json.dumps({x: v for x, v in res.items() if not x.startswith("_")}, indent=1))


def save_fig(F, rz, pred, path, ref_dir, n=4):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    T = len(F.g[rz]); ts = sorted(set(np.linspace(0, T - 1, n).round().astype(int)))
    fig, ax = plt.subplots(2, len(ts), figsize=(3 * len(ts), 6))
    ax = np.atleast_2d(ax)
    for c, t in enumerate(ts):
        im = F.img(rz, t); m = pred(rz, t)
        ax[0, c].imshow(im, cmap="gray"); ax[0, c].set_title(f"{rz} t={t}")
        ov = np.dstack([im] * 3); ov[m > 0] = [1, 0.2, 0.2]
        ax[1, c].imshow(ov)
        for r in (0, 1):
            ax[r, c].axis("off")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
    print(f"figure -> {path}")


def _f(x):
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def cmd_summary(a):
    """Collect eval_<split>.json from runs -> results.md, results_table.tex, training-curve figure."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = {"sato": "Sato ridge filter (no learning)", "unet": "U-Net, single frame (baseline)",
             "stack": "U-Net, stacked frames", "convlstm": "ConvLSTM U-Net"}
    rows = []
    for r in a.runs:
        f = Path(r) / f"eval_{a.split}.json"
        if not f.exists():
            print("skip (no eval):", r); continue
        e = json.load(open(f))
        if e["model"] == "sato" and e.get("reference") == "pseudo":  # scored against its own output: meaningless
            for m in ("dice", "iou", "cldice"):
                e[m] = float("nan")
        nm = names.get(e["model"], e["model"]) + (" + monotonic loss" if e.get("mono") else "")
        rows.append((nm, e.get("dice", float("nan")), e.get("iou", float("nan")), e.get("cldice", float("nan")), e["vanish_rate"], e.get("n_ref_frames", 0)))
    md = ["| Method | Dice | IoU | clDice | Vanish rate | ref frames |", "|---|---|---|---|---|---|"]
    md += [f"| {n} | {_f(d)} | {_f(i)} | {_f(c)} | {_f(v)} | {k} |" for n, d, i, c, v, k in rows]
    tex = [r"\begin{tabular}{lcccc}", r"\toprule", r"Method & Dice $\uparrow$ & IoU $\uparrow$ & clDice $\uparrow$ & Vanish rate $\downarrow$ \\", r"\midrule"]
    tex += [f"{n} & {_f(d)} & {_f(i)} & {_f(c)} & {_f(v)} \\\\" for n, d, i, c, v, k in rows]
    tex += [r"\bottomrule", r"\end{tabular}"]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    open(Path(a.out) / "results.md", "w").write("\n".join(md) + "\n")
    open(Path(a.out) / "results_table.tex", "w").write("\n".join(tex) + "\n")
    print("\n".join(md))
    fig, ax = plt.subplots(figsize=(5.5, 2.6))
    for r in a.runs:
        f = Path(r) / "train_log.json"
        if not f.exists():
            continue
        L = json.load(open(f)); lab = names.get(L["args"]["model"], L["args"]["model"]).split(" (")[0]
        if L["args"].get("mono"):
            lab += " + mono"
        st = [x["step"] for x in L["log"]]; y = np.array([x["train_loss"] for x in L["log"]])
        if L["args"].get("mono"):  # loss sums two frames plus mono term; halve the seg part for comparability
            y = (y - np.array([x["mono"] for x in L["log"]]) * L["args"]["mono"]) / 2
        ys = np.convolve(y, np.ones(3) / 3, mode="valid"); ax.plot(st[1:-1] if len(st) > 2 else st, ys if len(st) > 2 else y, label=lab)
    ax.set_xlabel("training step"); ax.set_ylabel("BCE + Dice loss"); ax.legend(fontsize=7, frameon=False)
    plt.tight_layout()
    plt.savefig(Path(a.out) / "training_curves.pdf"); plt.savefig(Path(a.out) / "training_curves.png", dpi=150)
    print("->", a.out)


# ----------------------------------------------------------------------------- cli

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)

    q = s.add_parser("index"); q.add_argument("--root", required=True); q.add_argument("--out", default="work/frames.csv")
    q.add_argument("--glob", default="*.tif"); q.set_defaults(fn=cmd_index)

    q = s.add_parser("pseudolabel"); q.add_argument("--index", default="work/frames.csv")
    q.add_argument("--mask_dir", help="folder of RootPainter output masks (matched by frame filename)")
    q.add_argument("--out", default="work/labels"); q.add_argument("--overwrite", action="store_true")
    q.add_argument("--workers", type=int, default=2); q.set_defaults(fn=cmd_pseudolabel)

    q = s.add_parser("train"); q.add_argument("--index", default="work/frames.csv"); q.add_argument("--labels", default="work/labels")
    q.add_argument("--model", choices=["unet", "stack", "convlstm"], default="unet")
    q.add_argument("--k", type=int, default=2, help="previous frames used by stack/convlstm")
    q.add_argument("--mono", type=float, default=0.0, help="weight of monotonic growth loss (0 = off)")
    q.add_argument("--encoder", default="resnet34"); q.add_argument("--no_pretrained", action="store_true")
    q.add_argument("--weights_path", help="local torchvision-format ImageNet ResNet .pth (used instead of downloading)")
    q.add_argument("--steps", type=int, default=3000); q.add_argument("--bs", type=int, default=8)
    q.add_argument("--patch", type=int, default=256); q.add_argument("--tile", type=int, default=512)
    q.add_argument("--lr", type=float, default=3e-4); q.add_argument("--scale", type=float, default=0.5)
    q.add_argument("--val_every", type=int, default=500); q.add_argument("--ckpt_every", type=int, default=25); q.add_argument("--log_every", type=int, default=100)
    q.add_argument("--val_stride", type=int, default=2, help="score every Nth val frame (speed)")
    q.add_argument("--test"); q.add_argument("--val"); q.add_argument("--seed", type=int, default=0)
    q.add_argument("--out", required=True); q.set_defaults(fn=cmd_train)

    q = s.add_parser("eval"); q.add_argument("--index", default="work/frames.csv"); q.add_argument("--run", required=True)
    q.add_argument("--split", default="test"); q.add_argument("--ref", help="reference masks (hand-corrected); default = pseudo-labels")
    q.add_argument("--fig", action="store_true"); q.set_defaults(fn=cmd_eval)

    q = s.add_parser("sato_eval"); q.add_argument("--index", default="work/frames.csv"); q.add_argument("--labels", default="work/labels")
    q.add_argument("--ref"); q.add_argument("--split", default="test"); q.add_argument("--scale", type=float, default=0.5)
    q.add_argument("--test"); q.add_argument("--val"); q.add_argument("--out", default="work/runs/sato"); q.set_defaults(fn=cmd_sato_eval)

    q = s.add_parser("summary"); q.add_argument("--runs", nargs="+", required=True); q.add_argument("--split", default="test")
    q.add_argument("--out", default="work/milestone"); q.set_defaults(fn=cmd_summary)

    a = p.parse_args(); a.fn(a)


if __name__ == "__main__":
    main()
