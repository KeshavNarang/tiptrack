#!/usr/bin/env python3
"""TipTrack final-report experiment suite: one resumable runner.

  python run_all.py prepare --data cache                    # index + Sato pseudo-labels + ridge z-maps (once, CPU)
  python run_all.py run     --data cache --work W --results R [--max_priority P] [--only REGEX] [--hours H]
  python run_all.py report  --data cache --work W --results R # rebuild every table / figure from finished runs
  python run_all.py list                                     # print the suite in priority order

Each run lives in W/runs/<name>/ and is finished when done.json exists; finished runs are
skipped on restart, unfinished ones resume from ckpt.pt. After every run the report is rebuilt,
so results/ always reflects exactly the runs that have completed (missing cells print as "--").

Protocol (unchanged from the milestone): Sato pseudo-labels (sigma {1,1.5}, hysteresis in robust
z-units high 10 / low 4, min component 30 px) on 2x-downsampled frames; per-frame 1st/99.8th
percentile normalization; split by rhizotron per experiment: R009+R039 val, R010+R040 test.
"""
import argparse, csv, json, math, os, random, re, sys, time, traceback
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tiptrack as TT  # milestone code: normalize, read_img, seg_loss, mono_loss, cldice, ...

VAL_IDS, TEST_IDS = ("R009", "R039"), ("R010", "R040")
SATO = dict(sigmas=(1, 1.5), k_hi=10.0, k_lo=4.0, min_size=30)
ZQ = 10.0           # ridge z stored as uint8 round(z * ZQ), clipped to [0, 255]
CARRY_Z = 2.0       # temporal fusion: carry a label pixel forward if today's ridge z >= this
SEAM_BAND = 32      # rows (at 2x-down) either side of H/2 counted as "stitching seam"
THRESHOLDS = [round(x, 2) for x in np.arange(0.2, 0.951, 0.05)]  # 0.2-0.95 (first run showed the val optimum at the old 0.8 edge)


# ============================================================================ suite
def C(name, prio, group, model="clstm", k=2, labels="base", mono=0.0, pair=None, warmup=0, cldice=0.0,
      levels="bottleneck", bidir=False, stack_init="center", seed=0, teacher=None, row=None):
    k = 0 if model == "unet" else k
    return dict(name=name, prio=prio, group=group, model=model, k=k, labels=labels, mono=mono,
                pair=bool(mono > 0 or pair), warmup=warmup, cldice=cldice, levels=levels, bidir=bidir,
                stack_init=stack_init, seed=seed, teacher=teacher, row=row or name)


def suite():
    S = []
    main = [("unet", dict(model="unet"), "U-Net (single frame)"),
            ("stackc", dict(model="stack"), "Stacked frames, centre init"),
            ("clstm", dict(), "ConvLSTM"),
            ("clstmmono", dict(mono=1.0), "ConvLSTM + mono ($\\lambda$=1)")]
    # P0: main rows, seed 0
    for n, kw, row in main:
        S.append(C(f"{n}_base_s0", 0, "main", row=row, **kw))
    # P0: label refinement, the two key rows
    S.append(C("unet_fused_s0", 0, "labels", model="unet", labels="fused", row="U-Net"))
    S.append(C("clstmmono_fused_s0", 0, "labels", mono=1.0, labels="fused", row="ConvLSTM + mono"))
    # P1: seeds 1, 2 of the main rows
    for s in (1, 2):
        for n, kw, row in main:
            S.append(C(f"{n}_base_s{s}", 1, "main", seed=s, row=row, **kw))
    # P2: self-training round + ConvLSTM on fused labels
    S.append(C("clstmmono_self_s0", 2, "labels", mono=1.0, labels="selftrain", teacher="clstmmono_fused_s0", row="ConvLSTM + mono"))
    S.append(C("clstm_fused_s0", 2, "labels", labels="fused", row="ConvLSTM"))
    # P3: loss ablations (ConvLSTM k=2, base labels)
    S.append(C("clstmpair_l0_s0", 3, "loss", pair=True, row="$\\lambda$=0 (paired frames, no mono)"))
    for lam in (0.1, 0.3, 3.0):
        S.append(C(f"clstmmono_l{lam:g}_s0", 3, "loss", mono=lam, row=f"$\\lambda$={lam:g}"))
    S.append(C("clstmmono_warm_s0", 3, "loss", mono=1.0, warmup=-1, row="$\\lambda$=1, linear warm-up"))
    S.append(C("clstm_cldice_s0", 3, "loss", cldice=0.5, row="soft-clDice loss (0.5)"))
    # P4: architecture ablations (no mono loss; reference = clstm_base_s0)
    S.append(C("clstm_k1_s0", 4, "arch", k=1, row="ConvLSTM k=1"))
    S.append(C("clstm_k4_s0", 4, "arch", k=4, row="ConvLSTM k=4"))
    S.append(C("clstm_ms_s0", 4, "arch", levels="multiscale", row="ConvLSTM multi-scale"))
    S.append(C("clstm_bidir_s0", 4, "arch", bidir=True, row="Bidirectional ConvLSTM (uses t+1)"))
    S.append(C("stacka_base_s0", 4, "arch", model="stack", stack_init="avg", row="Stacked frames, average init (milestone)"))
    # P9: normalization-floor test of the early-frame failure mode (run in its own process with --norm_floor 60)
    for s_ in (0, 1):
        S.append(C(f"unet_nf_s{s_}", 9, "norm", model="unet", seed=s_, row="U-Net, normalization floor"))
    # P5: extra seeds for the label-refinement rows
    for s in (1, 2):
        S.append(C(f"unet_fused_s{s}", 5, "labels", model="unet", labels="fused", seed=s, row="U-Net"))
        S.append(C(f"clstmmono_fused_s{s}", 5, "labels", mono=1.0, labels="fused", seed=s, row="ConvLSTM + mono"))
    return S


# ============================================================================ data / prepare
def split_of(rz_id):
    r = rz_id.split("-")[1]
    return "test" if r in TEST_IDS else "val" if r in VAL_IDS else "train"


def index_frames(data):
    """rz -> list of frame dicts sorted by time. Handles *_aligned and *_registered folders (ID comes from the filename)."""
    g = defaultdict(dict)
    for p in sorted(Path(data).rglob("*.tif")):
        if p.name.endswith(".part.tif") or p.name.startswith("._"):  # skip partial writes and macOS AppleDouble files
            continue
        m = TT.FNAME_RE.search(p.name)
        if not m:
            raise SystemExit(f"unparseable frame name: {p}")
        rz = f"{m['exp']}-{m['rhizo']}"
        when = datetime(int(m["y"]), int(m["m"]), int(m["d"]), int(m["hm"][:2]), int(m["hm"][2:]))
        g[rz].setdefault(when, p)  # duplicate timestamps: keep first (milestone behaviour)
    out = {}
    for rz, d in sorted(g.items()):
        ws = sorted(d)
        out[rz] = [dict(rz=rz, t=i, path=str(d[w].relative_to(data)), stem=d[w].stem,
                        hours=(w - ws[0]).total_seconds() / 3600) for i, w in enumerate(ws)]
    return out


def ridge_and_label(im):
    """Same computation as tiptrack.sato_mask, but also returns the robust-z ridge map."""
    from skimage.filters import sato, apply_hysteresis_threshold
    from skimage.measure import label
    r = sato(TT.normalize(im), sigmas=SATO["sigmas"], black_ridges=False)
    med = np.median(r); mad = np.median(np.abs(r - med)) * 1.4826 + 1e-8
    z = (r - med) / mad
    m = apply_hysteresis_threshold(z, SATO["k_lo"], SATO["k_hi"])
    lab = label(m, connectivity=2)
    sizes = np.bincount(lab.ravel()); keep = sizes >= SATO["min_size"]; keep[0] = False
    return keep[lab], np.clip(np.round(z * ZQ), 0, 255).astype(np.uint8)


def _prep_one(path):
    im = TT.read_img(path)
    m, zq = ridge_and_label(im)
    prof = im.mean(1)
    return np.packbits(m), zq, int(np.argmax(np.abs(np.diff(prof)))), m.shape


def cmd_prepare(a):
    from multiprocessing import Pool
    data = Path(a.data); prep = data / "prep"; prep.mkdir(exist_ok=True)
    idx = index_frames(data)
    with open(data / "frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["rz", "t", "split", "hours", "stem", "path"])
        w.writeheader()
        for rz, fr in idx.items():
            for r in fr:
                w.writerow(dict(r, split=split_of(rz)))
    n = sum(map(len, idx.values()))
    print(f"{n} frames, {len(idx)} rhizotrons; per split:",
          {s: sum(len(v) for k, v in idx.items() if split_of(k) == s) for s in ("train", "val", "test")})
    jumps = []
    with Pool(a.workers) as pool:
        for rz, fr in idx.items():
            dst = prep / f"{rz}.npz"
            if dst.exists():
                continue
            res = pool.map(_prep_one, [str(data / r["path"]) for r in fr])
            np.savez_compressed(dst, sato=np.stack([r[0] for r in res]), zq=np.stack([r[1] for r in res]),
                                shape=np.array(res[0][3]))
            jumps += [r[2] for r in res]
            print(f"  {rz}: {len(fr)} frames", flush=True)
    if jumps:
        vals, cnt = np.unique(jumps, return_counts=True)
        top = sorted(zip(cnt, vals), reverse=True)[:5]
        json.dump({"largest_row_jump_counts": [[int(v), int(c)] for c, v in top], "n_frames": len(jumps)},
                  open(prep / "seam_check.json", "w"), indent=1)
        print("row index of largest row-mean jump (row: #frames):", [(int(v), int(c)) for c, v in top])


class Data:
    """Everything in RAM: normalized frames (float16), Sato labels, fused labels, ridge z (uint8)."""

    def __init__(self, data, smoke=False, load_splits=("train", "val", "test"), norm_floor=0.0):
        from concurrent.futures import ThreadPoolExecutor
        self.root = Path(data)
        idx = index_frames(self.root)
        if smoke:  # tiny subset: 2 rhizotrons per split, 3 frames each, 4x further subsampled
            keep = {}
            for s in ("train", "val", "test"):
                for rz in [k for k in idx if split_of(k) == s][:2]:
                    keep[rz] = idx[rz][:3]
            idx = keep
        self.idx = {rz: fr for rz, fr in idx.items() if split_of(rz) in load_splits}
        self.split = {s: [rz for rz in self.idx if split_of(rz) == s] for s in ("train", "val", "test")}
        sub = 4 if smoke else 1
        self.img, self.lab, self.zq = {}, {"base": {}, "fused": {}}, {}

        def load(rz):
            fr = self.idx[rz]
            z = np.load(self.root / "prep" / f"{rz}.npz")
            H, W = z["shape"]
            T = len(fr)
            S = np.unpackbits(z["sato"][:T], axis=1)[:, :H * W].reshape(T, H, W).astype(bool)[:, ::sub, ::sub]
            Z = z["zq"][:T, ::sub, ::sub]
            I = np.stack([normalize_floor(TT.read_img(self.root / r["path"]), norm_floor)[::sub, ::sub] for r in fr]).astype(np.float16)
            return rz, I, S, Z

        with ThreadPoolExecutor(8) as ex:
            for rz, I, S, Z in ex.map(load, list(self.idx)):
                self.img[rz], self.lab["base"][rz], self.zq[rz] = I, S, Z
                self.lab["fused"][rz] = temporal_fuse(S, Z, CARRY_Z)
        self.H, self.W = next(iter(self.img.values())).shape[1:]
        self._coords = {}
        print(f"data: {sum(len(v) for v in self.idx.values())} frames of {self.H}x{self.W};",
              {s: len(v) for s, v in self.split.items()}, "rhizotrons", flush=True)

    def T(self, rz):
        return len(self.idx[rz])

    def coords(self, lset, rz, t):
        key = (lset, rz, t)
        if key not in self._coords:
            self._coords[key] = np.flatnonzero(self.lab[lset][rz][t])
        return self._coords[key]


def normalize_floor(im, floor=0.0, lo=1.0, hi=99.8):
    """Per-frame percentile normalization; with floor > 0 the range (p_hi - p_lo) is at least `floor` (cache units),
    so near-empty frames are not stretched to full contrast. floor=0 reproduces tiptrack.normalize exactly."""
    a, b = np.percentile(im, [lo, hi])
    b = max(b, a + floor, a + 1.0)
    return np.clip((im - a) / (b - a), 0, 1).astype(np.float32)


def remove_small(m, min_size=SATO["min_size"]):
    from skimage.measure import label
    lab = label(m, connectivity=2)
    sizes = np.bincount(lab.ravel()); keep = sizes >= min_size; keep[0] = False
    return keep[lab]


def temporal_fuse(S, Zq, c=CARRY_Z, extra=None):
    """F_0 = S_0;  F_t = S_t  U  (F_{t-1} n {z_t >= c})  [U (extra_t n {z_t >= c})], small components removed.
    Roots persist, so yesterday's label is kept where today's ridge response still clears a lower bar."""
    weak = Zq >= int(round(c * ZQ))
    out = np.zeros_like(S)
    prev = None
    for t in range(len(S)):
        cur = S[t].copy()
        if extra is not None:
            cur |= extra[t] & weak[t]
        if prev is not None:
            cur |= prev & weak[t]
        cur = remove_small(cur) if cur.any() else cur
        out[t] = cur; prev = cur
    return out


# ============================================================================ models
def _dev():
    import torch
    return "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def build_model(cfg, pretrained=True):
    import torch, torch.nn as nn
    import segmentation_models_pytorch as smp
    w = "imagenet" if pretrained else None
    if cfg["model"] == "unet":
        return smp.Unet("resnet34", encoder_weights=w, in_channels=1, classes=1)
    if cfg["model"] == "stack":
        m = smp.Unet("resnet34", encoder_weights=w, in_channels=1, classes=1)  # smp sums RGB conv1 -> 1 channel
        g = m.encoder.conv1.weight.data  # 64,1,7,7
        conv = nn.Conv2d(cfg["k"] + 1, 64, 7, 2, 3, bias=False)
        nw = torch.zeros(64, cfg["k"] + 1, 7, 7)
        if cfg["stack_init"] == "center":  # frame t gets the pretrained filter, history starts at zero => identical to U-Net at init
            nw[:, -1] = g[:, 0]
        else:  # milestone: pretrained filter spread evenly over all frames
            nw[:] = g / (cfg["k"] + 1)
        conv.weight.data = nw
        m.encoder.conv1 = conv
        m.encoder._in_channels = cfg["k"] + 1
        return m

    class Cell(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.g = nn.Conv2d(2 * c, 4 * c, 3, padding=1)

        def forward(self, x, h, c):
            i, f, o, g = self.g(torch.cat([x, h], 1)).chunk(4, 1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
            return torch.sigmoid(o) * torch.tanh(c), c

    class ConvLSTMUNet(nn.Module):
        """Shared encoder per frame; ConvLSTM(s) over time on encoder features; skip/feature at level l = z_t + h_t (+ h_t^bwd)."""

        def __init__(self):
            super().__init__()
            base = smp.Unet("resnet34", encoder_weights=w, in_channels=1, classes=1)
            self.encoder, self.decoder, self.head = base.encoder, base.decoder, base.segmentation_head
            ch = self.encoder.out_channels
            self.levels = [len(ch) - 1] if cfg["levels"] == "bottleneck" else [len(ch) - 3, len(ch) - 2, len(ch) - 1]
            self.fw = nn.ModuleDict({str(l): Cell(ch[l]) for l in self.levels})
            self.bw = nn.ModuleDict({str(l): Cell(ch[l]) for l in self.levels}) if cfg["bidir"] else None

        def decode(self, f):
            try:
                return self.head(self.decoder(f))
            except TypeError:
                return self.head(self.decoder(*f))

        def forward(self, x, out_pos):
            B, T, H, W = x.shape
            feats = self.encoder(x.reshape(B * T, 1, H, W))
            feats = [f.reshape(B, T, *f.shape[1:]) for f in feats]
            hf, hb = {}, {}
            for l in self.levels:
                z = feats[l]; h = torch.zeros_like(z[:, 0]); c = torch.zeros_like(h)
                for t in range(max(out_pos) + 1):
                    h, c = self.fw[str(l)](z[:, t], h, c); hf[l, t] = h
                if self.bw is not None:
                    h = torch.zeros_like(z[:, 0]); c = torch.zeros_like(h)
                    for t in range(T - 1, min(out_pos) - 1, -1):
                        h, c = self.bw[str(l)](z[:, t], h, c); hb[l, t] = h
            outs = []
            for p in out_pos:
                f = [fe[:, p] for fe in feats]
                for l in self.levels:
                    f[l] = f[l] + hf[l, p] + (hb[l, p] if self.bw is not None else 0)
                outs.append(self.decode(f)[:, 0])
            return torch.stack(outs, 1)

    return ConvLSTMUNet()


def run_model(model, cfg, x, out_pos):
    """x: B,T,H,W frames. Returns logits B,len(out_pos),H,W for the requested time positions."""
    import torch
    if cfg["model"] == "clstm":
        return model(x, out_pos)
    k = cfg["k"]
    return torch.stack([model(x[:, p - k:p + 1])[:, 0] for p in out_pos], 1)


def layout(cfg):
    """Input frame offsets relative to t, and output positions within the window."""
    offs = list(range(-cfg["k"], 1))
    out = [cfg["k"]]
    if cfg["pair"]:
        offs.append(1); out.append(cfg["k"] + 1)
    elif cfg["bidir"]:
        offs.append(1)
    return offs, out


# ============================================================================ training
def soft_skel(x, iters=10):
    import torch.nn.functional as F
    ero = lambda a: -F.max_pool2d(-a, 3, 1, 1)
    opn = lambda a: F.max_pool2d(ero(a), 3, 1, 1)
    skel = F.relu(x - opn(x))
    for _ in range(iters):
        x = ero(x)
        d = F.relu(x - opn(x))
        skel = skel + F.relu(d - skel * d)
    return skel


def soft_cldice_loss(logits, y):
    """Shit et al. 2021 soft-clDice; logits, y: B,1,H,W."""
    p = logits.float().sigmoid()
    sp, sy = soft_skel(p), soft_skel(y)
    tprec = ((sp * y).sum((1, 2, 3)) + 1) / (sp.sum((1, 2, 3)) + 1)
    tsens = ((sy * p).sum((1, 2, 3)) + 1) / (sy.sum((1, 2, 3)) + 1)
    return (1 - 2 * tprec * tsens / (tprec + tsens)).mean()


def sample_batch(D, cfg, lset, bs, patch, rng, train_rz):
    import torch
    offs, outp = layout(cfg)
    xs, ys = [], []
    while len(xs) < bs:
        rz = rng.choice(train_rz)
        T = D.T(rz)
        t = rng.randrange(0, T - 1 if (cfg["pair"] and T > 1) else T)
        L = D.lab[lset][rz]
        H, W = L.shape[1:]
        ph, pw = min(patch, H), min(patch, W)
        cs = D.coords(lset, rz, t)
        if rng.random() < 0.5 and len(cs):  # half the crops centred on a label pixel (roots are ~1% of pixels)
            yy, xx = divmod(int(cs[rng.randrange(len(cs))]), W)
            i0 = int(np.clip(yy - ph // 2, 0, H - ph)); j0 = int(np.clip(xx - pw // 2, 0, W - pw))
        else:
            i0 = rng.randrange(0, H - ph + 1); j0 = rng.randrange(0, W - pw + 1)
        fi = [min(max(t + o, 0), T - 1) for o in offs]
        x = D.img[rz][fi, i0:i0 + ph, j0:j0 + pw].astype(np.float32)
        y = L[[min(t + p - cfg["k"], T - 1) for p in outp], i0:i0 + ph, j0:j0 + pw].astype(np.float32)
        if rng.random() < 0.5:
            x, y = x[..., ::-1], y[..., ::-1]
        x = np.clip(x, 0, 1) ** math.exp(rng.uniform(-0.3, 0.3))
        xs.append(np.ascontiguousarray(x)); ys.append(np.ascontiguousarray(y))
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


def amp_ctx():
    import torch, contextlib
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def train(cfg, D, run_dir, a, lset):
    import torch
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"]); rng = random.Random(cfg["seed"])
    dev = _dev()
    model = build_model(cfg, pretrained=not a.no_pretrained).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    ck = run_dir / "ckpt.pt"
    log, start, t0 = [], 1, time.time()
    if ck.exists():
        c = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"])
        rng.setstate(c["rng"]); torch.set_rng_state(c["torch_rng"]); np.random.set_state(c["np_rng"])
        log, start, t0 = c["log"], c["step"] + 1, time.time() - c["elapsed"]
        print(f"  resumed at step {c['step']}", flush=True)
    _, outp = layout(cfg)
    warm = a.steps // 3 if cfg["warmup"] == -1 else cfg["warmup"]
    acc = defaultdict(float); n_acc = 0
    for step in range(start, a.steps + 1):
        model.train()
        x, y = sample_batch(D, cfg, lset, a.bs, a.patch, rng, D.split["train"])
        x, y = x.to(dev), y.to(dev)
        with amp_ctx():
            lg = run_model(model, cfg, x, outp)
        lg = lg.float()
        seg = sum(TT.seg_loss(lg[:, i:i + 1], y[:, i:i + 1]) for i in range(len(outp)))
        loss = seg
        lm = torch.zeros((), device=dev); lc = torch.zeros((), device=dev)
        if cfg["mono"] > 0:
            lam = cfg["mono"] * (min(1.0, step / warm) if warm else 1.0)
            lm = TT.mono_loss(lg[:, 0:1], lg[:, 1:2]); loss = loss + lam * lm
        if cfg["cldice"] > 0:
            lc = sum(soft_cldice_loss(lg[:, i:i + 1], y[:, i:i + 1]) for i in range(len(outp)))
            loss = loss + cfg["cldice"] * lc
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        acc["loss"] += float(loss.detach()); acc["seg"] += float(seg.detach()) / len(outp)
        acc["mono"] += float(lm.detach()); acc["cldice"] += float(lc.detach()); n_acc += 1
        if step % a.log_every == 0 or step == a.steps:
            rec = {"step": step, **{k: v / n_acc for k, v in acc.items()}, "sec": round(time.time() - t0, 1)}
            log.append(rec); acc.clear(); n_acc = 0
            print("   ", json.dumps(rec), flush=True)
        if step % a.ckpt_every == 0 and step < a.steps:
            tmp = run_dir / "ckpt.tmp"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "rng": rng.getstate(), "torch_rng": torch.get_rng_state(), "np_rng": np.random.get_state(),
                        "log": log, "step": step, "elapsed": time.time() - t0}, tmp)
            os.replace(tmp, ck)
        if step % 100 == 0:
            claim(run_dir, refresh=True)
    sd = {k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}
    torch.save(sd, run_dir / "model.pt")
    json.dump({"cfg": cfg, "log": log, "train_sec": time.time() - t0, "steps": a.steps, "bs": a.bs, "patch": a.patch,
               "lr": a.lr, "device": dev, "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else dev},
              open(run_dir / "train.json", "w"), indent=1)
    return model


def load_model(cfg, run_dir):
    import torch
    m = build_model(cfg, pretrained=False)
    sd = torch.load(run_dir / "model.pt", map_location="cpu")
    m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
    return m.to(_dev()).eval()


# ============================================================================ inference / eval
def predict_series(model, cfg, D, rz, tile):
    """Probability maps for every frame of a rhizotron, sliding window (50% overlap) over the full frame."""
    import torch
    offs, outp = layout(cfg)
    outp = outp[:1]
    T, H, W = D.img[rz].shape
    th, tw = min(tile, H), min(tile, W)
    ys = sorted(set(list(range(0, H - th + 1, max(th // 2, 1))) + [H - th]))
    xs = sorted(set(list(range(0, W - tw + 1, max(tw // 2, 1))) + [W - tw]))
    coords = [(i, j) for i in ys for j in xs]
    probs = np.zeros((T, H, W), np.float16)
    with torch.no_grad():
        for t in range(T):
            fi = [min(max(t + o, 0), T - 1) for o in offs]
            x = D.img[rz][fi].astype(np.float32)
            acc = np.zeros((H, W), np.float32); cnt = np.zeros((H, W), np.float32)
            for b in range(0, len(coords), 4):
                cs = coords[b:b + 4]
                xb = torch.from_numpy(np.stack([x[:, i:i + th, j:j + tw] for i, j in cs])).to(_dev())
                with amp_ctx():
                    pr = run_model(model, cfg, xb, outp)[:, 0].float().sigmoid().cpu().numpy()
                for (i, j), p in zip(cs, pr):
                    acc[i:i + th, j:j + tw] += p; cnt[i:i + th, j:j + tw] += 1
            probs[t] = acc / np.maximum(cnt, 1)
    return probs


def dice(p, y):
    s = p.sum() + y.sum()
    return float(2 * (p & y).sum() / s) if s else 1.0


def vanished(m_t, m_t1, tol=1):
    from scipy.ndimage import binary_dilation
    return m_t & ~(binary_dilation(m_t1, iterations=tol) if tol else m_t1)


def frame_metrics(D, rz, masks):
    """Per-frame test metrics for one rhizotron series (masks: T,H,W bool)."""
    from skimage.morphology import skeletonize
    T, H, W = masks.shape
    band = np.zeros((H, W), bool); band[max(0, H // 2 - SEAM_BAND):H // 2 + SEAM_BAND] = True
    rows = []
    skel = [skeletonize(m) for m in masks]
    for t in range(T):
        m = masks[t]; Lb = D.lab["base"][rz][t]; Lf = D.lab["fused"][rz][t]
        sy = skeletonize(Lb)
        tprec = (skel[t] & Lb).sum() / max(skel[t].sum(), 1); tsens = (sy & m).sum() / max(sy.sum(), 1)
        img = D.img[rz][t].astype(np.float32)
        r = dict(rz=rz, t=t, T=T, hours=D.idx[rz][t]["hours"], pred_area=int(m.sum()), lab_area=int(Lb.sum()),
                 dice=dice(m, Lb), iou=float((m & Lb).sum() / max((m | Lb).sum(), 1)) if (m | Lb).any() else 1.0,
                 cldice=float(2 * tprec * tsens / max(tprec + tsens, 1e-8)), dice_fused=dice(m, Lf),
                 dice_seam=dice(m & band, Lb & band), dice_offseam=dice(m & ~band, Lb & ~band),
                 recall=float((m & Lb).sum() / max(Lb.sum(), 1)), inter=int((m & Lb).sum()))
        if Lb.any():
            med = np.median(img[Lb])
            for nm, sel in (("faint", Lb & (img < med)), ("bright", Lb & (img >= med))):
                r[f"recall_{nm}"] = float((m & sel).sum() / sel.sum()) if sel.any() else float("nan")
        else:
            r["recall_faint"] = r["recall_bright"] = float("nan")
        if t + 1 < T:
            v = vanished(m, masks[t + 1]); vs = vanished(skel[t], masks[t + 1])
            r.update(vanish=float(v.sum() / m.sum()) if m.any() else float("nan"), vanished_px=int(v.sum()),
                     vanish_per_label=float(v.sum() / Lb.sum()) if Lb.any() else float("nan"),
                     vanish_skel=float(vs.sum() / skel[t].sum()) if skel[t].any() else float("nan"))
        else:
            r.update(vanish=float("nan"), vanished_px=0, vanish_per_label=float("nan"), vanish_skel=float("nan"))
        rows.append(r)
    return rows


ROI_MARGIN = 16  # px at 2x-down; registration leaves all-zero bands of up to 11 rows / 8 columns at the frame edges


def prune(M):
    """Post-processing applied identically to every model: zero a 16-px border (registration bands, whose edges
    look like ridges and persist across days), then the label rule: drop connected components under 30 px."""
    M = M.copy()
    r = ROI_MARGIN
    M[:, :r] = False; M[:, -r:] = False; M[:, :, :r] = False; M[:, :, -r:] = False
    return np.stack([remove_small(m) if m.any() else m for m in M])


def evaluate(model, cfg, D, run_dir, a, lset):
    # 1) threshold on val (Dice vs the labels the run was trained on; selftrain runs use fused labels on val)
    vlset = "fused" if lset == "selftrain" else lset
    vd = {th: [] for th in THRESHOLDS}; vvan = {th: [] for th in THRESHOLDS}
    for rz in D.split["val"]:
        P = predict_series(model, cfg, D, rz, a.tile)
        for th in THRESHOLDS:
            M = prune(P > th)
            vd[th] += [dice(M[t], D.lab[vlset][rz][t]) for t in range(len(M))]
            vvan[th] += [vanished(M[t], M[t + 1]).sum() / M[t].sum() for t in range(len(M) - 1) if M[t].any()]
    best = max(THRESHOLDS, key=lambda th: np.mean(vd[th]))
    val = {"threshold": best, "val_dice": float(np.mean(vd[best])), "val_vanish": float(np.mean(vvan[best])) if vvan[best] else None,
           "val_dice_at_0.5": float(np.mean(vd[0.5])), "val_ref": vlset,
           "curve": {str(th): [float(np.mean(vd[th])), float(np.mean(vvan[th])) if vvan[th] else None] for th in THRESHOLDS}}
    json.dump(val, open(run_dir / "eval_val.json", "w"), indent=1)
    # 2) test at the val-selected threshold; per-frame metrics + packed masks for downstream analysis
    rows, packed = [], {}
    for rz in D.split["test"]:
        Mraw = predict_series(model, cfg, D, rz, a.tile) > best
        M = prune(Mraw)
        fr = frame_metrics(D, rz, M)
        for r, mr in zip(fr, Mraw):  # keep the unpruned Dice for transparency
            r["dice_raw"] = dice(mr, D.lab["base"][rz][r["t"]]); r["pred_area_raw"] = int(mr.sum())
        rows += fr
        packed[rz] = np.packbits(M, axis=-1)
    write_csv(run_dir / "test_frames.csv", rows)
    np.savez_compressed(run_dir / "masks_test.npz", **packed)
    return val, rows


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    os.replace(tmp, path)


# ============================================================================ self-training labels
def selftrain_labels(D, work, a, teacher):
    """Teacher predictions on train rhizotrons, gated by weak ridge evidence, then temporal fusion."""
    out = Path(work) / "labels_selftrain.npz"
    st = {}
    if out.exists():
        z = np.load(out)
        st = {rz: np.unpackbits(z[rz], axis=-1)[..., :D.W].astype(bool) for rz in z.files}
    else:
        tdir = Path(work) / "runs" / teacher
        tcfg = json.load(open(tdir / "train.json"))["cfg"]
        th = json.load(open(tdir / "eval_val.json"))["threshold"]
        model = load_model(tcfg, tdir)
        for rz in D.split["train"]:
            P = prune(predict_series(model, tcfg, D, rz, a.tile) > th)  # same 30-px rule as labels and evaluation
            st[rz] = temporal_fuse(D.lab["base"][rz], D.zq[rz], CARRY_Z, extra=P)
        np.savez_compressed(out, **{rz: np.packbits(v, axis=-1) for rz, v in st.items()})
        del model
    lab = dict(D.lab["fused"]); lab.update(st)
    D.lab["selftrain"] = lab
    stats = {rz: dict(area_fused=int(D.lab["fused"][rz].sum()), area_self=int(st[rz].sum())) for rz in st}
    json.dump(stats, open(Path(work) / "labels_selftrain_stats.json", "w"), indent=1)


# ============================================================================ runner
WORKER = os.uname().nodename  # per machine: a restarted worker on the same VM owns its old claims
CLAIM_STALE_SEC = 900  # a claim not refreshed for 15 min belongs to a dead worker


def claim(rd, refresh=False):
    """Two Colab workers share W/runs; a run is claimed by writing claim.json, refreshed at every checkpoint."""
    f = rd / "claim.json"
    if f.exists() and not refresh:
        try:
            c = json.load(open(f))
            mine = c["worker"] == WORKER or c["worker"].startswith(WORKER + "-")  # also claims of an earlier process on this machine
            if not mine and time.time() - c["time"] < CLAIM_STALE_SEC:
                return False
        except Exception:
            pass
    json.dump({"worker": WORKER, "time": time.time()}, open(f, "w"))
    return True


def cmd_run(a):
    import torch
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    work, res = Path(a.work), Path(a.results)
    (work / "runs").mkdir(parents=True, exist_ok=True); res.mkdir(parents=True, exist_ok=True)
    todo = [c for c in suite() if c["prio"] <= a.max_priority and (not a.only or re.search(a.only, c["name"]))]
    todo.sort(key=lambda c: ORDER.index(c["name"]) if c["name"] in ORDER else 999)
    pending = [c for c in todo if not (work / "runs" / c["name"] / "done.json").exists()]
    if a.reverse:  # second worker: walk the suite from the other end
        pending = pending[::-1]
    print(f"{len(todo)} runs selected, {len(todo) - len(pending)} already done, {len(pending)} to go (worker {WORKER})", flush=True)
    if not pending:
        import analysis; analysis.report(a); return
    D = Data(a.data, smoke=a.smoke, norm_floor=a.norm_floor)
    start = time.time()
    while True:  # re-scan after every pass: Drive views can be stale, and claims from a killed worker expire
        did = _run_pass(a, D, work, res, pending, start)
        pending = [c for c in todo if not (work / "runs" / c["name"] / "done.json").exists()]
        if a.reverse:
            pending = pending[::-1]
        if not pending or (not did and not any((work / "runs" / c["name"] / "claim.json").exists() for c in pending)):
            break
        if not did:
            print(f"  {len(pending)} runs pending but claimed elsewhere; waiting 5 min", flush=True); time.sleep(300)
        if a.hours and (time.time() - start) / 3600 > a.hours:
            break
    print(f"\n=== {datetime.now():%H:%M:%S} ALLDONE (selected priorities)", flush=True)


def _run_pass(a, D, work, res, pending, start):
    import torch
    did = 0
    for c in pending:
        if a.hours and (time.time() - start) / 3600 > a.hours:
            print(f"time budget of {a.hours} h used; stopping before {c['name']}", flush=True); break
        rd = work / "runs" / c["name"]; rd.mkdir(exist_ok=True)
        if (rd / "done.json").exists() or not claim(rd):  # finished or being run by the other worker
            print(f"  skip {c['name']}: done or claimed by another worker", flush=True); continue
        print(f"\n=== {datetime.now():%H:%M:%S} [{c['prio']}] {c['name']}", flush=True)
        t0 = time.time()
        try:
            lset = c["labels"]
            if lset == "selftrain":
                if not (work / "runs" / c["teacher"] / "done.json").exists():
                    print(f"  teacher {c['teacher']} not done; skipping", flush=True); continue
                selftrain_labels(D, work, a, c["teacher"])
            if (rd / "model.pt").exists() and (rd / "train.json").exists():
                model = load_model(c, rd)
            else:
                model = train(c, D, rd, a, lset)
            t1 = time.time()
            claim(rd, refresh=True)
            val, rows = evaluate(model, c, D, rd, a, lset)
            json.dump({"name": c["name"], "train_sec": json.load(open(rd / "train.json"))["train_sec"],
                       "eval_sec": time.time() - t1, "wall_sec": time.time() - t0, "finished": datetime.now().isoformat(),
                       "smoke": a.smoke, "steps": a.steps}, open(rd / "done.json", "w"), indent=1)
            (rd / "ckpt.pt").unlink(missing_ok=True)
            m = np.nanmean([r["dice"] for r in rows]); v = np.nanmean([r["vanish"] for r in rows])
            print(f"  done in {(time.time() - t0) / 60:.1f} min: thr {val['threshold']}, test Dice {m:.3f}, vanish {v:.3f}", flush=True)
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            tb = traceback.format_exc(); print(tb, flush=True)
            with open(res / "failures.log", "a") as f:
                f.write(f"--- {datetime.now()} {c['name']}\n{tb}\n")
            continue
        did += 1
        try:
            import analysis; analysis.report(a, D=D)
        except Exception:
            tb = traceback.format_exc(); print("report failed (training continues):\n" + tb, flush=True)
            with open(res / "failures.log", "a") as f:
                f.write(f"--- {datetime.now()} report\n{tb}\n")
    return did


def cmd_report(a):
    import analysis
    analysis.report(a)


# One GPU session (Colab plan limit) => order for breadth: seed 1, then key ablations, then seed 2, then the rest.
ORDER = ["unet_base_s0", "stackc_base_s0", "clstm_base_s0", "clstmmono_base_s0", "unet_fused_s0", "clstmmono_fused_s0",
         "unet_base_s1", "stackc_base_s1", "clstm_base_s1", "clstmmono_base_s1",
         "clstmmono_self_s0", "clstmpair_l0_s0", "stacka_base_s0", "clstm_bidir_s0",
         "clstmmono_l0.3_s0", "clstmmono_l3_s0", "clstm_k4_s0", "clstm_k1_s0", "clstm_ms_s0",
         "unet_base_s2", "stackc_base_s2", "clstm_base_s2", "clstmmono_base_s2",
         "clstmmono_l0.1_s0", "clstmmono_warm_s0", "clstm_cldice_s0", "clstm_fused_s0",
         "unet_fused_s1", "clstmmono_fused_s1", "unet_fused_s2", "clstmmono_fused_s2", "unet_nf_s0", "unet_nf_s1"]


def cmd_list(a):
    for c in sorted(suite(), key=lambda c: c["prio"]):
        print(f"P{c['prio']}  {c['group']:7s} {c['name']}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    q = s.add_parser("prepare"); q.add_argument("--data", required=True); q.add_argument("--workers", type=int, default=os.cpu_count())
    q.set_defaults(fn=cmd_prepare)
    for nm, fn in (("run", cmd_run), ("report", cmd_report)):
        q = s.add_parser(nm)
        q.add_argument("--data", required=True); q.add_argument("--work", default="work"); q.add_argument("--results", default="results")
        q.add_argument("--max_priority", type=int, default=9); q.add_argument("--only")
        q.add_argument("--hours", type=float, default=0, help="stop starting new runs after this many hours (0 = no limit)")
        q.add_argument("--steps", type=int, default=3000); q.add_argument("--bs", type=int, default=8)
        q.add_argument("--patch", type=int, default=256); q.add_argument("--tile", type=int, default=1024)
        q.add_argument("--lr", type=float, default=3e-4); q.add_argument("--log_every", type=int, default=100)
        q.add_argument("--ckpt_every", type=int, default=500); q.add_argument("--no_pretrained", action="store_true")
        q.add_argument("--smoke", action="store_true", help="tiny subset (2 rhizotrons/split x 3 frames, 4x subsampled)")
        q.add_argument("--reverse", action="store_true", help="second worker: run the suite in reverse priority order")
        q.add_argument("--norm_floor", type=float, default=0.0, help="minimum percentile range for input normalization (use only with --only unet_nf)")
        q.set_defaults(fn=fn)
    q = s.add_parser("list"); q.set_defaults(fn=cmd_list)
    a = p.parse_args(); a.fn(a)


if __name__ == "__main__":
    main()
