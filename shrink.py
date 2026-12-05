"""Downscale every frame by 2 (2x2 blocks), keeping folder structure and filenames.

  python shrink.py SRC DST                 # milestone behaviour: 2x2 block mean, float32 TIFF
  python shrink.py SRC DST --sum16 -j 8    # Drive cache: 2x2 block SUM as zlib-compressed uint16

--sum16 is lossless w.r.t. the block mean (sum = 4 * mean) and every downstream step uses
per-frame percentile normalization, which is invariant to that scale factor. It is ~10x
smaller on disk because the dark background compresses well. Frames whose block sum would
overflow uint16 fall back to float32 block mean (reported at the end).
"""
import argparse
from multiprocessing import Pool
from pathlib import Path
import numpy as np, tifffile

def one(job):
    p, src, dst, sum16 = job
    out = Path(dst) / p.relative_to(src)
    if out.exists():
        return 0
    a = tifffile.imread(p).astype(np.float32)
    H, W = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
    s = a[:H, :W].reshape(H // 2, 2, W // 2, 2).sum((1, 3))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part.tif")
    if sum16 and s.max() <= 65535:
        tifffile.imwrite(tmp, s.astype(np.uint16), compression="zlib")
        fell_back = 0
    else:
        tifffile.imwrite(tmp, (s / 4).astype(np.float32), compression="zlib" if sum16 else None)
        fell_back = int(sum16)
    tmp.rename(out)
    return fell_back


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src"); p.add_argument("dst")
    p.add_argument("--sum16", action="store_true"); p.add_argument("-j", type=int, default=2)
    A = p.parse_args()
    files = sorted(f for f in Path(A.src).rglob("*.tif") if not f.name.endswith(".part.tif"))
    fb = 0
    with Pool(A.j) as pool:
        for i, r in enumerate(pool.imap_unordered(one, [(f, A.src, A.dst, A.sum16) for f in files], chunksize=4)):
            fb += r
            if (i + 1) % 100 == 0:
                print(i + 1, flush=True)
    print("done", len(files), "float32 fallbacks:", fb)


if __name__ == "__main__":
    main()
