"""Phase 2: Approach A, restore the degraded face, then recognise it with ArcFace (run on the AWS GPU instance).

Stages (python scripts/phase2.py <stage>):
  restore  for every (level, method): restore the probe faces, embed them with ArcFace, measure
           PSNR / SSIM / LPIPS. Resumable: finished (level, method) pairs are skipped on a rerun.
  eval     recognition metrics (TAR at FAR 1e-3 and 1e-4, false-match rate at a fixed threshold, AUC)
           + quality metrics -> results table and the "w vs false-match rate" figures.
  all      both, in order.

Protocol (same as Phase 1): the first photo of each LFW pair is the clean enrolled gallery face, the
second photo is the camera frame: degraded, then restored. The degraded probes are identical to Phase 1.

Extra impostor pairs (promised in the proposal): the 6000 official pairs only contain 3000 different-person
pairs (FAR floor ~3e-4). Because gallery i and probe j are both embedded already, we also compare gallery i
with every probe j of a different person: ~36 million impostor pairs, so FAR 1e-4 is measurable.

Options: --levels x16 x32 hard   --stride 20 (use every 20th pair, a quick test run)
"""
import argparse
import csv

import cv2
import matplotlib
import numpy as np
from sklearn.metrics import roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import common as C
from phase1 import device

W_SWEEP = [0.0, 0.25, 0.5, 0.75, 1.0]
METHODS = ["none", "classical", "gfpgan"] + [f"cf_w{w:g}" for w in W_SWEEP]
DEFAULT_LEVELS = ["x16", "x32", "hard"]
CHUNK = 200       # pairs per batch
Q_EVERY = 6       # quality metrics on every 6th probe (1000 images): SSIM and LPIPS are slow
FARS = (1e-3, 1e-4)


def out_dir():
    d = C.OUT / "phase2"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cache_dir(stride):
    d = C.CACHE / f"phase2_s{stride}"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------- restore stage

class Context:
    """Everything the restore stage needs, loaded once."""

    def __init__(self, stride):
        self.dev = device()
        self.lfw, pairs = C.ensure_lfw()
        self.img1, self.img2, self.same, _ = C.read_pairs(pairs, self.lfw)
        self.idx = np.arange(0, len(self.img1), stride)
        self.lms = C.detect_landmarks(self.img1 + self.img2, self.lfw, self.dev)
        self.arc = C.ArcFace(C.ensure_arcface())
        self._gf = self._cf = self._lp = None

    def face(self, rel):
        return C.align_512(cv2.imread(str(self.lfw / rel)), self.lms[rel])

    def apply(self, method, faces):
        import restorers as R
        if method == "none":
            return faces
        if method == "classical":
            return R.classical(faces)
        if method == "gfpgan":
            self._gf = self._gf or R.GFPGAN(self.dev)
            return self._gf(faces)
        self._cf = self._cf or R.CodeFormerRestorer(self.dev)
        return self._cf(faces, w=float(method.split("_w")[1]))

    def lpips(self, a, b):
        """LPIPS (AlexNet) between two lists of BGR faces, one value per pair. Lower = more similar."""
        import lpips
        import torch
        self._lp = self._lp or lpips.LPIPS(net="alex", verbose=False).to(self.dev)

        def t(fs):
            x = torch.from_numpy(np.stack([f[:, :, ::-1] for f in fs]).astype(np.float32) / 127.5 - 1)
            return x.permute(0, 3, 1, 2).to(self.dev)
        with torch.no_grad():
            return self._lp(t(a), t(b)).flatten().cpu().numpy()


def quality(ctx, outs, refs):
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    psnr = [peak_signal_noise_ratio(r, o, data_range=255) for o, r in zip(outs, refs)]
    ssim = [structural_similarity(r, o, channel_axis=2, data_range=255) for o, r in zip(outs, refs)]
    return np.array(psnr), np.array(ssim), ctx.lpips(outs, refs)


def run_one(ctx, level, method, cdir):
    f = cdir / f"{level}__{method}.npz"
    if f.exists():
        return
    k = C.LEVELS.index(level) if level != "clean" else -1
    n = len(ctx.idx)
    emb = np.zeros((n, 512), np.float16)
    qs = {"psnr": [], "ssim": [], "lpips": []}
    for s in range(0, n, CHUNK):
        ids = ctx.idx[s:s + CHUNK]
        clean = [ctx.face(ctx.img2[i]) for i in ids]
        probes = clean if level == "clean" else [C.degrade(c, level, np.random.default_rng([i, k]))
                                                 for i, c in zip(ids, clean)]
        outs = ctx.apply(method, probes)
        emb[s:s + len(ids)] = ctx.arc.embed(outs)
        sel = [j for j, i in enumerate(ids) if i % Q_EVERY == 0]
        if sel:
            for key, v in zip(qs, quality(ctx, [outs[j] for j in sel], [clean[j] for j in sel])):
                qs[key].append(v)
        print(f"  {level}/{method}: {min(s + CHUNK, n)}/{n}", flush=True)
    np.savez(f, emb=emb, **{key: np.concatenate(v) for key, v in qs.items()})


def stage_restore(levels, stride):
    ctx = Context(stride)
    cdir = cache_dir(stride)
    g = cdir / "gallery.npy"
    if not g.exists():  # clean enrolled faces (photo 1 of every pair)
        e = [ctx.arc.embed([ctx.face(ctx.img1[i]) for i in ctx.idx[s:s + CHUNK]])
             for s in range(0, len(ctx.idx), CHUNK)]
        np.save(g, np.concatenate(e).astype(np.float16))
    run_one(ctx, "clean", "none", cdir)
    for level in levels:
        for method in METHODS:
            run_one(ctx, level, method, cdir)
    print("restore stage done:", cdir)


# ---------------------------------------------------------------- eval stage

def kth_largest_threshold(imp, far):
    """Similarity above which at most `far` of the impostor pairs are accepted."""
    k = int(np.floor(far * len(imp)))
    return float(np.partition(imp, len(imp) - 1 - k)[len(imp) - 1 - k])


def stage_eval(levels, stride):
    cdir = cache_dir(stride)
    lfw, pairs = C.ensure_lfw()
    img1, img2, same, _ = C.read_pairs(pairs, lfw)
    idx = np.arange(0, len(img1), stride)
    same = same[idx]
    names = np.array([img1[i].split("/")[0] for i in idx])
    other = names[:, None] != names[None, :]                     # (gallery i, probe j) are different people
    gal = np.load(cdir / "gallery.npy").astype(np.float32)

    def sims(f):
        z = np.load(f)
        s = gal @ z["emb"].astype(np.float32).T                    # (gallery, probe) cosine similarities
        return s, z

    s_clean, _ = sims(cdir / "clean__none.npz")
    thr = {far: kth_largest_threshold(s_clean[other], far) for far in FARS}
    print("clean thresholds:", thr, "| impostor pairs:", int(other.sum()))

    rows = []
    for level in levels:
        for method in METHODS:
            s, z = sims(cdir / f"{level}__{method}.npz")
            gen, imp, diag = np.diag(s)[same], s[other], np.diag(s)
            row = {"level": level, "method": method, "auc": roc_auc_score(same, diag)}
            for far in FARS:
                tag = f"{far:g}"
                row[f"tar_own@{tag}"] = float((gen > kth_largest_threshold(imp, far)).mean())
                row[f"tar_fixed@{tag}"] = float((gen > thr[far]).mean())
                row[f"fmr_fixed@{tag}"] = float((imp > thr[far]).mean())
            row.update(psnr=float(z["psnr"].mean()), ssim=float(z["ssim"].mean()), lpips=float(z["lpips"].mean()))
            rows.append(row)
            print(f"  {level:5s} {method:11s} TARfix@1e-3 {100 * row['tar_fixed@0.001']:5.1f}%  "
                  f"FMRfix@1e-3 {row['fmr_fixed@0.001']:.2e}  LPIPS {row['lpips']:.3f}", flush=True)

    d = out_dir()
    with open(d / "phase2_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    head = ("| Level | Method | AUC | TAR@1e-3 (own thr) | TAR@1e-4 (own thr) | TAR (clean thr 1e-3) | "
            "FMR (clean thr 1e-3) | FMR (clean thr 1e-4) | PSNR | SSIM | LPIPS |")
    lines = [head, "|" + "---|" * 11]
    for r in rows:
        lines.append(f"| {r['level']} | {r['method']} | {r['auc']:.4f} | {100 * r['tar_own@0.001']:.1f}% | "
                     f"{100 * r['tar_own@0.0001']:.1f}% | {100 * r['tar_fixed@0.001']:.1f}% | "
                     f"{r['fmr_fixed@0.001']:.2e} | {r['fmr_fixed@0.0001']:.2e} | {r['psnr']:.2f} | "
                     f"{r['ssim']:.3f} | {r['lpips']:.3f} |")
    note = (f"\nClean threshold = similarity cut-off giving FAR 1e-3 (= {thr[1e-3]:.3f}) / 1e-4 (= {thr[1e-4]:.3f}) on "
            "CLEAN probes, kept fixed for degraded/restored probes. FMR = share of different-person pairs accepted "
            f"at that threshold (nominal value on clean: 1e-3 / 1e-4). Impostor pairs: {int(other.sum())}.")
    (d / "phase2_results.md").write_text("\n".join(lines) + note + "\n")
    print("\n" + "\n".join(lines) + note)
    figures(rows, levels, d)


def figures(rows, levels, d):
    get = lambda lv, m, key: next(r[key] for r in rows if r["level"] == lv and r["method"] == m)
    cf = [f"cf_w{w:g}" for w in W_SWEEP]
    for key, ylabel, fname, log in [("fmr_fixed@0.001", "false-match rate at clean FAR-1e-3 threshold", "w_vs_fmr.png", True),
                                    ("tar_fixed@0.001", "true-accept rate at clean FAR-1e-3 threshold", "w_vs_tar.png", False)]:
        fig, axes = plt.subplots(1, len(levels), figsize=(5 * len(levels), 4.2), squeeze=False)
        for ax, lv in zip(axes[0], levels):
            ax.plot(W_SWEEP, [get(lv, m, key) for m in cf], "o-", color="tab:red", label="CodeFormer (w sweep)")
            for m, c in [("none", "k"), ("classical", "tab:green"), ("gfpgan", "tab:blue")]:
                ax.axhline(get(lv, m, key), color=c, ls="--", label=m if m != "none" else "no restoration")
            if log:
                ax.set_yscale("log")
                ax.axhline(1e-3, color="grey", ls=":", label="nominal 1e-3")
            ax.set_title(lv)
            ax.set_xlabel("CodeFormer weight w (0 generative, 1 faithful)", fontsize=9)
            ax.set_ylabel(ylabel, fontsize=8)
            ax.grid(alpha=0.3)
        axes[0][0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(d / fname, dpi=170)
    # does "looks better" mean "recognised better"? LPIPS (lower = closer to the clean photo) vs TAR
    fig, axes = plt.subplots(1, len(levels), figsize=(5 * len(levels), 4.2), squeeze=False)
    for ax, lv in zip(axes[0], levels):
        for m in METHODS:
            ax.scatter(get(lv, m, "lpips"), get(lv, m, "tar_fixed@0.001"), s=40)
            ax.annotate(m, (get(lv, m, "lpips"), get(lv, m, "tar_fixed@0.001")), fontsize=7)
        ax.set_title(lv)
        ax.set_xlabel("LPIPS to the clean photo (lower = looks closer)")
        ax.set_ylabel("TAR at clean FAR-1e-3 threshold")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(d / "quality_vs_recognition.png", dpi=170)
    print("saved figures in", d)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["restore", "eval", "all", "figs"])
    ap.add_argument("--levels", nargs="+", default=DEFAULT_LEVELS)
    ap.add_argument("--stride", type=int, default=1)
    a = ap.parse_args()
    if a.stage in ("restore", "all"):
        stage_restore(a.levels, a.stride)
    if a.stage in ("eval", "all"):
        stage_eval(a.levels, a.stride)
    if a.stage == "figs":   # redraw the figures from the saved CSV (no GPU work)
        import csv
        d = C.OUT / "phase2"
        rows = [{k: (v if k in ("level", "method") else float(v)) for k, v in r.items()}
                for r in csv.DictReader(open(d / "phase2_results.csv"))]
        figures(rows, a.levels, d)
