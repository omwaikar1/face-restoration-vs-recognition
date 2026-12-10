"""Phase 4: real low-quality faces (TinyFace) + failure analysis. Runs on the AWS GPU instance.

Test set: TinyFace Testing_Set (tiny web face crops, at most 32x32 px). From N identities that appear in both
Probe and Gallery_Match we take one probe photo and one gallery photo each -> N genuine pairs and N*(N-1) impostor
pairs. TinyFace has no clean photos, so every method is applied to BOTH sides of a pair.

Each tiny crop is resized to 400x400 and padded to 512x512, which puts it exactly where the 112x112 ArcFace crop
looks (the central 400 px of the 512 FFHQ layout). So restorers, ArcFace and the student all run through the same
code as the LFW experiments. The landmark detector cannot work at 32 px, hence no alignment step.

Methods: none (bicubic upscale), classical, gfpgan, cf_w0.5, cf_w1 (restore -> ArcFace) and student (Approach B).
Metrics: rank-1 identification, AUC, TAR at FAR 1e-3 / 1e-4 with each method's own threshold, and TAR / false-match
rate at the threshold that gives FAR 1e-3 / 1e-4 on CLEAN LFW (the Phase 2 / 3 operating point).
Failure grids: false_matches.png, false_rejects.png, restoration_created_matches.png.
"""
import argparse
import csv

import cv2
import matplotlib
import numpy as np
import scipy.io as sio
from sklearn.metrics import roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import common as C
import phase2 as P2
import phase3 as P3
from phase1 import device

TINY = C.DATA / "tinyface" / "tinyface" / "Testing_Set"
METHODS = ["none", "classical", "gfpgan", "cf_w0.5", "cf_w1", "student"]
CHUNK = 100


def load_subset(n_ids, seed=0):
    """-> (ids, probe_files, gallery_files): one probe and one gallery photo for each of n_ids random identities."""
    p, g = sio.loadmat(TINY / "probe_img_ID_pairs.mat"), sio.loadmat(TINY / "gallery_match_img_ID_pairs.mat")
    pid, gid = p["probe_ids"].ravel(), g["gallery_ids"].ravel()
    pn, gn = [x[0][0] for x in p["probe_set"]], [x[0][0] for x in g["gallery_set"]]
    common = np.array(sorted(set(pid.tolist()) & set(gid.tolist())))
    ids = np.sort(np.random.default_rng(seed).choice(common, min(n_ids, len(common)), replace=False))
    pf = [str(TINY / "Probe" / pn[int(np.flatnonzero(pid == i)[0])]) for i in ids]
    gf = [str(TINY / "Gallery_Match" / gn[int(np.flatnonzero(gid == i)[0])]) for i in ids]
    return ids, pf, gf


def to512(path):
    img = cv2.resize(cv2.imread(path), (400, 400), interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(img, 56, 56, 56, 56, cv2.BORDER_REPLICATE)


class Runner:
    def __init__(self):
        self.dev = device()
        self.arc = C.ArcFace(C.ensure_arcface())
        self._gf = self._cf = self.student = None

    def restore(self, method, faces):
        import restorers as R
        if method in ("none", "student"):
            return faces
        if method == "classical":
            return R.classical(faces)
        if method == "gfpgan":
            self._gf = self._gf or R.GFPGAN(self.dev)
            return self._gf(faces)
        self._cf = self._cf or R.CodeFormerRestorer(self.dev)
        return self._cf(faces, w=float(method.split("_w")[1]))

    def embed(self, method, crops):
        if method != "student":
            return P3.teacher_embed(self.arc, crops)
        import torch
        out = []
        with torch.no_grad():
            for i in range(0, len(crops), 256):
                e = self.student(P3.to_input(torch.from_numpy(crops[i:i + 256]).cuda()))
                out.append(torch.nn.functional.normalize(e.float(), dim=1).cpu().numpy())
        return np.concatenate(out)

    def load_student(self):
        import torch
        w = P3.student_weights()
        if not w.exists():
            return False
        self.student = P3.make_student().cuda().to(memory_format=torch.channels_last)
        self.student.load_state_dict(torch.load(w, map_location="cuda", weights_only=True))
        self.student.eval()
        return True


def cache_name(method):
    return f"student{P3.TAG}.npz" if method == "student" else f"{method}.npz"


def run_method(rn, method, files, n, cdir):
    """Restore all 2n faces (probes then gallery), keep the 112x112 crops ArcFace sees, and embed them."""
    f = cdir / cache_name(method)
    if f.exists():
        return
    crops = np.zeros((len(files), 112, 112, 3), np.uint8)
    for s in range(0, len(files), CHUNK):
        faces = rn.restore(method, [to512(p) for p in files[s:s + CHUNK]])
        crops[s:s + CHUNK] = np.stack([cv2.warpAffine(x, rn.arc.M, (112, 112)) for x in faces])
        print(f"  {method}: {min(s + CHUNK, len(files))}/{len(files)}", flush=True)
    emb = rn.embed(method, crops).astype(np.float16)
    np.savez(f, crops=crops, emb=emb)


def lfw_thresholds(kind, stride=4):
    """Similarity thresholds giving FAR 1e-3 / 1e-4 on CLEAN LFW probes, from the cached Phase 2 (ArcFace) or Phase 3 (student) scores."""
    lfw, pairs = C.ensure_lfw()
    img1, _, _, _ = C.read_pairs(pairs, lfw)
    idx = np.arange(0, len(img1), stride)
    names = np.array([img1[i].split("/")[0] for i in idx])
    other = names[:, None] != names[None, :]
    if kind == "student":
        d = C.CACHE / f"phase3_s{stride}{P3.TAG}"
        if not (d / "clean__student2.npy").exists():
            return None
        gal, pro = np.load(d / "clean__student1.npy"), np.load(d / "clean__student2.npy")
    else:
        d = P2.cache_dir(stride)
        gal, pro = np.load(d / "gallery.npy").astype(np.float32), np.load(d / "clean__none.npz")["emb"].astype(np.float32)
    s = gal @ pro.T
    return {far: P2.kth_largest_threshold(s[other], far) for far in P2.FARS}


def metrics(S, thr):
    n = len(S)
    diag = np.diag(S)
    imp = S[~np.eye(n, dtype=bool)]
    row = {"rank1": float((S.argmax(1) == np.arange(n)).mean()),
           "auc": float(roc_auc_score(np.r_[np.ones(n), np.zeros(len(imp))], np.r_[diag, imp]))}
    for far in P2.FARS:
        tag = f"{far:g}"
        row[f"tar_own@{tag}"] = float((diag > P2.kth_largest_threshold(imp, far)).mean())
        if thr:
            row[f"tar_fixed@{tag}"] = float((diag > thr[far]).mean())
            row[f"fmr_fixed@{tag}"] = float((imp > thr[far]).mean())
    return row


def pair_image(crops_p, crops_g, i, j):
    """Probe i next to gallery j, as RGB, upscaled for viewing."""
    big = lambda c: cv2.resize(c, (112, 112), interpolation=cv2.INTER_NEAREST)[:, :, ::-1]
    return np.concatenate([big(crops_p[i]), big(crops_g[j])], axis=1)


def failure_figures(data, n, d):
    """data: method -> dict(crops_p, crops_g, S). Writes the three failure grids."""
    K = 6
    eye = np.eye(n, dtype=bool)
    shown = [m for m in ["none", "gfpgan", "cf_w1", "student"] if m in data]

    def grid(fname, picker, title):
        fig, axes = plt.subplots(len(shown), K, figsize=(2.6 * K, 1.75 * len(shown) + 0.6), squeeze=False)
        for r, m in enumerate(shown):
            for c, (i, j, s) in enumerate(picker(data[m])):
                a = axes[r][c]
                a.imshow(pair_image(data[m]["crops_p"], data[m]["crops_g"], i, j))
                a.set_title(f"{m}  sim {s:.2f}", fontsize=8)
                a.axis("off")
        fig.suptitle(title, fontsize=10)
        fig.tight_layout()
        fig.savefig(d / fname, dpi=150)
        plt.close(fig)

    def top_impostors(x):
        S = np.where(eye, -9, x["S"])
        flat = np.argpartition(S.ravel(), -K)[-K:]
        flat = flat[np.argsort(-S.ravel()[flat])]
        return [(f // n, f % n, S.ravel()[f]) for f in flat]

    def worst_genuine(x):
        diag = np.diag(x["S"])
        return [(i, i, diag[i]) for i in np.argsort(diag)[:K]]

    grid("false_matches.png", top_impostors, "Highest-scoring DIFFERENT-person pairs (false matches), left = probe, right = gallery")
    grid("false_rejects.png", worst_genuine, "Lowest-scoring SAME-person pairs (false rejects), left = probe, right = gallery")
    # restoration-created matches: impostor pairs whose similarity rises the most when the faces are restored
    for m in [x for x in ["gfpgan", "cf_w1"] if x in data and "none" in data]:
        delta = np.where(eye, -9, data[m]["S"] - data["none"]["S"])
        flat = np.argpartition(delta.ravel(), -K)[-K:]
        flat = flat[np.argsort(-delta.ravel()[flat])]
        fig, axes = plt.subplots(2, K, figsize=(2.6 * K, 4.2), squeeze=False)
        for c, f in enumerate(flat):
            i, j = f // n, f % n
            for r, mm in enumerate(["none", m]):
                axes[r][c].imshow(pair_image(data[mm]["crops_p"], data[mm]["crops_g"], i, j))
                axes[r][c].set_title(f"{mm}  sim {data[mm]['S'][i, j]:.2f}", fontsize=8)
                axes[r][c].axis("off")
        fig.suptitle(f"Different-person pairs whose similarity rises most after restoration with {m}", fontsize=10)
        fig.tight_layout()
        fig.savefig(d / f"restoration_created_matches_{m}.png", dpi=150)
        plt.close(fig)


def main(n_ids, methods, stride):
    ids, pf, gf = load_subset(n_ids)
    n = len(ids)
    cdir = C.CACHE / f"phase4_n{n}"
    cdir.mkdir(parents=True, exist_ok=True)
    d = C.OUT / f"phase4{P3.TAG}"
    d.mkdir(parents=True, exist_ok=True)
    print(f"TinyFace subset: {n} identities -> {n} genuine, {n * (n - 1)} impostor pairs", flush=True)
    rn = Runner()
    have_student = rn.load_student()
    methods = [m for m in methods if m != "student" or have_student]
    if "student" not in methods:
        print("no student weights found: student skipped")
    for m in methods:
        run_method(rn, m, pf + gf, n, cdir)
    thr = {"arcface": lfw_thresholds("arcface", stride), "student": lfw_thresholds("student", stride)}
    print("LFW clean thresholds:", thr, flush=True)
    rows, data = [], {}
    for m in methods:
        z = np.load(cdir / cache_name(m))
        e = z["emb"].astype(np.float32)
        S = e[:n] @ e[n:].T                       # (probe i, gallery j)
        data[m] = {"crops_p": z["crops"][:n], "crops_g": z["crops"][n:], "S": S}
        row = {"method": m, **metrics(S, thr["student" if m == "student" else "arcface"])}
        rows.append(row)
        print(f"  {m:10s} rank-1 {100 * row['rank1']:5.1f}%  AUC {row['auc']:.4f}  TAR@1e-3(own) {100 * row['tar_own@0.001']:5.1f}%  "
              + (f"TAR/FMR@LFW-thr {100 * row['tar_fixed@0.001']:5.1f}% / {row['fmr_fixed@0.001']:.2e}" if "tar_fixed@0.001" in row else ""),
              flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "method", k))
    with open(d / "phase4_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    g = lambda r, k, pct=True: ("n/a" if k not in r else (f"{100 * r[k]:.1f}%" if pct else f"{r[k]:.2e}"))
    lines = ["| Method | Rank-1 | AUC | TAR@1e-3 (own thr) | TAR@1e-4 (own thr) | TAR (LFW-clean thr 1e-3) | FMR (LFW-clean thr 1e-3) | FMR (LFW-clean thr 1e-4) |",
             "|" + "---|" * 8]
    for r in rows:
        lines.append(f"| {r['method']} | {g(r, 'rank1')} | {r['auc']:.4f} | {g(r, 'tar_own@0.001')} | {g(r, 'tar_own@0.0001')} | "
                     f"{g(r, 'tar_fixed@0.001')} | {g(r, 'fmr_fixed@0.001', False)} | {g(r, 'fmr_fixed@0.0001', False)} |")
    note = (f"\nTinyFace, {n} identities (1 probe + 1 gallery photo each), {n * (n - 1)} impostor pairs. Every method is applied to both "
            f"sides. LFW-clean thresholds: ArcFace {thr['arcface']}, student {thr['student']}.")
    (d / "phase4_results.md").write_text("\n".join(lines) + note + "\n")
    print("\n" + "\n".join(lines) + note)
    failure_figures(data, n, d)
    print("saved results and figures in", d)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", type=int, default=1000)
    ap.add_argument("--tag", default="", help="student run name (same as phase3.py --tag)")
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--stride", type=int, default=4, help="stride of the LFW run that supplies the clean thresholds")
    a = ap.parse_args()
    P3.set_tag(a.tag)
    main(a.ids, a.methods, a.stride)
