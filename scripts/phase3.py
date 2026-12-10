"""Phase 3: Approach B, a small student network distilled from ArcFace that reads degraded faces directly.

Stages (python scripts/phase3.py <stage>):
  prep   decode a CASIA-WebFace subset (already aligned 112x112) into one array, and cache the TEACHER
         (ArcFace) embedding of every clean face.
  train  teacher-student training: student(degraded face) is pulled towards teacher(clean face).
         The degradation is random and applied on the fly. Resumable (checkpoint after every epoch).
  eval   same LFW protocol and metrics as Phase 2, so the student can be compared with restore->ArcFace.

Data: CASIA-WebFace parquet shards from Hugging Face (SaffalPoosh/casia_web_face) in FR_DATA/casia/.
CASIA and LFW share no images, so LFW stays a clean test set.
"""
import argparse
import csv
import io
import time
from multiprocessing import Pool

import cv2
import numpy as np

import common as C

CASIA = C.DATA / "casia"
FACES, LABELS, TEACHER = CASIA / "faces112.npy", CASIA / "labels.npy", CASIA / "teacher_emb.npy"
TAG = ""     # --tag NAME makes every weight, cache and result name carry "_NAME", so runs never overwrite or reuse each other


def set_tag(tag):
    global TAG
    TAG = f"_{tag}" if tag else ""


def ckpt_path():
    return C.WEIGHTS / f"student_last{TAG}.pt"


def student_weights():
    return C.WEIGHTS / f"student{TAG}.pt"
PER_ID = 24          # images kept per identity: ~230k faces, small enough to stay in the page cache
VAL_MOD = 50         # identities with label % 50 == 0 are held out to monitor training
EVAL_LEVELS = ["x16", "x32", "hard"]

# ---------------------------------------------------------------- degradation at 112 px
# The LFW test degradations are applied at 512 px and then warped to 112 px (scale 0.28), so e.g. "x16" at
# 512 px is a downscale of about 4.5 at 112 px. The ranges below are wide so that they cover all the test
# levels without copying them one by one. THE RANGES ARE A DESIGN CHOICE: they decide what the student can read.
P_CLEAN = 0.10                       # share of training faces left untouched
P_BLUR, BLUR_SIGMA = 0.4, (0.3, 2.0)
P_DOWN, DOWN_FACTOR = 0.8, (1.2, 12.0)       # log-uniform downscale factor at 112 px
P_NOISE, NOISE_SIGMA = 0.4, (2.0, 25.0)
P_JPEG, JPEG_Q = 0.4, (10, 80)

# Second training round ("hard"): fine-tune from the first student on a harsher mix. The test levels x24/x32 correspond to
# a ~7-9x downscale at 112 px, which sat in the thin upper tail of the first range (1.2-12), so shift weight upwards.
PRESETS = {
    "hard": dict(P_CLEAN=0.05, P_BLUR=0.4, BLUR_SIGMA=(0.3, 2.0), P_DOWN=0.9, DOWN_FACTOR=(1.5, 16.0),
                 P_NOISE=0.5, NOISE_SIGMA=(2.0, 25.0), P_JPEG=0.5, JPEG_Q=(10, 70)),
}


def set_preset(name):
    if name:
        globals().update(PRESETS[name])
        print("degradation preset:", name, PRESETS[name], flush=True)


def degrade112(img, rng):
    """Random degradation of a 112x112 BGR uint8 face: blur -> downscale -> noise -> JPEG -> back up."""
    if rng.random() < P_CLEAN:
        return img
    f = img
    if rng.random() < P_BLUR:
        f = cv2.GaussianBlur(f, (0, 0), rng.uniform(*BLUR_SIGMA))
    if rng.random() < P_DOWN:
        s = float(np.exp(rng.uniform(np.log(DOWN_FACTOR[0]), np.log(DOWN_FACTOR[1]))))
        n = max(8, int(round(112 / s)))
        f = cv2.resize(f, (n, n), interpolation=cv2.INTER_AREA)
    if rng.random() < P_NOISE:
        f = np.clip(f.astype(np.float32) + rng.normal(0, rng.uniform(*NOISE_SIGMA), f.shape), 0, 255).astype(np.uint8)
    if rng.random() < P_JPEG:
        f = cv2.imdecode(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(*JPEG_Q))])[1],
                         cv2.IMREAD_COLOR)
    if f.shape[0] != 112:
        f = cv2.resize(f, (112, 112), interpolation=cv2.INTER_CUBIC)
    return f


# ---------------------------------------------------------------- teacher (ArcFace on 112x112 faces)

def teacher_embed(arc, faces, batch=64):
    """faces: (N,112,112,3) BGR uint8 -> (N,512) L2-normalised ArcFace embeddings."""
    out = []
    for i in range(0, len(faces), batch):
        blob = cv2.dnn.blobFromImages(list(faces[i:i + batch]), 1 / 127.5, (112, 112), (127.5,) * 3, swapRB=True)
        e = arc.sess.run(None, {arc.input_name: blob})[0]
        out.append(e / np.linalg.norm(e, axis=1, keepdims=True))
    return np.concatenate(out).astype(np.float32)


# ---------------------------------------------------------------- student: MobileFaceNet-style network

def _cbr(cin, cout, k, s=1, p=0, groups=1, act=True):
    import torch.nn as nn
    layers = [nn.Conv2d(cin, cout, k, s, p, groups=groups, bias=False), nn.BatchNorm2d(cout)]
    if act:
        layers.append(nn.PReLU(cout))
    return nn.Sequential(*layers)


def make_student():
    """MobileFaceNet (Chen et al. 2018), ~1M parameters: 112x112 face -> 512-d embedding."""
    import torch.nn as nn

    class Block(nn.Module):
        def __init__(self, cin, cout, stride, t):
            super().__init__()
            self.res = stride == 1 and cin == cout
            self.body = nn.Sequential(_cbr(cin, cin * t, 1), _cbr(cin * t, cin * t, 3, stride, 1, groups=cin * t),
                                      _cbr(cin * t, cout, 1, act=False))

        def forward(self, x):
            return x + self.body(x) if self.res else self.body(x)

    layers = [_cbr(3, 64, 3, 2, 1), _cbr(64, 64, 3, 1, 1, groups=64)]
    cin = 64
    for t, c, n, s in [(2, 64, 5, 2), (4, 128, 1, 2), (2, 128, 6, 1), (4, 128, 1, 2), (2, 128, 2, 1)]:
        for i in range(n):
            layers.append(Block(cin, c, s if i == 0 else 1, t))
            cin = c
    layers += [_cbr(128, 512, 1), _cbr(512, 512, 7, 1, 0, groups=512, act=False),   # global depthwise conv
               nn.Flatten(), nn.Linear(512, 512), nn.BatchNorm1d(512)]
    return nn.Sequential(*layers)


def to_input(batch_u8):
    """(N,112,112,3) BGR uint8 tensor (on any device) -> normalised RGB float tensor, same as the teacher's blob."""
    x = batch_u8.flip(-1).permute(0, 3, 1, 2).float()
    return ((x - 127.5) / 127.5).contiguous(memory_format=__import__("torch").channels_last)


# ---------------------------------------------------------------- prep stage

def _decode_shard(args):
    """Decode the chosen rows of one parquet shard -> (uint8 BGR array, labels)."""
    import pyarrow.parquet as pq
    path, rows = args
    t = pq.read_table(path).take(rows)
    imgs = [cv2.imdecode(np.frombuffer(d["bytes"], np.uint8), cv2.IMREAD_COLOR) for d in t.column("image").to_pylist()]
    return np.stack(imgs), np.array(t.column("label").to_pylist(), np.int32)


def stage_prep():
    import pyarrow.parquet as pq
    if LABELS.exists():                           # labels.npy is written last, so the decode already finished
        print("faces already decoded, skipping to the teacher embeddings", flush=True)
        faces = np.load(FACES, mmap_mode="r")
        n = len(faces)
    else:
        shards = sorted(CASIA.glob("train-*.parquet"))
        assert shards, f"no parquet shards in {CASIA}"
        labs = [np.array(pq.read_table(p, columns=["label"]).column("label").to_pylist(), np.int32) for p in shards]
        rng = np.random.default_rng(0)
        chosen = []                                   # per shard: row indices to keep
        allab = np.concatenate(labs)
        keep = np.zeros(len(allab), bool)
        for lab in np.unique(allab):
            rows = np.flatnonzero(allab == lab)
            keep[rng.permutation(rows)[:PER_ID]] = True
        off = 0
        for lab in labs:
            chosen.append(np.flatnonzero(keep[off:off + len(lab)]))
            off += len(lab)
        n = int(keep.sum())
        print(f"{len(np.unique(allab))} identities, {len(allab)} images in {len(shards)} shards -> keeping {n}", flush=True)
        faces = np.lib.format.open_memmap(FACES, "w+", np.uint8, (n, 112, 112, 3))
        labels, pos = np.zeros(n, np.int32), 0
        with Pool(3) as pool:
            for k, (imgs, lab) in enumerate(pool.imap(_decode_shard, [(p, r) for p, r in zip(shards, chosen)])):
                faces[pos:pos + len(imgs)], labels[pos:pos + len(imgs)] = imgs, lab
                pos += len(imgs)
                print(f"  decoded shard {k + 1}/{len(shards)}", flush=True)
        faces.flush()
        np.save(LABELS, labels)
    arc = C.ArcFace(C.ensure_arcface())
    emb = np.zeros((n, 512), np.float32)
    for s in range(0, n, 20000):
        emb[s:s + 20000] = teacher_embed(arc, np.asarray(faces[s:s + 20000]))
        print(f"  teacher embeddings {min(s + 20000, n)}/{n}", flush=True)
    np.save(TEACHER, emb)
    print("prep done:", FACES, TEACHER)


# ---------------------------------------------------------------- train stage

class DegradedFaces:
    """Torch dataset: (degraded face uint8, teacher embedding of the CLEAN face). Degradation is random per read."""

    def __init__(self, idx, train):
        self.idx, self.train, self.faces = idx, train, None

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        import torch
        if self.faces is None:                    # open lazily so every worker gets its own memmap
            self.faces = np.load(FACES, mmap_mode="r")
            self.emb = np.load(TEACHER, mmap_mode="r")
        j = int(self.idx[i])
        seed = torch.initial_seed() % 2 ** 31 if self.train else 12345
        f = degrade112(np.array(self.faces[j]), np.random.default_rng([j, seed]))
        return torch.from_numpy(f), torch.from_numpy(np.array(self.emb[j]))


def stage_train(epochs, batch, lr, max_steps, max_minutes, init=None):
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    labels = np.load(LABELS)
    val_idx = np.flatnonzero(labels % VAL_MOD == 0)
    train_idx = np.flatnonzero(labels % VAL_MOD != 0)
    print(f"train {len(train_idx)} faces, validation {len(val_idx)} faces (identities held out)", flush=True)
    dl = DataLoader(DegradedFaces(train_idx, True), batch_size=batch, shuffle=True, drop_last=True,
                    num_workers=4, persistent_workers=True, prefetch_factor=4)
    vdl = DataLoader(DegradedFaces(val_idx[::4], False), batch_size=batch, num_workers=2)
    dev = "cuda"
    net = make_student().to(dev).to(memory_format=torch.channels_last)
    print("student parameters:", sum(p.numel() for p in net.parameters()))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    total = max_steps or epochs * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / 500) * 0.5 * (1 + np.cos(np.pi * min(1, s / total))))
    scaler, step, ep0 = torch.amp.GradScaler(), 0, 0
    CKPT = ckpt_path()
    if init and CKPT.exists() and not max_steps:
        print(f"WARNING: --init ignored: {CKPT.name} exists, so training resumes from it. "
              f"Use a new --tag (or remove the checkpoint) to start from {init}.", flush=True)
    if init and not CKPT.exists():
        net.load_state_dict(torch.load(init, map_location=dev, weights_only=True))
        print("initialised from", init, flush=True)
    if CKPT.exists() and not max_steps:
        ck = torch.load(CKPT, map_location=dev, weights_only=True)
        net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        step, ep0 = ck["step"], ck["epoch"]
        print(f"resumed from epoch {ep0}, step {step}")
    t0 = time.time()
    for ep in range(ep0, epochs):
        net.train()
        run, nb = 0.0, 0
        for x, t in dl:
            x, t = to_input(x.to(dev, non_blocking=True)), t.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                e = net(x)
            loss = (1 - (F.normalize(e.float(), dim=1) * t).sum(1)).mean()   # 1 - cosine to the teacher
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            run += loss.item(); nb += 1; step += 1
            if step % 100 == 0:
                print(f"  step {step}/{total} loss {run / nb:.4f} {step * batch / (time.time() - t0):.0f} img/s", flush=True)
            if (max_steps and step >= max_steps) or (max_minutes and time.time() - t0 > 60 * max_minutes):
                break
        net.eval()
        with torch.no_grad():
            vs = [(F.normalize(net(to_input(x.to(dev))).float(), dim=1) * t.to(dev)).sum(1).mean().item() for x, t in vdl]
        print(f"epoch {ep + 1}/{epochs}: train loss {run / max(nb, 1):.4f}, val cosine to teacher {np.mean(vs):.4f}, "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)
        if not max_steps:
            CKPT.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "step": step, "epoch": ep + 1}, CKPT)
            torch.save(net.state_dict(), student_weights())
        if (max_steps and step >= max_steps) or (max_minutes and time.time() - t0 > 60 * max_minutes):
            print("stopping early (step or time limit)")
            break


# ---------------------------------------------------------------- eval stage (same protocol as Phase 2)

def stage_eval(levels, stride, weights):
    import torch
    from sklearn.metrics import roc_auc_score
    import phase2 as P2
    ctx = P2.Context(stride)
    net = make_student().cuda().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(weights or student_weights(), map_location="cuda", weights_only=True))
    net.eval()
    cdir = C.CACHE / f"phase3_s{stride}{TAG}"
    cdir.mkdir(parents=True, exist_ok=True)

    def embed(faces512):
        crops = np.stack([cv2.warpAffine(f, ctx.arc.M, (112, 112)) for f in faces512])   # same crop ArcFace gets
        with torch.no_grad():
            e = net(to_input(torch.from_numpy(crops).cuda()))
        return torch.nn.functional.normalize(e.float(), dim=1).cpu().numpy()

    def run(level, which):                         # which: 1 = gallery photo, 2 = probe photo
        f = cdir / f"{level}__student{which}.npy"
        if f.exists():
            return np.load(f)
        k = C.LEVELS.index(level) if level != "clean" else -1
        out = []
        for s in range(0, len(ctx.idx), P2.CHUNK):
            ids = ctx.idx[s:s + P2.CHUNK]
            clean = [ctx.face((ctx.img1 if which == 1 else ctx.img2)[i]) for i in ids]
            probes = clean if level == "clean" else [C.degrade(c, level, np.random.default_rng([i, k]))
                                                     for i, c in zip(ids, clean)]
            out.append(embed(probes))
        np.save(f, np.concatenate(out))
        return np.load(f)

    same = ctx.same[ctx.idx]
    names = np.array([ctx.img1[i].split("/")[0] for i in ctx.idx])
    other = names[:, None] != names[None, :]
    gal = run("clean", 1)
    thr = {far: P2.kth_largest_threshold((gal @ run("clean", 2).T)[other], far) for far in P2.FARS}
    print("student clean thresholds:", thr, flush=True)
    rows = []
    for level in levels:
        s = gal @ run(level, 2).T
        gen, imp, diag = np.diag(s)[same], s[other], np.diag(s)
        row = {"level": level, "method": "student", "auc": roc_auc_score(same, diag)}
        for far in P2.FARS:
            tag = f"{far:g}"
            row[f"tar_own@{tag}"] = float((gen > P2.kth_largest_threshold(imp, far)).mean())
            row[f"tar_fixed@{tag}"] = float((gen > thr[far]).mean())
            row[f"fmr_fixed@{tag}"] = float((imp > thr[far]).mean())
        rows.append(row)
        print(f"  {level:5s} student  TARfix@1e-3 {100 * row['tar_fixed@0.001']:5.1f}%  FMRfix@1e-3 {row['fmr_fixed@0.001']:.2e}",
              flush=True)
    d = C.OUT / f"phase3{TAG}"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "phase3_student.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    compare(rows, levels, d)


def compare(student_rows, levels, d):
    """Append the student to the Phase 2 table (if it exists): no restoration, classical, GFPGAN, CodeFormer, student."""
    p2 = C.OUT / "phase2" / "phase2_results.csv"
    if not p2.exists():
        print("phase2_results.csv not found: wrote the student table only")
        return
    rows = [r for r in csv.DictReader(open(p2)) if r["level"] in levels] + \
           [{k: str(v) for k, v in r.items()} for r in student_rows]
    head = "| Level | Method | AUC | TAR@1e-3 (own thr) | TAR@1e-4 (own thr) | TAR (clean thr 1e-3) | FMR (clean thr 1e-3) | FMR (clean thr 1e-4) |"
    lines = [head, "|" + "---|" * 8]
    for lv in levels:
        for r in [r for r in rows if r["level"] == lv]:
            lines.append(f"| {r['level']} | {r['method']} | {float(r['auc']):.4f} | {100 * float(r['tar_own@0.001']):.1f}% | "
                         f"{100 * float(r['tar_own@0.0001']):.1f}% | {100 * float(r['tar_fixed@0.001']):.1f}% | "
                         f"{float(r['fmr_fixed@0.001']):.2e} | {float(r['fmr_fixed@0.0001']):.2e} |")
    (d / "approach_A_vs_B.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prep", "train", "eval"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--max-steps", type=int, default=0, help="smoke test: stop after N steps, no checkpoint")
    ap.add_argument("--max-minutes", type=float, default=0, help="stop training after this many minutes")
    ap.add_argument("--levels", nargs="+", default=EVAL_LEVELS)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--preset", default=None, choices=list(PRESETS), help="degradation preset for training")
    ap.add_argument("--tag", default="", help="name for this run: added to weight, cache and result names")
    ap.add_argument("--init", default=None, help="start training from these weights (fine-tune)")
    a = ap.parse_args()
    set_preset(a.preset)
    set_tag(a.tag)
    if a.stage == "prep":
        stage_prep()
    elif a.stage == "train":
        stage_train(a.epochs, a.batch, a.lr, a.max_steps, a.max_minutes, a.init)
    else:
        stage_eval(a.levels, a.stride, a.weights)
