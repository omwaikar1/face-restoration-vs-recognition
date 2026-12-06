"""Phase 1: does degradation break ArcFace? (run in Colab)

Stages (python scripts/phase1.py <stage>):
  data   Step 2  download LFW + official pairs, print the number of pairs (check: 6000)
  grid   Step 3  save one face at every degradation level
  eval   Step 4+5 ArcFace verification on clean and degraded probes -> table + ROC curve
  all    run the three stages in order

Protocol: the first photo of each pair is the enrolled gallery face and stays clean; the second photo
is the "camera frame" and is degraded. Pairs are the official LFW 10-fold list (3000 same, 3000 different).
"""
import argparse
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import common as C

OUT = C.OUT / "phase1"
CHUNK = 250  # pairs processed at a time, keeps memory small


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- Step 2

def stage_data():
    lfw, pairs = C.ensure_lfw()
    img1, img2, same, fold = C.read_pairs(pairs, lfw)
    missing = [p for p in img1 + img2 if not (lfw / p).exists()]
    print(f"pairs: {len(img1)}  (same {same.sum()}, different {(~same).sum()}, folds {fold.max() + 1})")
    print(f"unique images: {len(set(img1 + img2))}, missing files: {len(missing)}")
    assert len(img1) == 6000 and not missing, "Step 2 check failed"
    print("Step 2 check passed: 6000 pairs.")


# ---------------------------------------------------------------- Step 3

def stage_grid():
    lfw, pairs = C.ensure_lfw()
    img1, img2, same, _ = C.read_pairs(pairs, lfw)
    rel = img2[0]
    lm = C.detect_landmarks([rel], lfw, device())[rel]
    face = C.align_512(cv2.imread(str(lfw / rel)), lm)
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.6))
    for ax, lv in zip(axes.ravel(), C.LEVELS):
        ax.imshow(C.degrade(face, lv, np.random.default_rng(0))[:, :, ::-1])
        ax.set_title(lv, fontsize=12)
        ax.set_xlabel(C.LEVEL_DESC[lv], fontsize=7.5)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"Degradation levels on one aligned face ({rel})", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "degradation_grid.png", dpi=170)
    print("Step 3 check: saved", OUT / "degradation_grid.png")


# ---------------------------------------------------------------- Step 4 + 5

def compute_scores():
    """Cosine similarity of every pair at every level. Cached, so reruns are instant."""
    cache_file = C.CACHE / "phase1_scores.npz"
    lfw, pairs = C.ensure_lfw()
    img1, img2, same, fold = C.read_pairs(pairs, lfw)
    if cache_file.exists():
        z = np.load(cache_file)
        if all(lv in z for lv in C.LEVELS):
            print("loaded cached scores", cache_file)
            return {lv: z[lv] for lv in C.LEVELS}, same, fold

    lms = C.detect_landmarks(img1 + img2, lfw, device())
    arc = C.ArcFace(C.ensure_arcface())
    n = len(img1)
    sims = {lv: np.zeros(n, dtype=np.float32) for lv in C.LEVELS}
    for s in range(0, n, CHUNK):
        idx = range(s, min(n, s + CHUNK))
        f1 = [C.align_512(cv2.imread(str(lfw / img1[i])), lms[img1[i]]) for i in idx]
        f2 = [C.align_512(cv2.imread(str(lfw / img2[i])), lms[img2[i]]) for i in idx]
        e1 = arc.embed(f1)
        for k, lv in enumerate(C.LEVELS):
            probes = [C.degrade(f, lv, np.random.default_rng([i, k])) for i, f in zip(idx, f2)]
            sims[lv][s:s + len(f1)] = (e1 * arc.embed(probes)).sum(1)
        print(f"  embedded pairs {idx[-1] + 1}/{n}")
    C.CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(cache_file, **sims)
    return sims, same, fold


def fold_accuracy(sim, same, fold):
    """Official LFW protocol: pick the best threshold on 9 folds, test it on the 10th, average."""
    accs = []
    for k in range(10):
        tr, te = fold != k, fold == k
        order = np.argsort(sim[tr])
        s, y = sim[tr][order], same[tr][order]
        # threshold between s[i-1] and s[i]: pairs below are called "different", the rest "same"
        correct = np.concatenate([[y.sum()], y.sum() - np.cumsum(y) + np.cumsum(~y)])
        i = int(np.argmax(correct))
        thr = -1.0 if i == 0 else (s[i - 1] + s[min(i, len(s) - 1)]) / 2
        accs.append(((sim[te] >= thr) == same[te]).mean())
    return float(np.mean(accs)), float(np.std(accs))


def tar_at_far(sim, same, far):
    """True-accept rate when at most `far` of the different-person pairs are accepted."""
    imp = np.sort(sim[~same])[::-1]
    k = int(np.floor(far * len(imp)))          # impostors we are allowed to accept
    thr = imp[k] if k < len(imp) else imp[-1]  # accept only if strictly above the (k+1)-th highest impostor
    return float((sim[same] > thr).mean())


def stage_eval():
    sims, same, fold = compute_scores()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for lv in C.LEVELS:
        s = sims[lv]
        acc, sd = fold_accuracy(s, same, fold)
        rows.append({"level": lv, "accuracy": acc, "acc_std": sd, "auc": roc_auc_score(same, s),
                     "tar@far1e-2": tar_at_far(s, same, 1e-2), "tar@far1e-3": tar_at_far(s, same, 1e-3),
                     "genuine_mean": float(s[same].mean()), "impostor_mean": float(s[~same].mean())})

    head = "| Level | Accuracy (10-fold) | AUC | TAR@FAR 1e-2 | TAR@FAR 1e-3 | Mean genuine | Mean impostor |"
    lines = [head, "|" + "---|" * 7]
    for r in rows:
        lines.append(f"| {r['level']} | {100 * r['accuracy']:.2f} ± {100 * r['acc_std']:.2f}% | {r['auc']:.4f} | "
                     f"{100 * r['tar@far1e-2']:.1f}% | {100 * r['tar@far1e-3']:.1f}% | "
                     f"{r['genuine_mean']:.3f} | {r['impostor_mean']:.3f} |")
    table = "\n".join(lines)
    note = ("\nFAR 1e-3 uses 3 of the 3000 different-person pairs, so it is noisy; "
            "FAR 1e-4 needs extra impostor pairs (later phase).")
    (OUT / "results_table.md").write_text(table + note + "\n")
    import csv
    with open(OUT / "results_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("\n" + table + note)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    for lv in C.LEVELS:
        fpr, tpr, _ = roc_curve(same, sims[lv])
        ax1.plot(np.maximum(fpr, 1e-4), tpr, label=lv)
    ax1.set_xscale("log")
    ax1.set_xlim(3e-4, 1)
    ax1.set_xlabel("False-accept rate (log scale)")
    ax1.set_ylabel("True-accept rate")
    ax1.set_title("ArcFace on LFW: clean gallery vs degraded probe")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    acc = [100 * r["accuracy"] for r in rows]
    ax2.bar(C.LEVELS, acc, color=["tab:green"] + ["tab:red"] * (len(acc) - 1))
    ax2.set_ylim(min(acc) - 5, 100)
    ax2.set_ylabel("Verification accuracy (%)")
    ax2.set_title("Accuracy by degradation level")
    for x, a in enumerate(acc):
        ax2.text(x, a + 0.3, f"{a:.1f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "roc_and_accuracy.png", dpi=170)
    print("saved", OUT / "roc_and_accuracy.png")

    clean = rows[0]["accuracy"]
    print(f"\nStep 4 check (clean accuracy ~99%): {100 * clean:.2f}% -> {'PASS' if clean >= 0.985 else 'CHECK ALIGNMENT'}")
    worst = min(rows, key=lambda r: r["accuracy"])
    print(f"Step 5 check (accuracy falls with degradation): worst level {worst['level']} at {100 * worst['accuracy']:.2f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["data", "grid", "eval", "all"])
    stage = ap.parse_args().stage
    if stage in ("data", "all"):
        stage_data()
    if stage in ("grid", "all"):
        stage_grid()
    if stage in ("eval", "all"):
        stage_eval()
