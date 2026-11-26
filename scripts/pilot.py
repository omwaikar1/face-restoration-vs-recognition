"""Phase 0 pilot: does CodeFormer restoration keep a face's identity?

For 20 LFW people with at least two photos:
  - photo A (clean) is the enrolled "gallery" face
  - photo B is the probe; it is shrunk x8, then restored with CodeFormer at w = 0, 0.5, 1
Every probe version is embedded with ArcFace and compared (cosine similarity) to:
  - drift:    the clean version of the same photo B  (did restoration change who it is?)
  - genuine:  the clean gallery photo A of the same person
  - impostor: the most similar clean gallery photo of a *different* person
Outputs go to results/pilot/.

Run from FinalProject/:  .venv/bin/python scripts/pilot.py
"""
import csv
import random
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import onnxruntime as ort
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "CodeFormer"))
from basicsr.archs.codeformer_arch import CodeFormer  # noqa: E402
from facelib.utils.face_restoration_helper import FaceRestoreHelper  # noqa: E402

N_PEOPLE = 20
SCALE = 8
WEIGHTS = [0.0, 0.5, 1.0]
SEED = 0
OUT = ROOT / "results" / "pilot"

# 5 landmarks (eyes, nose, mouth corners) of a 512x512 FFHQ-aligned face (CodeFormer's input layout)
FFHQ_512 = np.array([[192.98138, 239.94708], [318.90277, 240.1936], [256.63416, 314.01935],
                     [201.26117, 371.41043], [313.08905, 371.15118]], dtype=np.float32)
# the same 5 landmarks in ArcFace's 112x112 input layout (insightface arcface_dst)
ARCFACE_112 = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


def pick_people(lfw_dir):
    people = sorted(p for p in lfw_dir.iterdir() if p.is_dir() and len(list(p.glob("*.jpg"))) >= 2)
    random.Random(SEED).shuffle(people)
    return people[:N_PEOPLE]


def align_512(helper, img_path):
    """Detect the face in a clean LFW photo and warp it to the 512x512 FFHQ layout."""
    helper.clean_all()
    helper.read_image(cv2.imread(str(img_path)))
    helper.get_face_landmarks_5(only_center_face=True, resize=640, eye_dist_threshold=5)
    helper.align_warp_face()
    return helper.cropped_faces[0]


def degrade(face_512):
    """Shrink x8 (512 -> 64 px) and blow back up with bicubic, like a far-away camera face."""
    small = cv2.resize(face_512, (512 // SCALE, 512 // SCALE), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (512, 512), interpolation=cv2.INTER_CUBIC)


@torch.no_grad()
def restore(net, face_512, w, device):
    # BGR uint8 -> RGB float in [-1, 1], NCHW
    t = torch.from_numpy(face_512[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255)
    t = ((t - 0.5) / 0.5).unsqueeze(0).to(device)
    out = net(t, w=w, adain=True)[0].squeeze(0).clamp(-1, 1)
    out = ((out + 1) / 2 * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    return out[:, :, ::-1].copy()


class ArcFace:
    def __init__(self, onnx_path):
        self.sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        # every face is already in the FFHQ layout, so one fixed warp takes it to ArcFace's layout
        self.M = cv2.estimateAffinePartial2D(FFHQ_512, ARCFACE_112, method=cv2.LMEDS)[0]

    def embed(self, face_512):
        face = cv2.warpAffine(face_512, self.M, (112, 112))
        blob = cv2.dnn.blobFromImage(face, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        e = self.sess.run(None, {self.input_name: blob})[0][0]
        return e / np.linalg.norm(e)


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)

    helper = FaceRestoreHelper(1, face_size=512, det_model="retinaface_resnet50", device=device)
    net = CodeFormer(dim_embd=512, codebook_size=1024, n_head=8, n_layers=9,
                     connect_list=["32", "64", "128", "256"]).to(device)
    ckpt = torch.load(ROOT / "weights" / "codeformer.pth", map_location="cpu", weights_only=True)
    net.load_state_dict(ckpt["params_ema"])
    net.eval()
    arcface = ArcFace(next((ROOT / "weights").rglob("w600k_r50.onnx")))

    people = pick_people(ROOT / "data" / "lfw")
    variants = ["clean", f"bicubic x{SCALE}"] + [f"CodeFormer w={w}" for w in WEIGHTS]

    gallery, probes = [], []  # gallery[i]: embedding of person i photo A; probes[i]: {variant: (image, embedding)}
    for i, person in enumerate(people):
        photo_a, photo_b = sorted(person.glob("*.jpg"))[:2]
        gallery.append(arcface.embed(align_512(helper, photo_a)))
        clean_b = align_512(helper, photo_b)
        low_b = degrade(clean_b)
        imgs = [clean_b, low_b] + [restore(net, low_b, w, device) for w in WEIGHTS]
        probes.append({v: (im, arcface.embed(im)) for v, im in zip(variants, imgs)})
        print(f"{i + 1}/{len(people)} {person.name}")
    gallery = np.stack(gallery)

    rows = []
    for i, person in enumerate(people):
        clean_emb = probes[i]["clean"][1]
        for v in variants:
            e = probes[i][v][1]
            sims = gallery @ e
            impostor = np.delete(sims, i).max()
            rows.append({"person": person.name, "variant": v,
                         "drift": float(e @ clean_emb), "genuine": float(sims[i]),
                         "impostor_max": float(impostor), "rank1_correct": bool(sims[i] > impostor)})
    with open(OUT / "pilot_scores.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    for v in variants:
        r = [x for x in rows if x["variant"] == v]
        summary.append([v,
                        f"{np.mean([x['drift'] for x in r]):.2f} ± {np.std([x['drift'] for x in r]):.2f}",
                        f"{np.mean([x['genuine'] for x in r]):.2f}",
                        f"{np.mean([x['impostor_max'] for x in r]):.2f}",
                        f"{sum(x['rank1_correct'] for x in r)}/{len(r)}"])
    header = ["Probe", "Drift (vs own clean)", "Genuine", "Top impostor", "Rank-1 correct"]
    print("\n" + " | ".join(header))
    for s in summary:
        print(" | ".join(s))

    # figure: 2 example people x 5 variants, drift score under each face, summary table below
    show = range(2)
    fig = plt.figure(figsize=(10, 6))
    grid = fig.add_gridspec(len(show) + 1, len(variants), height_ratios=[1] * len(show) + [0.9])
    for r, i in enumerate(show):
        for c, v in enumerate(variants):
            ax = fig.add_subplot(grid[r, c])
            im, e = probes[i][v]
            ax.imshow(im[:, :, ::-1])
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(v, fontsize=10)
            ax.set_xlabel(f"drift {e @ probes[i]['clean'][1]:.2f}", fontsize=9)
    ax = fig.add_subplot(grid[-1, :])
    ax.axis("off")
    table = ax.table(cellText=summary, colLabels=header, loc="center", cellLoc="center")
    table.scale(1, 1.4)
    fig.suptitle(f"Pilot: ArcFace cosine similarity after x{SCALE} downscale and CodeFormer "
                 f"({len(people)} LFW identities)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "pilot_figure.png", dpi=200)
    print(f"\nsaved {OUT / 'pilot_figure.png'} and {OUT / 'pilot_scores.csv'}")


if __name__ == "__main__":
    main()
