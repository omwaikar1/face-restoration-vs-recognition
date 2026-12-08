"""Shared code for Phase 1+: paths, LFW pairs, face alignment, degradation, ArcFace.

Paths come from environment variables so the same code runs on any GPU machine:
  FR_DATA     where LFW is stored          (default: <repo>/data, the instance's local disk is fine)
  FR_WEIGHTS  where model weights are      (default: <repo>/weights, point it at Drive to cache)
  FR_OUT      where figures/tables go      (default: <repo>/results, point it at Drive)
  FR_CACHE    where the landmark cache goes (default: <repo>/results/cache, point it at Drive)
"""
import json
import os
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("FR_DATA", ROOT / "data"))
WEIGHTS = Path(os.environ.get("FR_WEIGHTS", ROOT / "weights"))
OUT = Path(os.environ.get("FR_OUT", ROOT / "results"))
CACHE = Path(os.environ.get("FR_CACHE", ROOT / "results" / "cache"))

LFW_URL = "https://ndownloader.figshare.com/files/5976018"        # lfw.tgz, 173 MB
PAIRS_URL = "https://ndownloader.figshare.com/files/5976006"      # pairs.txt, 6000 pairs
BUFFALO_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"

# 5 landmarks (eyes, nose, mouth corners) of a 512x512 FFHQ-aligned face (CodeFormer/GFPGAN input layout)
FFHQ_512 = np.array([[192.98138, 239.94708], [318.90277, 240.1936], [256.63416, 314.01935],
                     [201.26117, 371.41043], [313.08905, 371.15118]], dtype=np.float32)
# the same 5 landmarks in ArcFace's 112x112 input layout
ARCFACE_112 = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)

# degradation levels, in the order they appear in tables and figures
# LEVELS is the compute order (new levels are appended so cached scores and noise seeds stay valid);
# DISPLAY is the order used in tables and figures, mild to harsh.
LEVELS = ["clean", "x4", "x8", "x16", "blur", "noise", "jpeg", "combo", "x24", "x32", "blur8", "hard"]
DISPLAY = ["clean", "x4", "x8", "x16", "x24", "x32", "blur", "blur8", "noise", "jpeg", "combo", "hard"]
LEVEL_DESC = {
    "clean": "original photo",
    "x4": "downscale x4 (512->128), bicubic back up",
    "x8": "downscale x8 (512->64), bicubic back up",
    "x16": "downscale x16 (512->32), bicubic back up",
    "blur": "Gaussian blur, sigma 4",
    "noise": "Gaussian noise, sigma 25 (of 255)",
    "jpeg": "JPEG quality 10",
    "combo": "blur, down x4, noise, JPEG 30 (mix)",
    "x24": "downscale x24 (512->21), bicubic back up",
    "x32": "downscale x32 (512->16), bicubic back up",
    "blur8": "Gaussian blur, sigma 8",
    "hard": "blur, down x8, noise, JPEG 20 (harsh mix)",
}


# ---------------------------------------------------------------- download

def _download(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    print(f"downloading {url} -> {dest}")
    urllib.request.urlretrieve(url, dest)
    return dest


def ensure_lfw():
    """Download LFW images and the official pairs list into FR_DATA. Returns (lfw_dir, pairs_file)."""
    lfw_dir, pairs = DATA / "lfw", DATA / "pairs.txt"
    _download(PAIRS_URL, pairs)
    if not lfw_dir.is_dir() or not any(lfw_dir.iterdir()):
        tgz = _download(LFW_URL, DATA / "lfw.tgz")
        print("extracting lfw.tgz ...")
        with tarfile.open(tgz) as t:
            t.extractall(DATA)
    return lfw_dir, pairs


def ensure_arcface():
    """Return the path of ArcFace (insightface buffalo_l w600k_r50.onnx), downloading it if missing."""
    hits = list(WEIGHTS.rglob("w600k_r50.onnx")) if WEIGHTS.exists() else []
    if hits:
        return hits[0]
    z = _download(BUFFALO_URL, WEIGHTS / "buffalo_l.zip")
    with zipfile.ZipFile(z) as zf:
        zf.extract("w600k_r50.onnx", WEIGHTS / "buffalo_l")
    return WEIGHTS / "buffalo_l" / "w600k_r50.onnx"


# ---------------------------------------------------------------- LFW pairs

def read_pairs(pairs_file, lfw_dir):
    """Parse the official 10-fold pairs.txt.

    Returns (img1, img2, same, fold): lists of image paths (relative to lfw_dir), a bool array
    (True = same person) and a fold id 0..9 per pair. Each fold has 300 same + 300 different pairs.
    """
    lines = Path(pairs_file).read_text().split("\n")
    n_folds, per = (int(x) for x in lines[0].split())
    rows = [l.split() for l in lines[1:] if l.strip()]
    img1, img2, same, fold = [], [], [], []
    for k, row in enumerate(rows):
        if len(row) == 3:
            name, a, b = row
            p1 = f"{name}/{name}_{int(a):04d}.jpg"
            p2 = f"{name}/{name}_{int(b):04d}.jpg"
            is_same = True
        else:
            n1, a, n2, b = row
            p1 = f"{n1}/{n1}_{int(a):04d}.jpg"
            p2 = f"{n2}/{n2}_{int(b):04d}.jpg"
            is_same = False
        img1.append(p1)
        img2.append(p2)
        same.append(is_same)
        fold.append(k // (2 * per))
    assert n_folds == 10 and max(fold) == n_folds - 1
    return img1, img2, np.array(same), np.array(fold)


# ---------------------------------------------------------------- alignment

def detect_landmarks(rel_paths, lfw_dir, device="cuda"):
    """5-point landmarks (in the original 250x250 image) for each path, cached in FR_CACHE/landmarks.json.

    Faces the detector misses get the median landmarks of all detected faces (LFW is roughly centred).
    """
    cache_file = CACHE / "landmarks.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    todo = [p for p in dict.fromkeys(rel_paths) if p not in cache]
    if todo:
        try:
            from facexlib.utils.face_restoration_helper import FaceRestoreHelper
        except ImportError:  # no facexlib: use CodeFormer's bundled copy (same code), as the pilot did
            import sys
            sys.path.insert(0, str(ROOT / "third_party" / "CodeFormer"))
            from facelib.utils.face_restoration_helper import FaceRestoreHelper
        helper = FaceRestoreHelper(1, face_size=512, det_model="retinaface_resnet50", device=device)
        for i, rel in enumerate(todo):
            img = cv2.imread(str(Path(lfw_dir) / rel))
            helper.clean_all()
            helper.read_image(img)  # facexlib upscales images smaller than 512 px, so rescale back below
            n = helper.get_face_landmarks_5(only_center_face=True, resize=640, eye_dist_threshold=5)
            if n and helper.all_landmarks_5:
                f = helper.input_img.shape[0] / img.shape[0]
                cache[rel] = (np.asarray(helper.all_landmarks_5[0]) / f).tolist()
            else:
                cache[rel] = None
            if (i + 1) % 500 == 0 or i + 1 == len(todo):
                print(f"  landmarks {i + 1}/{len(todo)}")
                CACHE.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps(cache))
    found = np.array([v for v in cache.values() if v is not None], dtype=np.float32)
    fallback = np.median(found, axis=0)
    missed = sum(cache[p] is None for p in set(rel_paths))
    if missed:
        print(f"detector missed {missed} faces; using median landmarks for them")
    return {p: (np.array(cache[p], dtype=np.float32) if cache[p] is not None else fallback) for p in set(rel_paths)}


def align_512(img_bgr, landmarks):
    """Warp an LFW photo to the 512x512 FFHQ layout (the layout CodeFormer/GFPGAN expect)."""
    M = cv2.estimateAffinePartial2D(landmarks, FFHQ_512, method=cv2.LMEDS)[0]
    return cv2.warpAffine(img_bgr, M, (512, 512), borderMode=cv2.BORDER_CONSTANT, borderValue=(135, 133, 132))


# ---------------------------------------------------------------- degradation

def _down_up(face, s):
    small = cv2.resize(face, (512 // s, 512 // s), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (512, 512), interpolation=cv2.INTER_CUBIC)


def _noise(face, sigma, rng):
    noisy = face.astype(np.float32) + rng.normal(0, sigma, face.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def _jpeg(face, quality):
    ok, buf = cv2.imencode(".jpg", face, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def degrade(face_512, level, rng):
    """Degrade an aligned 512x512 BGR face. Output is always 512x512 so every later stage sees the same size."""
    if level == "clean":
        return face_512
    if level in ("x4", "x8", "x16", "x24", "x32"):
        return _down_up(face_512, int(level[1:]))
    if level == "blur":
        return cv2.GaussianBlur(face_512, (0, 0), 4)
    if level == "noise":
        return _noise(face_512, 25, rng)
    if level == "jpeg":
        return _jpeg(face_512, 10)
    if level == "combo":
        f = cv2.GaussianBlur(face_512, (0, 0), 2)
        f = cv2.resize(f, (128, 128), interpolation=cv2.INTER_AREA)
        f = _jpeg(_noise(f, 6, rng), 30)
        return cv2.resize(f, (512, 512), interpolation=cv2.INTER_CUBIC)
    if level == "blur8":
        return cv2.GaussianBlur(face_512, (0, 0), 8)
    if level == "hard":
        f = cv2.GaussianBlur(face_512, (0, 0), 3)
        f = cv2.resize(f, (64, 64), interpolation=cv2.INTER_AREA)
        f = _jpeg(_noise(f, 10, rng), 20)
        return cv2.resize(f, (512, 512), interpolation=cv2.INTER_CUBIC)
    raise ValueError(level)


# ---------------------------------------------------------------- ArcFace

class ArcFace:
    """ArcFace (ResNet-50, trained on WebFace600K) through onnxruntime. Takes aligned 512x512 BGR faces."""

    def __init__(self, onnx_path):
        import onnxruntime as ort
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()  # reuse the CUDA/cuDNN libraries that PyTorch already ships
        self.sess = ort.InferenceSession(str(onnx_path),
                                         providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        print("ArcFace providers in use:", self.sess.get_providers())
        # onnxruntime falls back to the CPU silently when the CUDA libraries do not load, so fail loudly instead
        if "CUDAExecutionProvider" not in self.sess.get_providers() and not os.environ.get("FR_ALLOW_CPU"):
            raise RuntimeError("ArcFace is running on the CPU: install an onnxruntime-gpu build that matches "
                               "the CUDA version of PyTorch (set FR_ALLOW_CPU=1 to allow the CPU)")
        self.input_name = self.sess.get_inputs()[0].name
        self.M = cv2.estimateAffinePartial2D(FFHQ_512, ARCFACE_112, method=cv2.LMEDS)[0]

    def embed(self, faces_512, batch=64):
        """faces_512: list of 512x512 BGR uint8 faces -> (N, 512) L2-normalised embeddings."""
        out = []
        for i in range(0, len(faces_512), batch):
            chunk = [cv2.warpAffine(f, self.M, (112, 112)) for f in faces_512[i:i + batch]]
            blob = cv2.dnn.blobFromImages(chunk, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
            e = self.sess.run(None, {self.input_name: blob})[0]
            out.append(e / np.linalg.norm(e, axis=1, keepdims=True))
        return np.concatenate(out)
