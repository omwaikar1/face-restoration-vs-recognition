"""The restorers compared in Phase 2: classical filters, GFPGAN v1.4 and CodeFormer.

Every function takes aligned 512x512 BGR uint8 faces (the layout from common.align_512) and returns
faces of the same kind, so the output can go straight into ArcFace.

CodeFormer's repo is cloned into FR_THIRD_PARTY (default <repo>/third_party). GFPGAN's network code is
two small files downloaded next to it: we avoid `pip install gfpgan` because it pulls a basicsr version
that breaks on current torchvision.
"""
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch

import common as C

THIRD_PARTY = Path(os.environ.get("FR_THIRD_PARTY", C.ROOT / "third_party"))
CF_DIR = THIRD_PARTY / "CodeFormer"
GF_DIR = THIRD_PARTY / "gfpgan_arch"
CF_URL = "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth"
GF_URL = "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth"
GF_RAW = "https://raw.githubusercontent.com/TencentARC/GFPGAN/master/gfpgan/archs/"


# ---------------------------------------------------------------- setup

def ensure_codeformer():
    """Clone CodeFormer (code only), download its weights, put it on sys.path. Returns the weights path."""
    if not (CF_DIR / "basicsr").is_dir():
        THIRD_PARTY.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/sczhou/CodeFormer.git", str(CF_DIR)],
                       check=True)
    version = CF_DIR / "basicsr" / "version.py"  # normally written by CodeFormer's setup.py, which we skip
    if not version.exists():
        version.write_text("__version__ = '1.3.2'\n__gitsha__ = 'unknown'\n")
    if str(CF_DIR) not in sys.path:
        sys.path.insert(0, str(CF_DIR))
    return C._download(CF_URL, C.WEIGHTS / "codeformer.pth")


def ensure_gfpgan():
    """Download GFPGAN v1.4 weights and its two architecture files. Returns the weights path."""
    ensure_codeformer()  # GFPGAN's architecture files use CodeFormer's bundled basicsr (registry, arch_util)
    GF_DIR.mkdir(parents=True, exist_ok=True)
    (GF_DIR / "__init__.py").touch()
    for name in ("gfpganv1_clean_arch.py", "stylegan2_clean_arch.py"):
        if not (GF_DIR / name).exists():
            urllib.request.urlretrieve(GF_RAW + name, GF_DIR / name)
        # current PyTorch hands these layers non-contiguous tensors, and .view() then crashes
        # ("view size is not compatible with input tensor's size and stride"); .reshape() is the safe equivalent
        src = (GF_DIR / name).read_text()
        if ".view(" in src:
            (GF_DIR / name).write_text(src.replace(".view(", ".reshape("))
    if str(THIRD_PARTY) not in sys.path:
        sys.path.insert(0, str(THIRD_PARTY))
    return C._download(GF_URL, C.WEIGHTS / "GFPGANv1.4.pth")


# ---------------------------------------------------------------- tensors <-> images

def _to_tensor(faces, device):
    """list of BGR uint8 (512,512,3) -> float tensor (N,3,512,512), RGB, range [-1, 1]."""
    arr = np.stack([f[:, :, ::-1] for f in faces]).astype(np.float32) / 255.0
    t = torch.from_numpy(arr).permute(0, 3, 1, 2)
    return ((t - 0.5) / 0.5).to(device)


def _to_faces(t):
    out = ((t.clamp(-1, 1) + 1) / 2 * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    return [np.ascontiguousarray(o[:, :, ::-1]) for o in out]


# ---------------------------------------------------------------- classical baseline

def classical(faces):
    """Median 3x3 (removes speckle) -> bilateral filter (smooths flat skin, keeps edges) -> unsharp mask.

    The input is already upscaled with bicubic interpolation, so 'bicubic' is the first step of this baseline.
    """
    out = []
    for f in faces:
        g = cv2.medianBlur(f, 3)
        g = cv2.bilateralFilter(g, d=7, sigmaColor=40, sigmaSpace=7)
        blur = cv2.GaussianBlur(g, (0, 0), 2)
        out.append(cv2.addWeighted(g, 1.8, blur, -0.8, 0))  # unsharp mask, amount 0.8
    return out


# ---------------------------------------------------------------- GFPGAN

class GFPGAN:
    def __init__(self, device="cuda"):
        ckpt = ensure_gfpgan()
        from gfpgan_arch.gfpganv1_clean_arch import GFPGANv1Clean
        self.device = device
        self.net = GFPGANv1Clean(out_size=512, num_style_feat=512, channel_multiplier=2, decoder_load_path=None,
                                 fix_decoder=False, num_mlp=8, input_is_latent=True, different_w=True,
                                 narrow=1, sft_half=True)
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        self.net.load_state_dict(state["params_ema"] if "params_ema" in state else state["params"], strict=True)
        self.net.eval().to(device)

    @torch.no_grad()
    def __call__(self, faces, batch=8):
        out = []
        for i in range(0, len(faces), batch):
            y = self.net(_to_tensor(faces[i:i + batch], self.device), return_rgb=False, weight=0.5)[0]
            out += _to_faces(y)
        return out


# ---------------------------------------------------------------- CodeFormer

class CodeFormerRestorer:
    def __init__(self, device="cuda"):
        ckpt = ensure_codeformer()
        from basicsr.archs.codeformer_arch import CodeFormer
        self.device = device
        self.net = CodeFormer(dim_embd=512, codebook_size=1024, n_head=8, n_layers=9,
                              connect_list=["32", "64", "128", "256"])
        self.net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True)["params_ema"])
        self.net.eval().to(device)

    @torch.no_grad()
    def __call__(self, faces, w, batch=8):
        """w = fidelity weight: 0 trusts the learned face prior (sharp, may change identity), 1 trusts the input."""
        out = []
        for i in range(0, len(faces), batch):
            y = self.net(_to_tensor(faces[i:i + batch], self.device), w=w, adain=True)[0]
            out += _to_faces(y)
        return out
