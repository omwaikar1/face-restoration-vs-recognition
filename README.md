# Does Face Restoration Help Face Recognition?

**Restore-then-recognize vs. a distilled student, measured at strict false-match thresholds on LFW and real low-resolution faces (TinyFace).**

`PyTorch` · `ArcFace` · `CodeFormer` · `GFPGAN` · `knowledge distillation` · `LFW` · `TinyFace` · `AWS GPU`

Doorbell and CCTV faces are tiny, blurred and compressed. AI face restorers can make such a face look sharp, but they add detail that comes from what faces usually look like, not from the person in the photo. A restored face that looks convincing could make a wrong match feel more trustworthy, which is the opposite of what a security system needs. This project tests it: **does restoring a low-quality face before recognition help, or does it create false matches?**

Built for CS555 Visual Information (Fall 2026) as a solo project. Full write-up: [`report/report.pdf`](report/report.pdf).

![One face at clean, x16, x32 and a harsh mix of degradations](results/phase1/degradation_strip.png)

## Two approaches, same faces, same metrics

```mermaid
flowchart LR
    P[degraded probe face] --> R[restorer<br/>classical / GFPGAN / CodeFormer w=0..1]
    R --> A[ArcFace]
    P --> S[student network<br/>1.2M parameters]
    A --> C[cosine similarity<br/>to clean gallery face]
    S --> C
```

- **Approach A, restore then recognize.** A restorer (classical filters, GFPGAN v1.4, or CodeFormer with its fidelity weight `w` swept from 0 to 1) rebuilds the face, then a frozen ArcFace model embeds it.
- **Approach B, recognize directly.** A small MobileFaceNet-style student is trained to output ArcFace's embedding of the *clean* face when it is shown a *degraded* copy (knowledge distillation, loss `1 - cos(student(degraded), teacher(clean))`). Trained on a CASIA-WebFace subset (225,783 faces, 10,572 identities) with degradation applied on the fly. LFW is never used for training.

**Evaluation protocol.** Operating thresholds are fixed on *clean* LFW at a false-accept rate (FAR) of 1e-3 and 1e-4, then kept for degraded and restored faces. The 6,000 official LFW pairs hold only 3,000 different-person pairs, so every gallery face is also compared with all other people's probes (about 90,000 impostor pairs at stride 4). That makes FAR 1e-4 measurable. Real-world check: TinyFace, 1,000 identities, every method applied to both sides of each pair.

## Results

True-accept rate (TAR) at FAR 1e-3, LFW:

| Degradation | No restoration | GFPGAN | CodeFormer (w=1) | Student (B) |
|---|---|---|---|---|
| x16 downscale | **99.3%** | 93.2% | 97.2% | 87.7% |
| x32 downscale | **72.7%** | 21.7% | 35.9% | 54.5% |
| harsh mix (blur, x8, noise, JPEG) | **97.7%** | 83.7% | 88.7% | 78.3% |

TinyFace (real tiny faces):

| Method | Rank-1 | TAR at FAR 1e-3 (own threshold) | False-match rate at the clean-LFW threshold |
|---|---|---|---|
| no restoration | **43.0%** | **25.8%** | 16% |
| GFPGAN | 16.3% | 15.3% | 8% |
| CodeFormer (w=1) | 21.1% | 7.3% | **26%** |
| student | 28.1% | 25.0% | 53% |

### What the experiments show

1. **Restoration never beat plain ArcFace.** At x32 it cost up to 51 points of true-accept rate. A more faithful CodeFormer (larger `w`) always did better, so restoration helped least where it invented most.
2. **False matches did not rise on LFW** (every restorer stayed below the nominal 1e-3) because restoration lowers all similarities. **They did rise on real faces for CodeFormer**: 16% to 26% at the clean threshold.
3. **The failure grids show the mechanism.** Different people scoring 0.01 to 0.12 before restoration score 0.60 to 0.75 after CodeFormer, and a single restored probe acts as a hub that matches many wrong gallery faces.
4. **The student wins only at the heaviest degradation** (x32: 54.5% vs 35.9% for the best restorer) and about ties unrestored ArcFace on TinyFace at strict thresholds. The hypothesis that a directly trained recognizer beats restoration holds only there.
5. **A threshold fixed on clean LFW does not transfer to tiny real faces** (16% false matches even without restoration), so methods have to be compared at their own threshold for the same FAR.

![Different-person pairs before and after CodeFormer restoration](results/phase4/restoration_created_matches_cf_w1.png)

*Top row: different people, low similarity. Bottom row: the same pairs after CodeFormer (w=1), now scoring 0.60 to 0.75.*

![CodeFormer weight w against false-match rate](results/phase2/w_vs_fmr.png)

## Honest limits

LFW is easy and nearly saturated for ArcFace on clean photos. Results use every 4th LFW pair, the degradation is synthetic, TinyFace is small and unaligned, and one student architecture was trained in two rounds with no repeated seeds, so differences of a few points are not established. The student is probably limited by its size (1.2M parameters), so "Approach B loses" may partly mean "this student is small". The first student round is kept in `results/phase3_v1` and `results/phase4_v1`.

## What this project covers

- Face alignment (five landmarks to a 512x512 layout) and a controlled degradation pipeline (downscale, blur, noise, JPEG).
- Three kinds of restorer behind one interface, including CodeFormer's fidelity sweep.
- ArcFace embeddings with ONNX Runtime on GPU, and metrics at strict operating points (TAR at fixed FAR, false-match rate, AUC, rank-1, PSNR, SSIM, LPIPS).
- Knowledge distillation: teacher embeddings cached, on-the-fly degradation, fp16 training with a resumable checkpoint.
- Experiment engineering on a single T4: resumable stages, cached scores, tagged runs (`--tag`), overnight job chains that shut the instance down when finished.
- A two-column LaTeX report with tables and figures generated from the result files.

## Repository layout

```
scripts/
  common.py        paths, LFW download, alignment, degradation levels, ArcFace wrapper
  restorers.py     classical filters, GFPGAN v1.4, CodeFormer
  pilot.py         pilot: how far restoration moves a face from its identity
  phase1.py        ArcFace on degraded LFW (baseline), degradation figures
  phase2.py        Approach A: restore, then recognize; evaluation and figures
  phase3.py        Approach B: data prep, student training, LFW evaluation
  phase4.py        TinyFace test and failure-analysis grids
  run_overnight.sh, run_round2.sh   the two chains that produced the reported numbers
report/            report.tex, refs.bib, report.pdf
results/           result tables (csv, md) and figures
proposal/          the project proposal
notebooks/         phase 1 demo notebook
```

## Setup and reproduction

All runs used an AWS `g4dn.xlarge` (one NVIDIA T4, Ubuntu 22.04, PyTorch 2.7 image, Python 3.12). The scripts expect a GPU: ArcFace fails on purpose if `onnxruntime` falls back to the CPU.

```bash
pip install -r requirements.txt            # on top of PyTorch, numpy, scikit-image, scikit-learn, matplotlib
pip install opencv-python-headless
```

Data and weights are not in the repository. They go into `data/` and `weights/` (override with `FR_DATA`, `FR_WEIGHTS`):

- LFW and the ArcFace model (`buffalo_l`, file `w600k_r50.onnx`): downloaded by `scripts/common.py`.
- CodeFormer code and weights, GFPGAN v1.4 weights and network code: downloaded by `scripts/restorers.py`.
- CASIA-WebFace (aligned 112x112 parquet shards, Hugging Face `SaffalPoosh/casia_web_face`): put the shards in `data/casia/`.
- TinyFace Testing_Set: unzip so that `data/tinyface/tinyface/Testing_Set/` exists.

```bash
python scripts/phase1.py all                                   # baseline on degraded LFW, degradation figures
python scripts/phase2.py all --levels x16 x32 hard --stride 4  # Approach A
python scripts/phase3.py prep                                  # decode CASIA, cache teacher embeddings
python scripts/phase3.py train --epochs 40 --batch 256         # student, round 1
cp weights/student.pt weights/student_v1.pt
python scripts/phase3.py train --epochs 40 --batch 256 --lr 1e-3 --preset hard \
       --init weights/student_v1.pt --tag r2                   # student, round 2 (harsher degradation mix)
python scripts/phase3.py eval --stride 4 --levels x16 x32 hard --tag r2
python scripts/phase4.py --ids 1000 --tag r2                   # TinyFace and failure grids
cd report && latexmk -pdf report.tex                           # build the report
```

`--tag NAME` adds `_NAME` to weights, cache and result names, so two runs never overwrite or reuse each other. The two shell scripts are the exact untagged chains behind the reported numbers; round 1 was moved aside to `*_v1` by hand before round 2.

## References

CodeFormer (Zhou et al., NeurIPS 2022), GFPGAN (Wang et al., CVPR 2021), ArcFace (Deng et al., CVPR 2019), AdaFace (Kim et al., CVPR 2022), LFW (Huang et al., 2007), TinyFace (Cheng et al., 2018), CASIA-WebFace (Yi et al., 2014), MobileFaceNets (Chen et al., 2018). Full list in [`report/refs.bib`](report/refs.bib).
