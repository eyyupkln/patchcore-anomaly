# PatchCore from Scratch — Industrial Anomaly Detection

[![tests](https://github.com/eyyupkln/patchcore-anomaly/actions/workflows/ci.yml/badge.svg)](https://github.com/eyyupkln/patchcore-anomaly/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eyyupkln/patchcore-anomaly/blob/main/notebooks/run_on_colab.ipynb)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A clean, from-scratch PyTorch implementation of **PatchCore**
([Roth et al., CVPR 2022](https://arxiv.org/abs/2106.08265)) that finds and localises defects on
industrial products **without ever seeing a defective example** — neither to train the model nor to
choose its OK/DEFECT threshold. Benchmarked on all 15 categories of
[MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad), and packaged as a CLI, a REST
API with a Docker image, an ONNX export and a Gradio demo.

<p align="center"><img src="assets/demo.jpg" width="820" alt="input | ground truth | predicted heatmap on eight MVTec AD categories"></p>
<p align="center"><sub>Input · ground-truth mask · predicted anomaly map, on bottle, hazelnut, screw, carpet, metal nut, wood, cable and tile.</sub></p>

**Mean over all 15 MVTec AD categories: 98.7 % image AUROC and 97.9 % pixel AUROC** — within
0.3 and 0.2 points of the paper's PatchCore-10 % (99.0 % / 98.1 %), with no anomaly-detection
library involved.

## Why this is interesting

In real factories defects are rare and come in endless varieties, so collecting and labelling
defect images is expensive. PatchCore only needs **normal** images: it memorises what normal
image patches look like and flags anything that is far from that memory. The same idea works for
objects (bottles, screws, transistors) and textures (carpet, wood, tile).

## How it works

```
normal images ──► WideResNet-50 (layer2 + layer3) ──► 3×3 local aggregation ──► patch features
                                                                                     │
                                                              greedy coreset (10%) ◄─┘
                                                                     │
                                                               memory bank ──► out-of-fold scores of the
                                                                     │          normal images ──► threshold
test image ──► same features ──► nearest-neighbour distance to memory bank ──► anomaly map
                                                                     └──► max + re-weighting ──► image score ──► OK / DEFECT
```

| Step | File |
|---|---|
| Feature extraction, aggregation, scoring, Eq. 7 re-weighting, threshold calibration | [`patchcore/model.py`](patchcore/model.py) |
| Greedy k-center coreset with random projection | [`patchcore/coreset.py`](patchcore/coreset.py) |
| AUROC, AUPRO, operating point, bootstrap confidence intervals | [`patchcore/metrics.py`](patchcore/metrics.py) |
| MVTec loader, image corruptions for the robustness study | [`patchcore/data.py`](patchcore/data.py), [`patchcore/perturb.py`](patchcore/perturb.py) |
| Nearest-neighbour search: exact, or FAISS IVF / HNSW | [`patchcore/search.py`](patchcore/search.py) |
| Single-image inference, ONNX export | [`patchcore/inference.py`](patchcore/inference.py), [`patchcore/export.py`](patchcore/export.py) |

Only `torch`, `torchvision`, `scipy` and `scikit-learn` are used — no anomaly-detection library
(FAISS is an optional, generic similarity-search library).

<details>
<summary><b>Design decisions</b></summary>

- **Mid-level features (layer2 + layer3).** Early layers are too generic, the last layers are biased
  towards ImageNet classes; the middle of the network describes local structure, which is what a
  scratch or a crack changes.
- **3×3 neighbourhood averaging** gives every patch feature some spatial context without
  shrinking the resolution of the anomaly map.
- **Greedy k-center coreset.** Keeping the 10 % of patches that best *cover* the feature space
  (instead of a random 10 %) preserves rare-but-normal patterns. Distances during selection are
  computed after a 128-d random projection, which makes selection fast.
- **Score re-weighting (paper Eq. 7).** A high patch distance counts less when its nearest memory
  entry sits in a dense, well-represented region of normal features (neighbourhood b = 9).
- **Threshold without defects.** Each normal training image is scored by a memory bank built from
  the *other* folds (5-fold), so its score behaves like that of an unseen good part. The threshold is
  the 99th percentile of these scores, i.e. it targets a 1 % false-alarm rate and needs no defect.
- **Balanced layers.** layer3 has twice as many channels as layer2, so each layer is reduced to the same
  512 dimensions before they are combined, as in the
  [authors' code](https://github.com/amazon-science/patchcore-inspection). Pooling them together instead
  leaves layer2, the layer with the resolution to see small defects, with a third of the feature vector.
- **Channel reduction as a matrix.** The adaptive average pooling that reduces the channels is written as an
  equivalent fixed matrix, which gives identical results and makes the model ONNX-exportable.
- **float16 memory bank** in the checkpoint halves the file size with no measurable effect on scores.
- **Safe loading.** Checkpoints contain only tensors and plain values and are loaded with
  `torch.load(weights_only=True)`, so a downloaded model file cannot execute code.

</details>

## Results

Full MVTec AD benchmark (15 categories), WideResNet-50 backbone, 10 % coreset,
256 → 224 px center crop, run on a free Colab **Tesla T4**
([notebook](notebooks/run_on_colab.ipynb)).

| | Image AUROC | Pixel AUROC |
|---|---|---|
| PatchCore-10 % (paper, Roth et al. 2022) | 99.0 % | 98.1 % |
| **This implementation** | **98.7 %** | **97.9 %** |

<details>
<summary>Per-category results</summary>

| Category | Image AUROC (%) | Paper, PatchCore-10 % | Difference | Pixel AUROC (%) |
|---|---|---|---|---|
| bottle | 100.0 | 100 | 0.0 | 98.3 |
| cable | 99.6 | 99.4 | +0.2 | 98.6 |
| capsule | 97.1 | 97.8 | −0.7 | 98.7 |
| carpet | 99.1 | 98.7 | +0.4 | 98.8 |
| grid | 98.1 | 97.9 | +0.2 | 97.7 |
| hazelnut | 100.0 | 100 | 0.0 | 98.4 |
| leather | 100.0 | 100 | 0.0 | 99.0 |
| metal_nut | 99.9 | 100 | −0.1 | 98.5 |
| pill | 95.0 | 96.0 | −1.0 | 97.6 |
| screw | 96.1 | 97.0 | −0.9 | 98.8 |
| tile | 98.3 | 98.9 | −0.6 | 95.3 |
| toothbrush | 99.4 | 99.7 | −0.3 | 98.7 |
| transistor | 99.9 | 100 | −0.1 | 97.7 |
| wood | 99.1 | 99.0 | +0.1 | 93.7 |
| zipper | 99.4 | 99.5 | −0.1 | 98.3 |
| **mean** | **98.7** | **99.0** | **−0.3** | **97.9** |

Paper values: Table S1 of the [supplementary material](https://openaccess.thecvf.com/content/CVPR2022/supplemental/Roth_Towards_Total_Recall_CVPR_2022_supplemental.pdf).

</details>

These numbers come from the 1.0 benchmark run (image score = plain maximum patch distance, layers
pooled together). Since then the code has gained the re-weighted score, balanced layers, AUPRO, confidence
intervals, the operating point at the training-only threshold, and the ablation, data-efficiency,
robustness and search studies described below. Their results will be added after the next full run.

**Where the gap comes from.** The weakest categories are **pill, screw and capsule**, with small,
low-contrast defects on objects whose normal appearance already varies, and they also account for most of
the gap to the paper. A likely reason is the one difference found when comparing the features with the
authors' code: version 1.0 left the fine-grained layer2 with a third of the feature vector instead of half
(see *Balanced layers* above). The ablation in the notebook measures both variants on all 15 categories.
**Wood and tile** have the lowest pixel AUROC: on strongly textured surfaces the anomaly map spreads beyond
the exact defect outline.

## Evaluation protocol

What a number means depends on what it was allowed to see, so here is exactly that:

| | Uses normal train images | Uses test images | Uses defect labels |
|---|---|---|---|
| Memory bank (the model) | ✔ | – | – |
| OK/DEFECT threshold, heatmap colour range | ✔ (out-of-fold) | – | – |
| Image / pixel AUROC, AUPRO | – | ✔ | ✔ (for scoring only) |
| Recall and false-alarm rate at the threshold | – | ✔ | ✔ (for scoring only) |
| F1-max *(oracle, for comparison with other papers only)* | – | ✔ | ✔ — threshold tuned on the test set |

- **Image AUROC**: is the part defective? Ranking quality of the image scores, threshold-free. Reported
  with a 95 % stratified-bootstrap confidence interval, since test sets have only 42–167 images per category.
- **Pixel AUROC**: where is the defect? Every pixel is a sample, so large defects dominate.
- **AUPRO**: like pixel AUROC, but every connected defect region counts equally (up to 30 % FPR), so small
  defects matter as much as large ones. Verified against a threshold-by-threshold reference implementation.
- **Recall / false-alarm rate at the calibrated threshold**: what a quality engineer would actually get on
  the line — the share of defective parts caught and of good parts rejected.
- Hyperparameters follow the paper (WideResNet-50, layer2 + layer3, 10 % coreset, 224 px); the
  re-weighting neighbourhood, which the paper does not fix, is set to b = 9. Nothing was tuned on the
  test set. Random choices (coreset start, folds, subsets, noise) use fixed seeds.
- Robustness corruptions are applied at the 256 px model input, so a level (e.g. a 2 px blur) means the
  same thing for every category regardless of its native resolution.

## Using a trained model

**Scan a folder** — one CSV row per image, optional heatmaps; the exit code is 0 when every part is OK, 1 when
a defect was found and 2 when a verdict is missing (a damaged image, an error, or nothing to analyse):

```bash
python predict.py --model models/bottle.pt --input incoming/ --out predictions/ --heatmaps
python predict.py --model models/bottle.pt --input incoming/ --search faiss-hnsw   # faster on CPU
```

**REST API** — FastAPI with interactive docs at `/docs`; rejects oversized uploads and images with too
many pixels or an extreme aspect ratio, and accepts 8- or 16-bit, grey or colour images (EXIF orientation
applied). All categories share one backbone, so each further one costs only its memory bank. Images are analysed
one at a time, since PyTorch already uses every core for a single one. There is no authentication, so keep the
service inside your own network:

```bash
pip install -e ".[serve]"
uvicorn api:app --port 8000
curl -F "file=@part.png" "localhost:8000/predict/bottle?heatmap=true"
# response fields: category, score, threshold, is_defect, inference_ms, heatmap_png_base64
```

**Docker** — CPU image with the ImageNet weights baked in (no download at start-up, works offline),
runs as a non-root user, with a health check; models are mounted read-only:

```bash
docker build -t patchcore-api .
docker run -p 8000:8000 -v "$PWD/models:/models:ro" patchcore-api
docker run -p 8000:8000 -v "$PWD/models:/models:ro" -e PATCHCORE_SEARCH=faiss-hnsw patchcore-api
```

**Gradio demo** — `python app.py`, or published as a Hugging Face Space with
[`scripts/deploy_space.py`](scripts/deploy_space.py) (Gradio Spaces need a paid Hugging Face plan).

## CPU inference

Single-image latency on a 2-vCPU cloud VM (Intel Xeon @ 2.10 GHz), measured with
[`scripts/benchmark_cpu.py`](scripts/benchmark_cpu.py) ([raw numbers](results/benchmark_cpu.json)).
The VM is shared: on a busier day the same script ran 1.5–2× slower and ONNX Runtime lost its advantage, so
read the table as one quiet session and run the script on your own hardware.

| Backbone | Runtime | Features (ms) | Search + map (ms) | Total (ms) | Images / s |
|---|---|---|---|---|---|
| wide_resnet50_2 | pytorch | 113 | 203 | 305 | 3.3 |
| wide_resnet50_2 | onnxruntime | 76 | 157 | 234 | 4.3 |
| resnet18 | pytorch | 23 | 69 | 90 | 11.1 |
| resnet18 | onnxruntime | 10 | 71 | 81 | 12.4 |

Batch 1, 224 × 224 input, memory bank of 16,384 entries, 2 CPU threads, median of 20 runs; torch 2.15.0+cu132, onnxruntime 1.29.0.

Nearest-neighbour search + anomaly map vs. memory-bank size (wide_resnet50_2 features, D = 1024):

| Coreset | Bank entries | Search + map (ms) |
|---|---|---|
| 1 % | 1,638 | 18 |
| 10 % | 16,385 | 141 |
| 25 % | 40,964 | 394 |

Search methods on the memory bank of bottle.pt (15,601 × 1024 vectors, 784 held-out vectors as queries):

| Method | Index build (s) | Search (ms) | Speed-up | Search + map (ms) | Recall@1 vs exact | Worst distance error | Patches > 1 % off |
|---|---|---|---|---|---|---|---|
| exact (torch) | 0.00 | 117 | 1.0× | 142 | 1.000 | 0.0 % | 0 / 784 |
| FAISS flat (exact) | 0.08 | 174 | 0.7× | 204 | 1.000 | 0.0 % | 0 / 784 |
| FAISS IVF, nprobe 12 (default) | 0.74 | 62 | 1.9× | 97 | 1.000 | 0.0 % | 0 / 784 |
| FAISS IVF, nprobe 4 | 0.65 | 22 | 5.3× | 52 | 0.943 | 30.3 % | 39 / 784 |
| FAISS HNSW, ef 128 (default) | 1.36 | 58 | 2.0× | 84 | 1.000 | 0.0 % | 0 / 784 |
| FAISS HNSW, ef 64 | 1.41 | 43 | 2.7× | 79 | 0.997 | 5.4 % | 2 / 784 |
| FAISS HNSW, ef 32 | 1.60 | 31 | 3.8× | 52 | 0.987 | 12.5 % | 8 / 784 |

On a CPU the **nearest-neighbour search, not the CNN, dominates** the latency, and it grows linearly
with the memory bank. ONNX Runtime speeds up the feature extraction; [FAISS](https://github.com/facebookresearch/faiss)
speeds up the search.

**Why "worst distance error" and not just recall:** the image score is the *maximum* over 784 patch
distances, so a single patch that gets a farther neighbour can push a good part over the threshold.
The FAISS defaults (IVF with nprobe 12, HNSW with ef 128) were therefore chosen to be lossless on a real
memory bank — identical neighbours for all 784 held-out patches — and roughly halve the search time.
Faster settings (HNSW ef 32: 3.8×, IVF nprobe 4: 5.3×) start returning neighbours up to 12–30 % farther
away for a few patches; what that does to accuracy and false alarms on MVTec AD is measured by step 9 of
the [Colab notebook](notebooks/run_on_colab.ipynb).

Switch with `--search faiss-hnsw` (CLI tools) or `PATCHCORE_SEARCH=faiss-hnsw` (API, demo, Docker); tune with
`--search-param ef_search=64` or `PATCHCORE_SEARCH_PARAMS=ef_search=64` — a misspelt parameter is rejected,
not silently ignored. Latency does not depend on the weight values, so the benchmark script needs no
download; `--bank-from models/<category>.pt` repeats the search study on your own memory bank.

## Quickstart

```bash
git clone https://github.com/eyyupkln/patchcore-anomaly.git
cd patchcore-anomaly
pip install -e ".[demo,serve,onnx,faiss,dev]"     # install PyTorch with CUDA first if you have a GPU
```

**Dataset.** Download MVTec AD from the
[official page](https://www.mvtec.com/company/research/datasets/mvtec-ad)
(the full archive or single categories) and extract it so that you have
`data/mvtec/bottle/train/good/...`.

```bash
python train.py --category bottle        # memory bank + calibrated threshold -> models/bottle.pt
python evaluate.py --category bottle     # metrics, panels -> results/
python app.py                            # Gradio demo at http://127.0.0.1:7860

# all 15 categories
python train.py --category all && python evaluate.py --category all
```

Useful flags: `--coreset-ratio 0.01` (smaller, faster memory bank), `--backbone resnet18`
(lighter model), `--num-neighbors 1` (plain max score), `--aggregation concat` (features of version 1.0),
`--max-train-images 10` (few-shot), `evaluate.py --perturb blur --level 2` (robustness),
`--search faiss-hnsw` (FAISS search).

**No GPU or a slow connection?** The [Colab notebook](notebooks/run_on_colab.ipynb) downloads the
dataset on Colab, runs the benchmark and all studies on a free T4 GPU and builds the README figures.

## Tests and code quality

```bash
pytest -q        # 105 tests, about two minutes on CPU
ruff check .
```

The tests build a tiny synthetic "MVTec" category on the fly (striped texture + pasted defect), so CI
needs neither the dataset nor a GPU. They cover the model (including naive re-implementations of Eq. 7 and
of the published feature pipeline), threshold calibration, metrics (AUPRO against a slow reference,
bootstrap), image corruptions and their resolution, 16-bit and EXIF inputs, every CLI end to end, the REST
API (including path traversal, parallel requests, damaged files and size limits), ONNX parity, FAISS search
(exactness, recall, index rebuilds, parameter validation, calibration always exact), the figure script on
partial results and the notebook's Python. CI runs ruff, the tests on Linux (Python 3.11 and 3.13) and
Windows, and builds the Docker image and calls every endpoint inside the running container.

## Project structure

```
patchcore/            library: model, coreset, search, data, perturb, metrics, inference, export, visualisation
train.py              memory bank + threshold calibration
evaluate.py           metrics, operating point, confidence intervals, success/failure panels
predict.py            batch inference on a folder -> CSV
api.py, Dockerfile    REST service
app.py                Gradio demo
scripts/              README figures, CPU benchmark, Hugging Face deployment
notebooks/            Colab runner for the benchmark and all studies
tests/                pytest suite on synthetic data
```

## Limitations

- **One model per product.** Each category gets its own memory bank; a new product needs its own
  set of normal images that covers its normal variation.
- **Resolution.** Images are processed at 224 × 224, so very small defects (e.g. on screws) lose
  detail; tiling the image would help at the cost of speed.
- **The outer border is not inspected.** As in the paper, images are scaled to 256 px and cropped to the
  central 224 px. That skips 6 % on each side of a square image (23 % of its area) and more of a wide one.
  `train.py --image-size 224 --crop-size 224` keeps the whole of a square image.
- **The threshold assumes the line does not drift.** It is calibrated on the normal training images;
  if lighting, focus or alignment change, scores shift and false alarms rise, even when the ranking
  (AUROC) stays good. The robustness study quantifies this; in production the threshold should be
  re-checked whenever the setup changes.
- **Controlled data.** MVTec AD images are well lit and aligned; real production lines usually need
  more augmentation or more normal images.

## Possible extensions

- A demo that runs in the browser (ONNX Runtime Web), without a server
- A self-supervised backbone (DINOv2) for products with only a few normal images
- A second dataset (VisA) with unchanged settings
- Image tiling for small defects

## References

- K. Roth et al. *Towards Total Recall in Industrial Anomaly Detection.* CVPR 2022.
- P. Bergmann et al. *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection.* CVPR 2019.
- P. Bergmann et al. *The MVTec Anomaly Detection Dataset.* IJCV 2021 (PRO metric).

## License

Code: MIT. The MVTec AD dataset is **not** included; it is released under CC BY-NC-SA 4.0.
Images in `assets/` and `results/` are derived from MVTec AD and are shared under the same
CC BY-NC-SA 4.0 terms (non-commercial use, attribution to MVTec Software GmbH).
