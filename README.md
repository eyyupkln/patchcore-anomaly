# PatchCore from Scratch — Industrial Anomaly Detection

[![tests](https://github.com/eyyupkln/patchcore-anomaly/actions/workflows/ci.yml/badge.svg)](https://github.com/eyyupkln/patchcore-anomaly/actions/workflows/ci.yml)
[![Live demo](https://img.shields.io/badge/live%20demo-in%20your%20browser-1a5fb4)](https://eyyupkln.github.io/patchcore-anomaly/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eyyupkln/patchcore-anomaly/blob/main/notebooks/run_on_colab.ipynb)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A clean, from-scratch PyTorch implementation of **PatchCore**
([Roth et al., CVPR 2022](https://arxiv.org/abs/2106.08265)) that finds and localises defects on
industrial products **without ever seeing a defective example** — neither to train the model nor to
choose its OK/DEFECT threshold. Benchmarked on all 15 categories of
[MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad), and packaged as a CLI, a REST
API with a Docker image, an ONNX export, and a web page that runs the model in the browser.

<p align="center"><a href="https://eyyupkln.github.io/patchcore-anomaly/"><img src="assets/page.jpg" width="820" alt="The web page: parts to inspect, the photo with the detected area, the verdict and the scores of the good parts"></a></p>

**[Try it in your browser](https://eyyupkln.github.io/patchcore-anomaly/)**: draw a scratch on a good part and see whether
the model finds it, change focus and light until it fails, look up which remembered patch every spot is compared with, and
go through the results of all 15 products.

**Mean over all 15 MVTec AD categories: 98.9 % image AUROC and 98.1 % pixel AUROC** (paper: 99.0 % and
98.1 %), with no anomaly-detection library involved. At a threshold chosen without a single defect, the model
catches 89 % of the defective parts with 5 % false alarms; [Results](#results) also covers where it fails.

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
| Drawing a result on the photo | [`patchcore/visualize.py`](patchcore/visualize.py) |
| The web page, in plain JavaScript | [`docs/js`](docs/js) |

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
- **Drift warning.** A defect changes some patches of a picture; a different camera, light or focus changes nearly
  all of them. If even the *median* patch distance is above the 99th percentile of the held-out normal images, the
  result carries a warning to check the setup. It never changes the score or the verdict.
- **Small pictures.** Enlarged to the input size, a picture with too few pixels is soft everywhere. Every patch is then
  far from the memory, and nearly every good part is rejected. With `relative=true`, the API judges what stands out from
  the rest of the picture instead: it takes the distance of the picture as a whole, i.e. how far the median of the anomaly
  map is above normal, off the score and the map. Missing detail and a defect move a patch in different directions, so
  their distances add up like the sides of a right-angled triangle, and the squares are subtracted (90 % of the overall
  one, since a defect lifts the median a little itself). A test with 45 good parts (30 of them the hardest of their
  product) and 45 clear defects of all 15 products, shrunk to three sizes ([scores](results/small_pictures.csv)):

  | Pixels per side | 90 | 150 | 224 | full size |
  |---|---|---|---|---|
  | Good parts rejected | 42 | 40 | 35 | 7 |
  | with `relative=true` | **17** | **15** | **16** | |
  | Defects caught | 45 | 45 | 45 | 45 |
  | with `relative=true` | **44** | **45** | **45** | |

  A defect that the few pixels no longer show cannot be found, of course.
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

Full MVTec AD benchmark (15 categories, 1,725 test images), WideResNet-50 backbone, 10 % coreset,
256 → 224 px center crop, run on a free Colab **Tesla T4** ([notebook](notebooks/run_on_colab.ipynb)).

| | Image AUROC | Pixel AUROC | AUPRO |
|---|---|---|---|
| PatchCore-10 % (paper, Roth et al. 2022) | 99.0 % | 98.1 % | 93.5 % |
| **This implementation** | **98.9 %** (95 % CI 98.5–99.4) | **98.1 %** | **92.6 %** |

<p align="center"><img src="assets/demo.jpg" width="820" alt="Input, ground truth and result for the clearest defect of eight MVTec AD categories"></p>
<p align="center"><sub>The clearest defect of eight categories. The glow marks what looks unusual; the red line surrounds what is farther from
the memory than 99 % of the normal training pictures get anywhere.</sub></p>

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/per_category_dark.png">
  <img src="assets/per_category.png" width="640" alt="Image and pixel AUROC per category with 95 % confidence intervals">
</picture></p>

<details>
<summary>Per-category results</summary>

| Category | Image AUROC, % (95 % CI) | Paper, % | Pixel AUROC, % | AUPRO, % | Defects caught | False alarms |
|---|---|---|---|---|---|---|
| bottle | 100.0 (100.0–100.0) | 100 | 98.6 | 94.7 | 63 / 63 | 0 / 20 |
| cable | 99.4 (98.5–99.9) | 99.4 | 98.5 | 93.6 | 81 / 92 | 1 / 58 |
| capsule | 98.1 (95.4–99.8) | 97.8 | 98.8 | 93.0 | 80 / 109 | 0 / 23 |
| carpet | 98.6 (96.8–99.8) | 98.7 | 98.9 | 94.6 | 87 / 89 | 10 / 28 |
| grid | 97.1 (92.6–99.9) | 97.9 | 98.5 | 92.6 | 50 / 57 | 1 / 21 |
| hazelnut | 100.0 (100.0–100.0) | 100 | 98.6 | 94.3 | 69 / 70 | 0 / 40 |
| leather | 100.0 (100.0–100.0) | 100 | 99.3 | 97.0 | 92 / 92 | 8 / 32 |
| metal_nut | 99.9 (99.5–100.0) | 100 | 98.6 | 93.9 | 92 / 93 | 0 / 22 |
| pill | 95.6 (92.0–98.4) | 96.0 | 97.5 | 94.5 | 85 / 141 | 0 / 26 |
| screw | 98.3 (96.5–99.5) | 97.0 | 99.3 | 96.3 | 75 / 119 | 0 / 41 |
| tile | 99.4 (97.9–100.0) | 98.9 | 95.9 | 80.9 | 77 / 84 | 0 / 33 |
| toothbrush | 99.4 (97.8–100.0) | 99.7 | 98.7 | 88.7 | 28 / 30 | 0 / 12 |
| transistor | 100.0 (100.0–100.0) | 100 | 96.0 | 92.9 | 37 / 40 | 0 / 60 |
| wood | 98.9 (96.9–100.0) | 99.0 | 95.1 | 87.7 | 56 / 60 | 0 / 19 |
| zipper | 99.4 (98.5–100.0) | 99.5 | 98.8 | 95.2 | 117 / 119 | 1 / 32 |
| **mean / total** | **98.9** | **99.0** | **98.1** | **92.6** | **1089 / 1258** | **21 / 467** |

*Defects caught* and *false alarms* are counted at the threshold calibrated on normal training images. Paper values:
PatchCore-10 %, Table S1 of the [supplementary material](https://openaccess.thecvf.com/content/CVPR2022/supplemental/Roth_Towards_Total_Recall_CVPR_2022_supplemental.pdf).

</details>

The raw numbers of this section are in [`results`](results), one file per study. They are enough to rebuild its charts
and [tables](results/SUMMARY.md) without the dataset or a GPU: `python scripts/make_figures.py`.

### At a threshold chosen without defects

AUROC only says how well the scores *rank* the parts. A production line needs a yes or no, so the threshold comes from
the normal training images alone, aiming at 1 % false alarms. Averaged over the categories it catches **89.1 %** of the
defective parts and rejects **4.7 %** of the good ones. The averages hide two problems:

- **False alarms: carpet and leather.** Ten categories have none, while carpet (10 of 28 good images) and leather
  (8 of 32) account for 18 of the 21 false alarms. On leather a perfect threshold exists (AUROC 100 %); the calibrated
  one is too low, because new good images score higher than held-out training images did.
- **Missed defects: pill, screw and capsule.** They account for 129 of the 169 missed defects. Their defects mostly
  rank above the good parts, but often not by enough to cross the threshold.

### What each design choice is worth

| Configuration | Image AUROC | vs default, points (95 % CI) | Pixel AUROC | AUPRO | ms / image | Memory bank |
|---|---|---|---|---|---|---|
| **default** (10 % coreset, balanced layers, re-weighting) | **98.9** | – | 98.1 | 92.6 | 16.8 | 37 MB |
| without re-weighting (Eq. 7) | 99.0 | +0.06 | 98.1 | 92.6 | 16.8 | 37 MB |
| layers concatenated (version 1.0) | 98.7 | −0.24 (−0.50 to +0.03) | 97.9 | 91.0 | 16.8 | 37 MB |
| 1 % coreset | 98.8 | −0.13 (−0.42 to +0.15) | 97.9 | 91.9 | 8.2 | 4 MB |
| 25 % coreset | 99.0 | +0.03 (−0.11 to +0.19) | 98.0 | 92.5 | 30.7 | 93 MB |
| ResNet-18 backbone | 98.2 | −0.76 (−1.21 to −0.31) | 97.5 | 91.1 | 7.8 | 14 MB |

<sub>Mean of all 15 categories, Tesla T4, batches of 16 images.</sub>

- **Balanced layers mainly improve localisation:** AUPRO rises in 14 of 15 categories, by 1.7 points on average. Image
  AUROC gains most on screw (96.0 → 98.3), tile (98.2 → 99.4) and capsule (97.0 → 98.1) and loses most on grid
  (98.0 → 97.1).
- **The memory bank can be ten times smaller.** A 1 % coreset halves the time and costs little: 0.7 points of AUPRO
  and no clear change in image AUROC. A 25 % coreset brings no measurable gain. ResNet-18 is as fast as the 1 %
  coreset, but its loss is clear.
- **Re-weighting did not help here.** It improves 3 categories and hurts 8. It stays on, because dropping it after
  seeing the test results would be tuning on the test set.

### How many normal images are needed?

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fewshot_dark.png">
  <img src="assets/fewshot.png" width="600" alt="Image AUROC against the number of normal training images, for five categories and their mean">
</picture></p>

It depends on how much a good part varies. For bottle, carpet and wood a single image already gives 98 % or more;
hazelnut needs about 25. Screws lie at random angles, so a few images do not cover them: 80.0 % with 50 images, against
98.3 % with all 320. (One random subset per size, fixed seed.)

### What if the camera changes?

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/robustness_dark.png">
  <img src="assets/robustness.png" width="760" alt="Image AUROC and false-alarm rate under five image corruptions at two strengths">
</picture></p>

Model and threshold stay fixed while the test images of five categories are degraded. **The threshold suffers more
than the ranking.** A slight defocus (1 px blur) costs 7 points of AUROC, but raises false alarms from 7 % to 44 %, and
the average hides large differences: bottle and hazelnut stay at 0 %, carpet and screw go to 100 %. Slight noise (48 %)
and JPEG compression at quality 50 (68 %) are at least as bad. So focus, lighting and file format must match the
training images, and the threshold has to be recalibrated after every change to the setup. Since version 1.3 the model
reports such a change itself: see *Drift warning* under [design decisions](#how-it-works).

### Where it fails

<p align="center"><img src="assets/failures.jpg" width="820" alt="Lowest-scoring defect and highest-scoring good part of pill, grid and capsule"></p>

The hardest images of the three categories with the lowest image AUROC:

- **Pill:** good pills have red speckles. One with many of them scores higher than a pill with a faint crack.
- **Grid:** the ground-truth mask of the missed defect is empty after the 224 px crop. The defect most likely lies in
  the removed border, where the model never sees it.
- **Capsule:** a dark speck in the background, not the capsule itself, gives a good part its high score.

## Evaluation protocol

What a number means depends on what it was allowed to see, so here is exactly that:

| | Uses normal train images | Uses test images | Uses defect labels |
|---|---|---|---|
| Memory bank (the model) | ✔ | – | – |
| OK/DEFECT threshold, heatmap colour range | ✔ (out-of-fold) | – | – |
| Image / pixel AUROC, AUPRO | – | ✔ | ✔ (for scoring only) |
| Recall and false-alarm rate at the threshold | – | ✔ | ✔ (for scoring only) |
| F1-max *(oracle, for comparison with other papers only)* | – | ✔ | ✔ — threshold tuned on the test set |

<details>
<summary>The metrics, and what was fixed before looking at test results</summary>

- **Image AUROC**: is the part defective? Ranking quality of the image scores, threshold-free. Reported
  with a 95 % stratified-bootstrap confidence interval, since test sets have only 42–167 images per category.
- **Pixel AUROC**: where is the defect? Every pixel is a sample, so large defects dominate.
- **AUPRO**: like pixel AUROC, but every connected defect region counts equally (up to 30 % FPR), so small
  defects matter as much as large ones. Verified against a threshold-by-threshold reference implementation.
- **Recall / false-alarm rate at the calibrated threshold**: what a quality engineer would actually get on
  the line — the share of defective parts caught and of good parts rejected.
- Hyperparameters follow the paper (WideResNet-50, layer2 + layer3, 10 % coreset, 224 px); the
  re-weighting neighbourhood, which the paper does not fix, is set to b = 9. Nothing was tuned on the
  test set. The one change made after seeing test results, the balanced layers of version 1.2, follows the
  authors' code, and both variants are reported. Random choices (coreset start, folds, subsets, noise) use
  fixed seeds.
- Robustness corruptions are applied at the 256 px model input, so a level (e.g. a 2 px blur) means the
  same thing for every category regardless of its native resolution.

</details>

## Quickstart

```bash
git clone https://github.com/eyyupkln/patchcore-anomaly.git
cd patchcore-anomaly
pip install -e ".[serve,onnx,faiss,dev]"     # install PyTorch with CUDA first if you have a GPU
```

**First try, without registration or GPU.** A small open dataset of hazelnut kernels (6 MB) is enough to see every
step work. The last command flags 19 of the 22 defective kernels and none of the 6 good ones:

```bash
python scripts/prepare_hazelnut.py
python train.py    --data-root data/open --category hazelnut_kernel --backbone resnet18
python evaluate.py --data-root data/open --category hazelnut_kernel
python predict.py  --model models/hazelnut_kernel.pt --input data/open/hazelnut_kernel/test --heatmaps
```

It also warns that 13 pictures look unfamiliar as a whole, and rightly so: the defective kernels were photographed in
about 6 % brighter light than the good ones. This is a toy dataset for a first try, not a benchmark.

**Dataset.** Download MVTec AD from the
[official page](https://www.mvtec.com/company/research/datasets/mvtec-ad)
(the full archive or single categories) and extract it so that you have
`data/mvtec/bottle/train/good/...`.

```bash
python train.py --category bottle        # memory bank + calibrated threshold -> models/bottle.pt
python evaluate.py --category bottle     # metrics, panels -> runs/

# all 15 categories
python train.py --category all && python evaluate.py --category all
```

Useful flags: `--full-image` (inspect the whole picture, for cameras that do not take square ones),
`--coreset-ratio 0.01` (smaller, faster memory bank), `--backbone resnet18` (lighter model),
`--num-neighbors 1` (plain max score), `--aggregation concat` (features of version 1.0),
`--max-train-images 10` (few-shot), `evaluate.py --perturb blur --level 2` (robustness),
`--search faiss-ivf` (FAISS search).

**Your own product** needs nothing but pictures of good parts (at least five, better fifty or more), here in
`data/mine/part/train/good/`. Use the same camera, light and file format for them as for the parts you want to check:

```bash
python train.py --data-root data/mine --category part --full-image
python predict.py --model models/part.pt --input incoming/ --heatmaps
```

To measure the result with `evaluate.py`, add `test/good/`, `test/<defect>/` and one mask per defective picture,
`ground_truth/<defect>/<picture name>_mask.png`.

**No GPU or a slow connection?** The [Colab notebook](notebooks/run_on_colab.ipynb) downloads the
dataset on Colab, runs the benchmark and all studies on a free T4 GPU and builds the README figures. A
[short one](notebooks/live_models_on_colab.ipynb) trains only the models of the web page.

## Using a trained model

**Scan a folder** — one CSV row per image, optional heatmaps; the exit code is 0 when every part is OK, 1 when
a defect was found and 2 when a verdict is missing (a damaged image, an error, or nothing to analyse). The
`drift_warning` column is 1 when nearly the whole picture looks unfamiliar, which points to the camera, not to a defect:

```bash
python predict.py --model models/bottle.pt --input incoming/ --out predictions/ --heatmaps
python predict.py --model models/bottle.pt --input incoming/ --search faiss-ivf   # faster on CPU
```

**REST API** — FastAPI with interactive docs at `/docs`; rejects oversized uploads and images with too
many pixels or an extreme aspect ratio, and accepts 8- or 16-bit, grey or colour images (EXIF orientation
applied). All categories share one backbone, so each further one costs only its memory bank. Images are analysed
one at a time, since PyTorch already uses every core for a single one. There is no authentication, so keep the
service inside your own network:

```bash
pip install -e ".[serve]"
uvicorn api:app --port 8000        # http://localhost:8000 opens the web page with the full models of the folder models/
curl -F "file=@part.png" "localhost:8000/predict/bottle?heatmap=true"
# response fields: category, score, raw_score, threshold, is_defect, drift_warning, inference_ms, heatmap_png_base64
```

**Docker** — CPU image with the ImageNet weights baked in (no download at start-up, works offline),
runs as a non-root user, with a health check; models are mounted read-only:

```bash
docker build -t patchcore-api .
docker run -p 8000:8000 -v "$PWD/models:/models:ro" patchcore-api
docker run -p 8000:8000 -v "$PWD/models:/models:ro" -e PATCHCORE_SEARCH=faiss-ivf patchcore-api
```

**Web page** — [`docs/`](docs) is a static page that runs a small model in the visitor's browser with ONNX Runtime Web.
There is no server, and pictures never leave the computer. [`scripts/export_web.py`](scripts/export_web.py) puts the whole
model, from the picture to the score, into one ONNX file; browser and `evaluate.py` agree to about 0.1 %. The page

- explains a verdict: this spot was compared with that spot of that good part;
- lets visitors draw a defect, which goes into the picture before the model sees it;
- finds out which product a visitor's picture shows. If it is none of them, or there is no live model for it, the page says
  that the part was not inspected, instead of rejecting a flawless one;
- warns when a picture has too few pixels or looks unfamiliar as a whole.

All 15 products are on it. Those without a live model show the recorded verdicts of the full model on their clearest and
hardest test pictures. A [short notebook](notebooks/live_models_on_colab.ipynb)
([open it in Colab](https://colab.research.google.com/github/eyyupkln/patchcore-anomaly/blob/main/notebooks/live_models_on_colab.ipynb))
trains a small model of every product in about half an hour on a free GPU. Served by the REST API, the same page inspects
with the full models of the folder `models/` instead, also with those of your own products.

```bash
python -m http.server -d docs                                    # then open http://localhost:8000
python scripts/export_web.py live --models-dir models/web ...    # your own products: see the script
```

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

On a CPU the **nearest-neighbour search, not the CNN, dominates** the latency, and it grows linearly with the memory bank.
ONNX Runtime speeds up the feature extraction; [FAISS](https://github.com/facebookresearch/faiss) speeds up the search.

<details>
<summary>Search time by size of the memory bank and by search method</summary>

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

</details>

**Why "worst distance error" and not just recall:** the image score is the *maximum* over 784 patch
distances, so a single patch that gets a farther neighbour can push a good part over the threshold. The full
benchmark shows it, with the same models and thresholds on all 15 categories:

| Search | Image AUROC | vs exact, points | Pixel AUROC | False alarms |
|---|---|---|---|---|
| exact | 98.9 | – | 98.1 | 4.7 % |
| FAISS IVF, nprobe 12 (default) | 98.9 | 0.00 | 98.1 | 4.9 % |
| FAISS HNSW, ef 128 (default) | 98.8 | −0.16 | 98.1 | 4.9 % |
| FAISS HNSW, ef 32 | 90.5 | −8.44 | 98.1 | 20.1 % |

**Use IVF.** It stays within 0.15 points of exact search in every category, at about twice the speed. The HNSW
defaults were lossless on bottle, the category they were chosen on, but lose 2.4 points on screw. With ef 32 the
image AUROC of five categories collapses (pill: 56.9 %) while the pixel AUROC does not even move.

Switch with `--search faiss-ivf` (CLI tools) or `PATCHCORE_SEARCH=faiss-ivf` (API, Docker); tune with
`--search-param nprobe=24` or `PATCHCORE_SEARCH_PARAMS=nprobe=24` — a misspelt parameter is rejected,
not silently ignored. Latency does not depend on the weight values, so the benchmark script needs no
download; `--bank-from models/<category>.pt` repeats the search study on your own memory bank.

## Tests and code quality

```bash
pytest -q        # 33 tests, about two minutes on a CPU
ruff check .
```

The tests build a tiny synthetic product on the fly (striped texture, pasted defect), so they need neither the dataset
nor a GPU. They compare features and score with the formulas of the paper, the metrics with slow reference versions, FAISS
with exact search and the model of the web page with PyTorch; they run every command as a user would, send the REST API
damaged, oversized and parallel uploads, and rebuild the numbers of this README from the published results. CI runs them
on Linux (Python 3.11 and 3.13) and Windows, builds the Docker image and calls every endpoint inside the running
container.

## Project structure

```
patchcore/            library: model, coreset, search, data, perturb, metrics, inference, export, visualisation
train.py              memory bank + threshold calibration
evaluate.py           metrics, operating point, confidence intervals, success/failure panels
predict.py            batch inference on a folder -> CSV
api.py, Dockerfile    REST service
docs/                 web page with live inspection (static, published with GitHub Pages)
scripts/              README figures, CPU benchmark, web export, small open dataset
notebooks/            for Colab: the benchmark with all studies, and the live models of the web page
results/              raw numbers behind this README, one file per study
tests/                pytest suite on synthetic data
```

## Limitations

- **One model per product.** Each category gets its own memory bank; a new product needs its own
  set of normal images that covers its normal variation.
- **Resolution.** Images are processed at 224 × 224, so very small defects (e.g. on screws) lose
  detail; a larger `--image-size` / `--crop-size` or tiling may help at the cost of speed.
- **By default only the central crop is inspected.** As in the paper, images are scaled to 256 px and cropped to
  the central 224 px. That leaves out 23 % of a square picture and 57 % of a 16:9 one; the missed grid defect above
  is probably such a case. `train.py --full-image` inspects the whole picture.
- **One model knows one product.** Whatever it has never seen looks defective, a flawless part of another product as well.
  `predict.py` and the API rely on you to choose the right model; only the web page checks which product it sees.
- **The threshold assumes the line does not drift.** It is calibrated on the normal training images;
  if lighting, focus or alignment change, scores shift and false alarms rise, even when the ranking
  (AUROC) stays good (see *What if the camera changes?*). The drift warning tells you that the setup has changed,
  but only new normal images and a new calibration repair the threshold. A very large defect can trigger it, too.
- **Controlled data.** MVTec AD images are well lit and aligned; real production lines usually need
  more augmentation or more normal images.

## Possible extensions

- A self-supervised backbone (DINOv2) for products with only a few normal images
- Image tiling for small defects
- Following the share of drift warnings over time, to notice a slow change before the threshold breaks

## References

- K. Roth et al. *Towards Total Recall in Industrial Anomaly Detection.* CVPR 2022.
- P. Bergmann et al. *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection.* CVPR 2019.
- P. Bergmann et al. *The MVTec Anomaly Detection Dataset.* IJCV 2021 (PRO metric).

## License

Code: MIT. The MVTec AD dataset is **not** included; it is released under CC BY-NC-SA 4.0.
The pictures in `assets/`, `results/` and `docs/`, and the memory banks in `docs/model/`, are derived from MVTec AD and are
shared under the same CC BY-NC-SA 4.0 terms (non-commercial use, attribution to MVTec Software GmbH). The exception are the
hazelnut kernels on the web page and in its screenshots: these pictures, resized, and the memory bank made from them come
from the `hazelnut_toy` dataset of [anomalib](https://github.com/open-edge-platform/anomalib), CC BY-SA 4.0.
`docs/model/model.onnx` contains the ResNet-18
weights of torchvision (BSD 3-Clause). The typeface Barlow is licensed under the
[SIL Open Font License](docs/fonts/OFL.txt).
