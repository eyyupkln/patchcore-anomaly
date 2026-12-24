# Changelog

## 1.2.0

**Honest evaluation**
- The OK/DEFECT threshold is calibrated on the *normal training images only*: 5-fold out-of-fold
  scoring, threshold at the 99th percentile (target false-alarm rate 1 %). No test image and no
  defect is used to build or tune a model.
- `evaluate.py` no longer writes anything into the checkpoint. It reports recall, false-alarm rate,
  precision and F1 at the calibrated threshold, keeps F1-max only as a clearly labelled oracle, and adds
  95 % stratified-bootstrap confidence intervals for the image AUROC.
- Heatmap colour range is also derived from training data.

**Closer to the published method**
- layer2 and layer3 now contribute 512 dimensions each, as in the authors' code. Up to 1.1 the concatenated
  layers were pooled together, which left layer2 with a third of the vector; a likely reason for the lower
  scores on pill, screw and capsule. `--aggregation concat` restores the old features, old checkpoints keep
  using them, and the notebook compares both on all categories.

**New studies** (run by the Colab notebook)
- Data efficiency: training on 1, 5, 10, 25 and 50 normal images (`train.py --max-train-images`).
- Robustness: brightness, blur, sensor noise, misalignment and JPEG compression at two strengths
  (`evaluate.py --perturb KIND --level L`), with model and threshold unchanged.

**Using the model**
- `predict.py`: scan an image or a folder, write a CSV (+ optional heatmaps); exit code 1 if a defect is found.
- `api.py`: FastAPI service (`/health`, `/categories`, `/predict/{category}`) with upload limits and
  input validation; `Dockerfile` (CPU, non-root user, health check).
- `patchcore/export.py`: ONNX export of the feature extractor and an ONNX Runtime predictor
  (scores match PyTorch to ~1e-6 relative); `scripts/benchmark_cpu.py` measures CPU latency.

**Faster CPU search**
- `patchcore/search.py`: pluggable nearest-neighbour search — exact (default), FAISS flat, IVF and HNSW —
  selectable with `--search` / `--search-param` (evaluate.py, predict.py) or `PATCHCORE_SEARCH`
  (API, demo, Docker). Threshold calibration always uses exact search.
- Search parameters are validated: a misspelt name (`ef=64` for `ef_search=64`), a parameter of another
  method or a non-positive value is a usage error, and the API and demo refuse to start, instead of the
  setting being ignored while still being recorded in the results.
- Measured on a real memory bank with the worst-case distance error, not only mean recall, because the
  image score is a maximum over patches: the defaults (IVF nprobe 12, HNSW ef 128) are lossless there
  and about 2× faster; faster settings and their cost are documented in `results/benchmark_cpu.md`.
- The notebook measures the accuracy of three search settings on MVTec AD (step 9).

**Fixed during the 1.2 code review**
- Robustness corruptions were applied at the native image resolution (700-1024 px) and then mostly
  averaged away by the resize to 256 px (a 2 px blur reached the model ~10x weaker); they are now
  applied at the model's input resolution.
- 16-bit images were clipped to white and float images truncated to black by Pillow's RGB conversion;
  they are now rescaled. EXIF orientation is applied, so phone photos are not processed sideways.
- A defective test image without a ground-truth mask is now an error instead of silently counting as
  defect-free in the pixel metrics.
- Threshold calibration always runs exactly the configured number of folds (`torch.chunk` could
  return fewer).
- Latency: `ms / image` included the one-time warm-up of the process (an estimated 1.3 s on the T4, about half
  of the 1.0 values, which were therefore removed from the README). A first, untimed batch now absorbs it.
- API: `GET /categories` loaded every model to read its settings (14 s per call with 15 categories, until the
  process ran out of memory); it now reads only the metadata. All models share one frozen backbone, so a
  further category costs 64 MB instead of about 190 MB and loads in 0.03 s instead of 1 s.
- API: several requests at once right after a start broke the service for good, because the backbone was
  prepared in parallel and `torch.fx` patches `torch.nn.Module` while it does that: every later request failed
  with a 500 until a restart. Models are now loaded and run by one request at a time. This also bounds the
  memory (60 parallel requests used to exhaust 8 GB), and `/health` answers at once even then.
- API and `predict.py`: a damaged file whose header is intact (a broken PNG chunk, a broken EXIF block) caused a
  500, and ended a folder scan before the remaining images were analysed. The API now answers 400; `predict.py`
  marks the file as SKIPPED in the CSV, goes on, and exits with 2 instead of reporting "all OK".
- API and demo: images with an extreme aspect ratio are rejected; scaling the short side of a 1 KB,
  60000 × 4 px file to 256 px would have allocated 2.7 GB.
- API: images with too many pixels (decompression bombs) are rejected with 413 instead of a 500.
- `predict.py`: exit code 2 when no verdict is possible (nothing readable, or no threshold) instead of
  reporting "all OK"; empty threshold column instead of "None"; files are closed (Windows).
- `predict.py`: errors exit with 2, not with Python's default 1, which here means "defect found"; with `--out`
  inside `--input` a second run no longer analyses the heatmaps of the first one (and reports them as
  defects); `part.jpg` and `part.png` no longer overwrite each other's heatmap.
- Windows: text files are read and written as UTF-8. With a Turkish code page `make_figures.py` and
  `deploy_space.py` crashed on characters it lacks.
- Demo: examples whose category has no model are hidden.
- Packaging: SPDX license field (the table form stops working with setuptools in February 2027);
  Python 3.11+ (3.10 is end-of-life); Docker image includes the ImageNet weights; ruff pinned in CI.
- CI: actions that run on Node 24 (GitHub removed Node 20 from its runners in September 2026) and a Windows job.
- Colab notebook: download and extraction are atomic, so an interrupted session can no longer leave a
  truncated archive or a half-extracted dataset that later runs would silently use.
- Figure script tolerates partially finished studies.

**Engineering**
- Channel reduction written as an exact matrix form of adaptive average pooling (ONNX-exportable,
  bit-identical results on existing checkpoints).
- Test suite split by area and grown from 17 to 105 tests (calibration, perturbations, CLI tools,
  API, ONNX parity, FAISS search, reference checks for Eq. 7 and AUPRO, regression tests for every fix).
- CI builds the Docker image and calls every API endpoint inside the container.

## 1.1.0

- Image-score re-weighting from the paper (Eq. 7), AUPRO metric, success and failure panels.
- `patchcore/inference.py`, safe checkpoint loading (`weights_only=True`), backward compatibility
  with 1.0 checkpoints.
- `pyproject.toml`, ruff, CI on Python 3.10 and 3.12, README figures, Hugging Face Space deployment.

## 1.0.0

- PatchCore from scratch: WideResNet-50 features, greedy coreset, nearest-neighbour scoring.
- Full MVTec AD benchmark on Colab: 98.7 % image AUROC, 97.9 % pixel AUROC (paper: 99.0 / 98.1).
- Gradio demo, tests on synthetic data, CI.
