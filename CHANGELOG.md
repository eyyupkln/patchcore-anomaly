# Changelog

## 1.3.0

**New**
- Web page (`docs/`, for GitHub Pages): inspect parts of all 15 products live in the browser, draw a defect, change focus and
  light, see which remembered patch every spot is compared with, and go through the results of the full models. Backbone,
  search and scoring run as one ONNX graph, exported with `scripts/export_web.py`; the scores agree with those of
  `evaluate.py` to about 0.1 %.
- `uvicorn api:app` serves the same page with the full models of the folder `models/`, also with those of your own products.
- `notebooks/live_models_on_colab.ipynb` trains the small models of the page in about half an hour. They catch 960 of the
  1,258 defects and reject 9 of the 467 good parts; the full ones catch 1,089 and reject 21.
- Drift warning: `predict.py`, the API and the web page report when nearly the whole picture looks unfamiliar (median
  patch distance above the 99th percentile of the held-out normal images). That points to the camera, the weak spot
  found in the 1.2 robustness study. Scores and verdicts stay the same.
- Pictures with too few pixels: enlarged, they are soft everywhere, so nearly every good part was rejected. With
  `relative=true` the API judges only what stands out from the rest of the picture, as the web page does. Of 45 good parts
  shrunk to 90 px, 17 are rejected instead of 42; 44 of 45 clear defects are caught.
- The web page cuts off the frame that a screenshot of a photo often has. The model would mark it as a defect, because
  nothing like it was in the training pictures.
- `train.py --full-image` inspects the whole picture. The paper's central crop sees 77 % of a square picture but only
  43 % of a 16:9 one, and a defect outside it can never be found.
- Results are drawn on the photo in its own colours, with a line around the detected area, instead of under a rainbow
  heatmap that hid the defect.
- `scripts/prepare_hazelnut.py` downloads a small open dataset (6 MB), enough to try the whole project in a few minutes
  without registration or a GPU.
- `evaluate.py` writes the score of every test image into its result file, so that others can check the numbers.

**Changed**
- `results/` holds the published numbers, one file per study, and `python scripts/make_figures.py` rebuilds the charts and
  tables of the README from them. `evaluate.py` writes to `runs/` now.
- The coreset selection is 5 times faster on a CPU and never picks a patch twice when many are identical, as in an empty
  background. Training holds the features in memory once instead of twice.
- The package no longer needs matplotlib; only the script for the README charts does.
- Shorter test suite: 33 tests instead of 105.

**Fixed** (none of this affects the published results)
- `evaluate.py --num-neighbors` judged the new scores by a threshold that was calibrated on other ones.
- Impossible settings, e.g. `--calibration-quantile 99`, are rejected at once instead of after minutes, or never.
- Only `train/good` is learned. Pictures in other folders of `train/` used to be added to the memory bank.
- `predict.py` stopped halfway at a file name with letters that the Windows code page lacks.
- Training pictures may be JPG, BMP, TIFF or WebP, not only PNG.

**Removed**
- The Gradio demo and its deployment to Hugging Face. The web page does the same in any browser, and Gradio Spaces need a
  paid plan by now.
- `requirements.txt`: it repeated the dependencies of `pyproject.toml`.

Checkpoints of older versions keep working; they give no drift warning until they are trained again.

## 1.2.0

**Results** (full MVTec AD run on a Colab T4)
- 98.9 % image AUROC, 98.1 % pixel AUROC and 92.6 % AUPRO (1.0: 98.7 % and 97.9 %; the paper: 99.0 %, 98.1 % and
  93.5 %). At the threshold calibrated without defects: 89.1 % of the defects caught, 4.7 % false alarms.
- What did not work as hoped is documented as well: re-weighting (Eq. 7) brings nothing here, the 1 % false-alarm
  target is missed on carpet and leather, and a slight blur, noise or JPEG compression breaks the threshold.

**Honest evaluation**
- The OK/DEFECT threshold is calibrated on the *normal training images only* (5-fold, out-of-fold, 99th percentile). No
  test image and no defect is used to build or tune a model, and `evaluate.py` no longer changes the checkpoint.
- Recall, false-alarm rate, precision and F1 at that threshold, and 95 % bootstrap confidence intervals for the image
  AUROC. F1-max stays only as a clearly labelled oracle.

**Closer to the published method**
- layer2 and layer3 contribute 512 dimensions each, as in the authors' code. Before, layer2 was left with a third of the
  vector. AUPRO rises by 1.7 points and image AUROC by 0.24 (screw: 96.0 to 98.3).

**New studies**
- Data efficiency with 1 to 50 normal images, and robustness to brightness, blur, noise, rotation and JPEG compression.

**Using the model**
- `predict.py` scans a folder and writes a CSV; `api.py` is a FastAPI service with upload limits and a Docker image.
- ONNX export of the feature extractor and an ONNX Runtime predictor.
- Faster CPU search with FAISS (`--search faiss-ivf`). On all of MVTec AD only IVF keeps the accuracy, HNSW does not.

**Fixed**
- Robustness corruptions were applied before the resize to 256 px, which averaged most of them away.
- 16-bit images were clipped to white, float images were truncated to black, and phone photos were read sideways.
- `ms / image` included the warm-up of the process, about half of the 1.0 values.
- API: listing the categories loaded every model, and several requests at once right after a start broke the service
  until a restart. All models share one backbone now, so a further product costs 64 MB instead of about 190 MB.
- Damaged, huge or extremely long pictures are refused, or skipped and reported, instead of ending in a crash.
- `predict.py` exits with 2 when a verdict is missing, and never with "all OK" or "defect found" by mistake.
- A defective test image without a ground-truth mask is an error instead of silently counting as defect-free.

## 1.1.0

- Image-score re-weighting from the paper (Eq. 7), AUPRO metric, success and failure panels.
- Safe checkpoint loading (`weights_only=True`), `pyproject.toml`, ruff, README figures.

## 1.0.0

- PatchCore from scratch: WideResNet-50 features, greedy coreset, nearest-neighbour scoring.
- Full MVTec AD benchmark on Colab: 98.7 % image AUROC, 97.9 % pixel AUROC (paper: 99.0 / 98.1).
- Gradio demo, tests on synthetic data, CI.
