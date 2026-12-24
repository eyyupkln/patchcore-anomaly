"""End-to-end tests of the command-line tools on the synthetic dataset."""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
import time

import pytest
from conftest import SIZE, damaged_png, run
from PIL import Image

from patchcore import PatchCore
from patchcore.inference import analyze

COMMON = ["--num-workers", "0", "--device", "cpu"]


@pytest.fixture(scope="module")
def trained(fake_mvtec, tmp_path_factory):
    models = tmp_path_factory.mktemp("cli_models")
    proc = run("train.py", "--data-root", str(fake_mvtec), "--category", "widget", "--backbone", "resnet18",
               "--random-init", "--image-size", str(SIZE), "--crop-size", str(SIZE), "--out-dir", str(models), *COMMON)
    assert proc.returncode == 0, proc.stderr
    return models


def test_train_calibrates_a_threshold(trained):
    model = PatchCore.load(trained / "widget.pt", device="cpu")
    assert model.is_calibrated and model.config.extra["n_train"] == 10


def test_evaluate_reports_honest_and_oracle_metrics_without_touching_the_model(fake_mvtec, trained, tmp_path):
    ckpt = trained / "widget.pt"
    before = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    proc = run("evaluate.py", "--data-root", str(fake_mvtec), "--category", "widget", "--model-dir", str(trained),
               "--results-dir", str(tmp_path), "--bootstrap", "200", *COMMON)
    assert proc.returncode == 0, proc.stderr
    assert hashlib.sha256(ckpt.read_bytes()).hexdigest() == before  # evaluation never changes the model

    r = json.loads((tmp_path / "widget.json").read_text(encoding="utf-8"))
    assert r["schema"] == 2 and r["perturbation"] is None
    assert r["image_auroc"] == 1.0 and 0.0 <= r["aupro"] <= 1.0
    cal = r["calibrated"]
    assert cal["tp"] + cal["fn"] == 4 and cal["tn"] + cal["fp"] == 4
    assert cal["threshold"] == PatchCore.load(ckpt, device="cpu").config.threshold
    assert r["f1_max"] == 1.0 and len(r["image_auroc_bootstrap"]) == 200
    assert (tmp_path / "RESULTS.md").exists()
    assert any((tmp_path / "widget" / "examples").glob("*.jpg"))
    assert any((tmp_path / "widget" / "failures").glob("hard_defect1_*.jpg"))


def test_evaluate_with_perturbation(fake_mvtec, trained, tmp_path):
    proc = run("evaluate.py", "--data-root", str(fake_mvtec), "--category", "widget", "--model-dir", str(trained),
               "--results-dir", str(tmp_path), "--perturb", "blur", "--level", "2.0", "--n-examples", "0",
               "--n-failures", "0", *COMMON)
    assert proc.returncode == 0, proc.stderr
    r = json.loads((tmp_path / "widget.json").read_text(encoding="utf-8"))
    assert r["perturbation"] == {"kind": "blur", "level": 2.0}
    assert not (tmp_path / "widget").exists()  # no panels requested


def test_evaluate_rejects_half_specified_perturbation(fake_mvtec, trained, tmp_path):
    proc = run("evaluate.py", "--data-root", str(fake_mvtec), "--model-dir", str(trained), "--perturb", "blur")
    assert proc.returncode != 0 and "--level" in proc.stderr


def test_few_shot_training_uses_the_requested_number_of_images(fake_mvtec, tmp_path):
    proc = run("train.py", "--data-root", str(fake_mvtec), "--category", "widget", "--backbone", "resnet18",
               "--random-init", "--image-size", str(SIZE), "--crop-size", str(SIZE), "--max-train-images", "3",
               "--calibration-folds", "0", "--out-dir", str(tmp_path), *COMMON)
    assert proc.returncode == 0, proc.stderr
    model = PatchCore.load(tmp_path / "widget.pt", device="cpu")
    assert model.config.extra["n_train"] == 3 and not model.is_calibrated


def test_predict_cli_writes_csv_and_heatmaps(fake_mvtec, trained, tmp_path):
    images = fake_mvtec / "widget" / "test"
    proc = run("predict.py", "--model", str(trained / "widget.pt"), "--input", str(images), "--out", str(tmp_path),
               "--heatmaps", "--device", "cpu")
    assert proc.returncode == 1, proc.stderr  # defects present -> non-zero exit code
    with open(tmp_path / "predictions.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8
    assert all(float(r["threshold"]) > 0 for r in rows)
    verdicts = {r["file"]: r["verdict"] for r in rows}
    assert all(v == "DEFECT" for f, v in verdicts.items() if f.startswith("scratch/"))
    assert len(list((tmp_path / "heatmaps").rglob("*.png"))) == 8


def test_predict_cli_exit_code_zero_when_all_ok(fake_mvtec, trained, tmp_path):
    proc = run("predict.py", "--model", str(trained / "widget.pt"), "--input",
               str(fake_mvtec / "widget" / "test" / "good" / "000.png"), "--out", str(tmp_path), "--device", "cpu")
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_analyze_single_non_square_image(fitted, fake_mvtec):
    img = Image.open(next((fake_mvtec / "widget" / "test" / "scratch").glob("*.png")))
    result = analyze(fitted, img.resize((160, 120)))
    assert result.image.shape == (SIZE, SIZE, 3) and result.heatmap.shape == (SIZE, SIZE, 3)
    assert result.anomaly_map.shape == (SIZE, SIZE)
    assert result.is_defect is True


# ------------------------------------------------------------------ regression tests (1.2 review)
def test_predict_cli_skips_a_damaged_file_and_exits_with_2(fake_mvtec, trained, tmp_path):
    """It must neither stop the scan nor let the folder pass as "all OK"."""
    images, good = tmp_path / "in", fake_mvtec / "widget" / "test" / "good" / "000.png"
    images.mkdir()
    shutil.copy(good, images / "a.png")
    (images / "b.png").write_bytes(damaged_png(good))
    shutil.copy(good, images / "c.png")
    proc = run("predict.py", "--model", str(trained / "widget.pt"), "--input", str(images), "--out",
               str(tmp_path / "out"), "--device", "cpu")
    assert proc.returncode == 2 and "1 skipped" in proc.stdout, proc.stderr
    with open(tmp_path / "out" / "predictions.csv", encoding="utf-8") as f:
        assert [r["verdict"] for r in csv.DictReader(f)] == ["OK", "SKIPPED", "OK"]


@pytest.mark.parametrize("content", [None, b"not a checkpoint"])
def test_predict_cli_error_is_never_mistaken_for_a_defect(fake_mvtec, tmp_path, content):
    """An uncaught Python exception exits with 1, which here means "defect found"."""
    model = tmp_path / "model.pt"
    if content is not None:
        model.write_bytes(content)
    proc = run("predict.py", "--model", str(model), "--input", str(fake_mvtec / "widget" / "test"), "--out",
               str(tmp_path / "out"), "--device", "cpu")
    assert proc.returncode == 2 and proc.stderr


def test_predict_cli_does_not_analyse_its_own_heatmaps(fake_mvtec, trained, tmp_path):
    """With --out inside --input, every further run found more "defects": the overlays of the last one."""
    images = tmp_path / "in"
    shutil.copytree(fake_mvtec / "widget" / "test" / "good", images)
    for _ in range(2):
        proc = run("predict.py", "--model", str(trained / "widget.pt"), "--input", str(images), "--out",
                   str(images / "predictions"), "--heatmaps", "--device", "cpu")
        assert proc.returncode == 0 and "4 images analysed" in proc.stdout, proc.stdout + proc.stderr


def test_predict_cli_keeps_one_heatmap_per_image(fake_mvtec, trained, tmp_path):
    images, out = tmp_path / "in", tmp_path / "out"
    images.mkdir()
    with Image.open(fake_mvtec / "widget" / "test" / "good" / "000.png") as im:
        im.save(images / "part.png")
        im.save(images / "part.bmp")
        im.save(images / "other.png")
    run("predict.py", "--model", str(trained / "widget.pt"), "--input", str(images), "--out", str(out),
        "--heatmaps", "--device", "cpu")
    assert sorted(p.name for p in (out / "heatmaps").iterdir()) == ["other.png", "part_bmp.png", "part_png.png"]


def test_latency_does_not_include_the_warm_up(fake_mvtec, trained, tmp_path, monkeypatch):
    """The first call of a process is slow (CUDA kernels, allocations); it must not count as inference time."""
    import evaluate

    original, calls = PatchCore.predict_detailed, []

    def slow_first_call(self, images):
        if not calls:
            time.sleep(3)
        calls.append(len(images))
        return original(self, images)

    monkeypatch.setattr(PatchCore, "predict_detailed", slow_first_call)
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--data-root", str(fake_mvtec), "--category", "widget",
                                      "--model-dir", str(trained), "--results-dir", str(tmp_path), "--n-examples", "0",
                                      "--n-failures", "0", *COMMON])
    result = evaluate.evaluate_category(evaluate.parse_args(), "widget")
    assert sum(calls[1:]) == result["n_test"] == 8
    assert result["ms_per_image"] * result["n_test"] < 3000


def test_predict_cli_without_threshold_leaves_verdicts_empty(fake_mvtec, tmp_path):
    models = tmp_path / "m"
    proc = run("train.py", "--data-root", str(fake_mvtec), "--category", "widget", "--backbone", "resnet18",
               "--random-init", "--image-size", str(SIZE), "--crop-size", str(SIZE), "--calibration-folds", "0",
               "--out-dir", str(models), *COMMON)
    assert proc.returncode == 0, proc.stderr
    proc = run("predict.py", "--model", str(models / "widget.pt"), "--input", str(fake_mvtec / "widget" / "test"),
               "--out", str(tmp_path / "out"), "--device", "cpu")
    assert proc.returncode == 2  # scores but no verdict: never report "all OK"
    with open(tmp_path / "out" / "predictions.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert all(r["threshold"] == "" and r["verdict"] == "" for r in rows)


def test_evaluate_with_faiss_search_matches_exact(fake_mvtec, trained, tmp_path):
    pytest.importorskip("faiss")
    out = {}
    for name, extra in [("exact", []), ("hnsw", ["--search", "faiss-hnsw", "--search-param", "ef_search=128"])]:
        proc = run("evaluate.py", "--data-root", str(fake_mvtec), "--category", "widget", "--model-dir", str(trained),
                   "--results-dir", str(tmp_path / name), "--n-examples", "0", "--n-failures", "0", *extra, *COMMON)
        assert proc.returncode == 0, proc.stderr
        out[name] = json.loads((tmp_path / name / "widget.json").read_text(encoding="utf-8"))
    assert out["hnsw"]["search"] == "faiss-hnsw" and out["hnsw"]["search_params"] == {"ef_search": 128}
    assert out["hnsw"]["image_auroc"] == out["exact"]["image_auroc"]
    assert out["hnsw"]["calibrated"]["fpr"] == out["exact"]["calibrated"]["fpr"]


def test_bad_search_parameters_are_a_usage_error_not_a_crash(trained, tmp_path):
    predict = ["predict.py", "--model", str(trained / "widget.pt"), "--input", str(tmp_path)]
    evaluate = ["evaluate.py", "--model-dir", str(trained), "--category", "widget"]
    for cli, extra, message in [
        (predict, ["--search", "faiss-hnsw", "--search-param", "ef=64"], "has no parameter 'ef'"),  # typo
        (predict, ["--search-param", "ef_search=64"], "--search-param needs --search"),
        (predict, ["--search", "faiss-ivf", "--search-param", "nprobe"], "name=integer"),
        (evaluate, ["--search", "exact", "--search-param", "nprobe=4"], "has no parameter 'nprobe'"),
    ]:
        proc = run(*cli, *extra)
        assert proc.returncode == 2 and message in proc.stderr and "Traceback" not in proc.stderr, proc.stderr
