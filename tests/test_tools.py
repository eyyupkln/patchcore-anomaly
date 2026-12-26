"""The command-line tools and scripts, run as a user would run them."""
from __future__ import annotations

import csv
import json
import shutil

import pytest
from conftest import ROOT, SIZE, run

from patchcore import PatchCore


def train(data, out, *options):
    done = run("train.py", "--data-root", data, "--category", "widget", "--backbone", "resnet18", "--random-init",
               "--image-size", SIZE, "--crop-size", SIZE, "--out-dir", out, "--num-workers", 0, "--device", "cpu",
               *options)
    assert done.returncode == 0, done.stderr
    return out / "widget.pt"


@pytest.fixture(scope="module")
def trained(fake_mvtec, tmp_path_factory):
    return train(fake_mvtec, tmp_path_factory.mktemp("trained"))


def predict(model, pictures, out, *options):
    """Exit code, output, and the verdict on every picture."""
    done = run("predict.py", "--model", model, "--input", pictures, "--out", out, "--device", "cpu", *options)
    table = out / "predictions.csv"
    rows = csv.DictReader(table.read_text(encoding="utf-8").splitlines()) if table.exists() else []
    return done.returncode, done.stdout + done.stderr, {row["file"]: row["verdict"] for row in rows}


def test_evaluate_reports_numbers_that_can_be_checked(fake_mvtec, trained, tmp_path):
    before = trained.read_bytes()
    done = run("evaluate.py", "--data-root", fake_mvtec, "--category", "widget", "--model-dir", trained.parent,
               "--results-dir", tmp_path, "--bootstrap", 100, "--num-workers", 0, "--device", "cpu")
    assert done.returncode == 0, done.stderr
    assert trained.read_bytes() == before  # looking at the test set must not change the model
    result = json.loads((tmp_path / "widget.json").read_text(encoding="utf-8"))
    point = result["calibrated"]
    assert result["image_auroc"] == 1.0 and point["threshold"] == PatchCore.load(trained, device="cpu").config.threshold
    rejected = [name for name, score in result["scores"].items() if score >= point["threshold"]]
    assert len(result["scores"]) == 8 and len(rejected) == point["tp"] + point["fp"] and point["tp"] == 4
    assert "| widget | 1.000 |" in (tmp_path / "RESULTS.md").read_text(encoding="utf-8")
    assert len(list((tmp_path / "widget").rglob("*.jpg"))) == 10  # pictures of 6 clear and 4 hard cases


def test_predict_exit_code_tells_whether_every_part_is_fine(fake_mvtec, trained, tmp_path):
    test = fake_mvtec / "widget" / "test"
    code, _, verdicts = predict(trained, test / "good" / "000.png", tmp_path / "good")
    assert code == 0 and verdicts == {"000.png": "OK"}
    code, _, verdicts = predict(trained, test, tmp_path / "all", "--heatmaps")
    assert code == 1 and sorted(verdicts) == [f"{kind}/00{i}.png" for kind in ("good", "scratch") for i in range(4)]
    assert all(verdict == "DEFECT" for name, verdict in verdicts.items() if name.startswith("scratch"))
    assert len(list((tmp_path / "all" / "heatmaps").rglob("*.png"))) == 8


def test_predict_never_calls_a_part_fine_that_nobody_looked_at(fake_mvtec, trained, tmp_path):
    good, pictures = fake_mvtec / "widget" / "test" / "good" / "000.png", tmp_path / "pictures"
    pictures.mkdir()
    (pictures / "a.png").write_bytes(good.read_bytes()[:2000])  # damaged
    shutil.copy(good, pictures / "b_测试.png")  # not in the code page of the console
    code, output, verdicts = predict(trained, pictures, tmp_path / "damaged")
    assert code == 2 and verdicts == {"a.png": "SKIPPED", "b_测试.png": "OK"}, output
    assert predict(pictures / "a.png", good, tmp_path / "no_model")[0] == 2
    # Three pictures are too few to calibrate a threshold: there are scores, but no verdicts.
    code, _, verdicts = predict(train(fake_mvtec, tmp_path, "--max-train-images", 3), good, tmp_path / "few")
    assert code == 2 and verdicts == {"000.png": ""}


def test_faiss_finds_the_defects_too_and_a_misspelt_setting_is_an_error(fake_mvtec, trained, tmp_path):
    pytest.importorskip("faiss")
    pictures, search = fake_mvtec / "widget" / "test" / "scratch", ["--search", "faiss-ivf", "--search-param"]
    code, _, verdicts = predict(trained, pictures, tmp_path / "right", *search, "nprobe=4")
    assert code == 1 and list(verdicts.values()) == 4 * ["DEFECT"]
    code, output, _ = predict(trained, pictures, tmp_path / "wrong", *search, "nprob=4")
    assert code == 2 and "has no parameter 'nprob'" in output and "Traceback" not in output


def test_readme_numbers_can_be_rebuilt_from_the_published_results(tmp_path):
    shutil.copytree(ROOT / "results", tmp_path / "results")
    (tmp_path / "results" / "SUMMARY.md").unlink()
    done = run("scripts/make_figures.py", "--results", tmp_path / "results", "--out", tmp_path / "assets")
    assert done.returncode == 0, done.stderr
    summary = (tmp_path / "results" / "SUMMARY.md").read_text(encoding="utf-8")
    assert "**98.9** (98.5–99.4) | 98.1 | 92.6 | 89.1 | 4.7" in summary
    assert len(list((tmp_path / "assets").glob("*.png"))) == 6
