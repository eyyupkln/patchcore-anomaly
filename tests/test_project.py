"""Checks on the parts of the project that are not library code: version, notebook, figure script."""
from __future__ import annotations

import json
import re

from conftest import ROOT, run

import patchcore


def test_package_version_matches_pyproject():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'^version = "([^"]+)"', pyproject, re.M).group(1) == patchcore.__version__


def test_notebook_code_cells_compile():
    """Shell (!) and magic (%) lines are replaced by `pass`; everything else must be valid Python."""
    nb = json.loads((ROOT / "notebooks" / "run_on_colab.ipynb").read_text(encoding="utf-8"))
    for i, cell in enumerate(c for c in nb["cells"] if c["cell_type"] == "code"):
        lines = []
        for line in "".join(cell["source"]).splitlines():
            body = line.lstrip()
            lines.append(line[: len(line) - len(body)] + "pass" if body.startswith(("!", "%")) else line)
        compile("\n".join(lines), f"notebook code cell {i}", "exec")


def test_space_build_is_complete(model_dir, tmp_path):
    out = tmp_path / "space"
    proc = run("scripts/deploy_space.py", "--repo-id", "someone/demo", "--models-dir", str(model_dir),
               "--build-dir", str(out), "--sdk-version", "6.0.0", "--dry-run")
    assert proc.returncode == 0, proc.stderr
    assert {"app.py", "patchcore", "models", "requirements.txt", "README.md"} <= {p.name for p in out.iterdir()}
    card = (out / "README.md").read_text(encoding="utf-8")
    assert card.startswith("---\ntitle: ") and "sdk_version: 6.0.0" in card
    assert "Categories in this demo: widget" in card


def _result(category: str, image: float, **extra) -> dict:
    return {"schema": 2, "category": category, "image_auroc": image, "image_auroc_max": image - 0.01,
            "image_auroc_ci95": [image - 0.02, min(1.0, image + 0.01)], "pixel_auroc": 0.97, "aupro": 0.9,
            "calibrated": {"recall": 0.9, "fpr": 0.02}, "f1_max": 0.95, "ms_per_image": 30.0,
            "memory_bank_mb": 40.0, "num_neighbors": 9, "n_train": 200,
            "image_auroc_bootstrap": [image] * 10, **extra}


def test_make_figures_handles_partial_studies(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    for cat, auc in [("bottle", 1.0), ("screw", 0.95)]:
        (results / f"{cat}.json").write_text(json.dumps(_result(cat, auc)))
    (results / "benchmark_cpu.json").write_text("{}")  # unrelated JSON in the same folder must be ignored
    fewshot = tmp_path / "fewshot"
    for n, cats in [(1, ["bottle", "screw"]), (5, ["bottle"]), (10, [])]:  # interrupted study
        d = fewshot / f"n{n}" / "results"
        d.mkdir(parents=True)
        for cat in cats:
            (d / f"{cat}.json").write_text(json.dumps(_result(cat, 0.8)))
    rob = tmp_path / "robustness" / "blur_2" / "results"
    rob.mkdir(parents=True)
    (rob / "screw.json").write_text(json.dumps(_result("screw", 0.9, perturbation={"kind": "blur", "level": 2.0})))

    search = tmp_path / "search" / "faiss_hnsw" / "results"
    search.mkdir(parents=True)
    (search / "bottle.json").write_text(json.dumps(_result("bottle", 0.99, search="faiss-hnsw",
                                                          search_params={"ef_search": 32})))

    proc = run("scripts/make_figures.py", "--results", str(results), "--ablation", str(tmp_path / "none"),
               "--fewshot", str(fewshot), "--robustness", str(tmp_path / "robustness"),
               "--search", str(tmp_path / "search"), "--out", str(tmp_path / "assets"))
    assert proc.returncode == 0, proc.stderr
    for name in ["per_category.png", "per_category_dark.png", "fewshot.png", "robustness.png"]:
        assert (tmp_path / "assets" / name).exists()
    summary = (results / "SUMMARY.md").read_text(encoding="utf-8")
    assert "Data efficiency" in summary and "Robustness" in summary
    assert "faiss-hnsw (ef_search=32)" in summary
