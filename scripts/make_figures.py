"""Build the README figures and a markdown summary from evaluate.py outputs.

    python scripts/make_figures.py --results results --ablation ablation \\
        --fewshot fewshot --robustness robustness --search search --out assets

Every input folder except --results is optional; missing studies are skipped.
Produces (each chart in a light and a dark variant for GitHub's themes):
    assets/per_category[_dark].png   image vs pixel AUROC per category, 95 % CI
    assets/ablation[_dark].png       accuracy vs inference time per configuration
    assets/fewshot[_dark].png        accuracy vs number of normal training images
    assets/robustness[_dark].png     accuracy and false alarms under image corruptions
    assets/demo.jpg                  confident detections on several categories
    assets/failures.jpg              hardest cases of the weakest categories
    results/SUMMARY.md               markdown tables to paste into the README
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from patchcore.perturb import PERTURBATIONS  # noqa: E402

# Paper numbers (Roth et al. 2022, MVTec AD means): image AUROC, pixel AUROC, PRO.
PAPER = {
    "PatchCore-1% (paper)": (99.0, 98.0, 93.1),
    "PatchCore-10% (paper)": (99.0, 98.1, 93.5),
    "PatchCore-25% (paper)": (99.1, 98.1, 93.4),
}
# Ablation sub-folders written by the Colab notebook -> display names.
ABLATIONS = {
    "concat_layers": "layers concatenated",
    "coreset_1pct": "1% coreset",
    "coreset_25pct": "25% coreset",
    "resnet18": "ResNet-18 backbone",
}
DEMO_CATEGORIES = ["bottle", "hazelnut", "screw", "carpet", "metal_nut", "wood", "cable", "tile"]

THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  s1="#257de0", s2="#f47230", context="#b3b3b3", mild="#84b9f3", strong="#1b64be"),
    "dark": dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
                 s1="#338ced", s2="#e76624", context="#5c5c5c", mild="#1b64be", strong="#84b9f3"),
}


# ------------------------------------------------------------------------------ data
def load_rows(results_dir: Path) -> list[dict]:
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(results_dir).glob("*.json"))]
    return [r for r in rows if "category" in r]


def clean(values) -> list[float]:
    return [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]


def mean_of(values) -> float | None:
    vals = clean(values)
    return sum(vals) / len(vals) if vals else None


def cal(r: dict, key: str) -> float | None:
    return None if r.get("calibrated") is None else r["calibrated"][key]


def mean_ci(rows: list[dict]) -> tuple[float, float] | None:
    """95 % CI of the mean image AUROC from the per-category bootstrap draws."""
    draws = [r.get("image_auroc_bootstrap") or [] for r in rows]
    n = min((len(d) for d in draws), default=0)
    if n == 0:
        return None
    means = np.mean([d[:n] for d in draws], axis=0)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def pct(value: float | None, digits: int = 1) -> str:
    return "–" if value is None else f"{100 * value:.{digits}f}"


def summarize(name: str, rows: list[dict], score_key: str = "image_auroc") -> dict:
    return {
        "name": name,
        "image": mean_of(r.get(score_key) for r in rows),
        "pixel": mean_of(r.get("pixel_auroc") for r in rows),
        "aupro": mean_of(r.get("aupro") for r in rows),
        "ms": mean_of(r.get("ms_per_image") for r in rows),
        "mb": mean_of(r.get("memory_bank_mb") for r in rows),
    }


# ---------------------------------------------------------------------------- styling
def style_axes(ax, t: dict) -> None:
    ax.set_facecolor(t["surface"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(t["axis"])
        ax.spines[side].set_linewidth(1)
    ax.tick_params(colors=t["ink2"], labelsize=9, length=0, pad=6)
    ax.grid(True, color=t["grid"], linewidth=1, linestyle="-")
    ax.set_axisbelow(True)


def legend(ax, t: dict, **kwargs) -> None:
    leg = ax.legend(frameon=False, fontsize=8.5, handletextpad=0.4, columnspacing=1.4, **kwargs)
    for text in leg.get_texts():
        text.set_color(t["ink2"])


def save(fig, path: Path, t: dict) -> None:
    fig.savefig(path, dpi=200, facecolor=t["surface"], bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", path)


def both_themes(draw, out: Path, name: str, *args) -> None:
    for theme in THEMES:
        draw(*args, out / f"{name}{'' if theme == 'light' else '_dark'}.png", theme)


# ----------------------------------------------------------------------------- charts
def per_category_chart(rows: list[dict], out: Path, theme: str) -> None:
    t = THEMES[theme]
    rows = sorted(rows, key=lambda r: r["image_auroc"])  # weakest at the bottom
    names = [r["category"].replace("_", " ") for r in rows]
    y = list(range(len(rows)))
    fig, ax = plt.subplots(figsize=(7.2, 5.6), facecolor=t["surface"])
    style_axes(ax, t)
    ax.grid(axis="y", visible=False)

    paper_image = PAPER["PatchCore-10% (paper)"][0]
    ax.axvline(paper_image, color=t["ink2"], linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
    ax.set_ylim(-1.2, len(rows) - 0.5)  # room under the last row for the reference label
    ax.annotate(f"paper mean, image AUROC {paper_image:.1f}", xy=(paper_image, -0.85),
                xytext=(-6, 0), textcoords="offset points", ha="right", va="center", fontsize=8,
                color=t["ink2"])

    for i, r in enumerate(rows):
        ci = r.get("image_auroc_ci95")
        if ci:  # 95 % bootstrap interval of the image AUROC
            ax.plot([100 * ci[0], 100 * ci[1]], [i, i], color=t["s1"], linewidth=1.5, alpha=0.55, zorder=2.5,
                    solid_capstyle="round")
    ax.scatter([100 * r["image_auroc"] for r in rows], y, s=60, marker="o", color=t["s1"],
               edgecolors=t["surface"], linewidths=2, zorder=3, label="Image AUROC, 95 % CI (is the part defective?)")
    ax.scatter([100 * r["pixel_auroc"] for r in rows], y, s=60, marker="D", color=t["s2"],
               edgecolors=t["surface"], linewidths=2, zorder=3, label="Pixel AUROC (where is the defect?)")

    ax.set_yticks(y, names, color=t["ink"], fontsize=9)
    lows = [min(r["image_auroc"], r["pixel_auroc"], (r.get("image_auroc_ci95") or [1])[0]) for r in rows]
    ax.set_xlim(math.floor(min(lows) * 100 - 0.5), 100.4)
    ax.set_xlabel("AUROC (%)", color=t["ink2"], fontsize=9)
    ax.set_title("PatchCore on MVTec AD — per category", loc="left", color=t["ink"], fontsize=12, pad=40)
    legend(ax, t, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, borderaxespad=0.2)
    save(fig, out, t)


def ablation_chart(points: list[dict], out: Path, theme: str) -> None:
    """Accuracy vs inference time; the default configuration is emphasised, the rest is context."""
    t = THEMES[theme]
    fig, ax = plt.subplots(figsize=(7.2, 4.2), facecolor=t["surface"])
    style_axes(ax, t)
    points = sorted(points, key=lambda p: not p.get("default", False))  # default is labelled first
    for p in points:
        is_default = p.get("default", False)
        ax.scatter(p["ms"], 100 * p["image"], s=90 if is_default else 60,
                   color=t["s1"] if is_default else t["context"], edgecolors=t["surface"], linewidths=2,
                   zorder=3)
    xs = [p["ms"] for p in points]
    ys = [100 * p["image"] for p in points]
    ax.set_xlim(0, max(xs) * 1.3)
    span = max(ys) - min(ys)
    ax.set_ylim(min(ys) - max(0.3, span * 0.3), max(ys) + max(0.3, span * 0.3))
    ax.set_xlabel("Inference time per image (ms, Tesla T4)", color=t["ink2"], fontsize=9)
    ax.set_ylabel("Mean image AUROC (%)", color=t["ink2"], fontsize=9)
    ax.set_title("Accuracy vs. speed across configurations", loc="left", color=t["ink"], fontsize=12, pad=10)
    place_labels(fig, ax, points, t)
    save(fig, out, t)


def place_labels(fig, ax, points: list[dict], t: dict) -> None:
    """Greedy label placement: first candidate position that overlaps no other label, point or edge."""
    from matplotlib.transforms import Bbox

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pad = 6  # display pixels around each marker
    marker_boxes = []
    for p in points:
        x, y = ax.transData.transform((p["ms"], 100 * p["image"]))
        marker_boxes.append(Bbox([[x - pad, y - pad], [x + pad, y + pad]]))
    candidates = [((10, 0), "left", "center"), ((-10, 0), "right", "center"), ((0, 10), "center", "bottom"),
                  ((0, -10), "center", "top"), ((8, 8), "left", "bottom"), ((8, -8), "left", "top"),
                  ((-8, 8), "right", "bottom"), ((-8, -8), "right", "top")]
    placed: list[Bbox] = []
    for i, p in enumerate(points):
        is_default = p.get("default", False)
        style = dict(textcoords="offset points", fontsize=9, color=t["ink"] if is_default else t["ink2"],
                     weight="bold" if is_default else "normal")
        for offset, ha, va in candidates:
            ann = ax.annotate(p["name"], xy=(p["ms"], 100 * p["image"]), xytext=offset, ha=ha, va=va, **style)
            box = ann.get_window_extent(renderer).expanded(1.04, 1.15)
            others = placed + [b for j, b in enumerate(marker_boxes) if j != i]
            inside = ax.bbox.contains(box.x0, box.y0) and ax.bbox.contains(box.x1, box.y1)
            if inside and not any(box.overlaps(o) for o in others):
                placed.append(box)
                break
            ann.remove()
        else:  # nothing fits: keep the first position rather than drop the label
            placed.append(ax.annotate(p["name"], xy=(p["ms"], 100 * p["image"]), xytext=candidates[0][0],
                                      ha="left", va="center", **style).get_window_extent(renderer))


def fewshot_chart(curves: dict[str, list[float | None]], sizes: list[str], out: Path, theme: str) -> None:
    """Image AUROC vs number of normal training images: categories as context, their mean emphasised."""
    t = THEMES[theme]
    fig, ax = plt.subplots(figsize=(7.2, 4.2), facecolor=t["surface"])
    style_axes(ax, t)
    x = list(range(len(sizes)))

    def present(values: list[float | None]) -> tuple[list[int], list[float]]:
        """Drop missing runs (e.g. an interrupted study) instead of failing on them."""
        pairs = [(k, 100 * v) for k, v in zip(x, values, strict=True) if v is not None]
        return [k for k, _ in pairs], [v for _, v in pairs]

    for i, values in enumerate(curves.values()):
        ax.plot(*present(values), color=t["context"], linewidth=1.5, zorder=2,
                label="individual categories" if i == 0 else None)
    mean_x, mean_y = present([mean_of([v[k] for v in curves.values()]) for k in x])
    ax.plot(mean_x, mean_y, color=t["s1"], linewidth=2.5, marker="o", markersize=7, markeredgecolor=t["surface"],
            markeredgewidth=2, zorder=3, label=f"mean of {len(curves)} categories")
    for k, v in zip(mean_x, mean_y, strict=True):
        ax.annotate(f"{v:.1f}", xy=(k, v), xytext=(0, 9), textcoords="offset points", ha="center",
                    fontsize=8, color=t["ink"])
    ax.set_xticks(x, sizes, color=t["ink2"])
    ax.set_xlabel("Normal training images per category", color=t["ink2"], fontsize=9)
    ax.set_ylabel("Image AUROC (%)", color=t["ink2"], fontsize=9)
    lo = min(100 * v for vals in curves.values() for v in vals if v is not None)
    ax.set_ylim(max(0, math.floor(lo - 3)), 101.2)
    ax.set_yticks([tick for tick in ax.get_yticks() if lo - 3 <= tick <= 100])
    ax.set_title("How many defect-free images are needed?", loc="left", color=t["ink"], fontsize=12, pad=28)
    legend(ax, t, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2)
    save(fig, out, t)


def robustness_chart(table: list[dict], clean_row: dict, out: Path, theme: str) -> None:
    """Two small multiples sharing the corruption axis: AUROC (ranking) and false alarms (threshold)."""
    t = THEMES[theme]
    kinds = list(dict.fromkeys(r["kind"] for r in table))
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 0.55 * len(kinds) + 1.9), facecolor=t["surface"], sharey=True)
    panels = [("image", "Image AUROC (%)", clean_row["image"]), ("fpr", "False alarms at calibrated threshold (%)",
                                                                  clean_row["fpr"])]
    for ax, (key, title, clean_value) in zip(axes, panels, strict=True):
        style_axes(ax, t)
        ax.grid(axis="y", visible=False)
        if clean_value is not None:
            ax.axvline(100 * clean_value, color=t["ink2"], linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
            ax.annotate("clean", xy=(100 * clean_value, -0.55), xytext=(4, 0),
                        textcoords="offset points", fontsize=8, color=t["ink2"], va="top")
        for severity, color, offset in (("mild", t["mild"], 0.12), ("strong", t["strong"], -0.12)):
            pts = [(100 * r[key], kinds.index(r["kind"]) + offset) for r in table
                   if r["severity"] == severity and r[key] is not None]
            if pts:
                ax.scatter(*zip(*pts, strict=True), s=60, color=color, edgecolors=t["surface"], linewidths=2,
                           zorder=3, label=f"{severity} corruption")
        ax.set_title(title, loc="left", color=t["ink"], fontsize=10, pad=8)
        ax.set_ylim(len(kinds) - 0.2, -0.6)  # inverted: first corruption on top, as in the table
    axes[0].set_yticks(range(len(kinds)), [PERTURBATIONS[k][1].split(" (")[0] for k in kinds], color=t["ink"],
                       fontsize=9)
    lo = min([100 * r["image"] for r in table if r["image"] is not None] + [100 * (clean_row["image"] or 1)])
    axes[0].set_xlim(math.floor(lo - 1), 100.5)
    axes[0].set_xticks([tick for tick in axes[0].get_xticks() if math.floor(lo - 1) <= tick <= 100])
    axes[1].set_xlim(0, 100)
    handles, labels = axes[0].get_legend_handles_labels()
    leg = fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.925), ncol=2, frameon=False,
                     fontsize=8.5, handletextpad=0.4, columnspacing=1.4)
    for text in leg.get_texts():
        text.set_color(t["ink2"])
    fig.suptitle("Robustness to image corruptions (threshold and model unchanged)", x=0.01, ha="left",
                 color=t["ink"], fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, out, t)


def panel_grid(items: list[tuple[str, Path]], out: Path, ncols: int = 2, width_px: int = 1200) -> None:
    """Tile evaluation panels (input | ground truth | heatmap) with a caption above each."""
    if not items:
        return
    nrows = math.ceil(len(items) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(9 * ncols, 3.55 * nrows), facecolor="white")
    axes = [axes] if nrows * ncols == 1 else list(getattr(axes, "flat", axes))
    for ax in axes:
        ax.axis("off")
    for ax, (caption, path) in zip(axes, items, strict=False):  # more axes than items when odd
        ax.imshow(mpimg.imread(path))
        ax.set_title(caption, fontsize=15, color="#191919", loc="left", pad=12)
    fig.tight_layout(h_pad=0.6, w_pad=0.6)
    fig.savefig(out.with_suffix(".png"), dpi=width_px / (9 * ncols), facecolor="white")
    plt.close(fig)
    try:  # JPEG keeps the README light; fall back to PNG if Pillow lacks JPEG support
        from PIL import Image

        Image.open(out.with_suffix(".png")).convert("RGB").save(out, quality=88)
        out.with_suffix(".png").unlink()
    except Exception:  # pragma: no cover
        pass
    print("wrote", out)


def first(folder: Path, prefix: str) -> Path | None:
    hits = sorted(folder.glob(f"{prefix}_*.jpg")) + sorted(folder.glob(f"{prefix}_*.png"))
    return hits[0] if hits else None


# ---------------------------------------------------------------------------- studies
def main_section(rows: list[dict]) -> list[str]:
    ci = mean_ci(rows)
    image = mean_of(r["image_auroc"] for r in rows)
    ci_txt = f" ({pct(ci[0])}–{pct(ci[1])})" if ci else ""
    recall, fpr = mean_of(cal(r, "recall") for r in rows), mean_of(cal(r, "fpr") for r in rows)
    p10 = PAPER["PatchCore-10% (paper)"]
    return [
        "## Main result (mean over categories)", "",
        "| | Image AUROC (95 % CI) | Pixel AUROC | AUPRO | Recall @ calibrated threshold | "
        "False alarms @ calibrated threshold | F1-max (oracle) |",
        "|---|---|---|---|---|---|---|",
        f"| **This implementation** | **{pct(image)}**{ci_txt} | {pct(mean_of(r['pixel_auroc'] for r in rows))} | "
        f"{pct(mean_of(r.get('aupro') for r in rows))} | {pct(recall)} | {pct(fpr)} | "
        f"{pct(mean_of(r.get('f1_max') for r in rows))} |",
        f"| *PatchCore-10% (paper)* | *{p10[0]:.1f}* | *{p10[1]:.1f}* | *{p10[2]:.1f}* (PRO) | – | – | – |", "",
    ]


def ablation_section(rows: list[dict], ablation_dir: Path, out: Path) -> list[str]:
    default = summarize("PatchCore-10% (this repo)", rows)
    summary = [default]
    if all("image_auroc_max" in r for r in rows) and any(r.get("num_neighbors", 1) > 1 for r in rows):
        summary.append(summarize("10%, without re-weighting", rows, "image_auroc_max"))
    for folder, name in ABLATIONS.items():
        ab_rows = load_rows(ablation_dir / folder / "results")
        if len(ab_rows) == len(rows):  # only complete runs
            summary.append(summarize(name, ab_rows))

    lines = ["## Ablations", "",
             "| Configuration | Image AUROC | Pixel AUROC | AUPRO | ms / image | Memory bank (MB) |",
             "|---|---|---|---|---|---|"]
    for s in summary:
        b = "**" if s is default else ""
        ms = "–" if s["ms"] is None else f"{s['ms']:.1f}"
        mb = "–" if s["mb"] is None else f"{s['mb']:.0f}"
        lines.append(f"| {b}{s['name']}{b} | {b}{pct(s['image'])}{b} | {pct(s['pixel'])} | {pct(s['aupro'])} | "
                     f"{ms} | {mb} |")
    for name, (img, pix, pro) in PAPER.items():
        lines.append(f"| *{name}* | *{img:.1f}* | *{pix:.1f}* | *{pro:.1f}* (PRO) | | |")
    lines.append("")

    plottable = [s for s in summary if s["ms"] is not None and s["image"] is not None]
    if len(plottable) >= 3 and default in plottable:
        points = []
        for s in plottable:
            p = {"name": s["name"].replace(" (this repo)", ""), "ms": s["ms"], "image": s["image"]}
            if s is default:
                p.update(default=True, name="default: 10% coreset, re-weighted")
            points.append(p)
        both_themes(ablation_chart, out, "ablation", points)
    return lines


def fewshot_section(rows: list[dict], fewshot_dir: Path, out: Path) -> list[str]:
    runs = sorted((int(d.name[1:]), d) for d in fewshot_dir.glob("n*") if d.name[1:].isdigit())
    if not runs:
        return []
    by_size = {n: {r["category"]: r["image_auroc"] for r in load_rows(d / "results")} for n, d in runs}
    categories = sorted(set().union(*[set(v) for v in by_size.values()]))
    full = {r["category"]: r["image_auroc"] for r in rows}
    sizes = [str(n) for n, _ in runs] + ["all"]
    curves = {c: [by_size[n].get(c) for n, _ in runs] + [full.get(c)] for c in categories}
    both_themes(fewshot_chart, out, "fewshot", curves, sizes)

    train_counts = [r.get("n_train") for r in rows if r["category"] in categories and r.get("n_train")]
    all_label = f"all (~{int(np.mean(train_counts))})" if train_counts else "all"
    lines = ["## Data efficiency (image AUROC, %)", "",
             "| Category | " + " | ".join(sizes[:-1] + [all_label]) + " |", "|---" * (len(sizes) + 1) + "|"]
    for c in categories:
        lines.append(f"| {c} | " + " | ".join(pct(v) for v in curves[c]) + " |")
    means = [mean_of(curves[c][k] for c in categories) for k in range(len(sizes))]
    lines.append("| **mean** | " + " | ".join(f"**{pct(v)}**" for v in means) + " |")
    lines.append("")
    return lines


def robustness_section(rows: list[dict], robustness_dir: Path, out: Path) -> list[str]:
    table = []
    for d in sorted(robustness_dir.glob("*_*")):
        rob_rows = load_rows(d / "results")
        if not rob_rows or rob_rows[0].get("perturbation") is None:
            continue
        kind, level = rob_rows[0]["perturbation"]["kind"], rob_rows[0]["perturbation"]["level"]
        levels = PERTURBATIONS[kind][0]
        severity = "mild" if np.isclose(level, levels[0]) else "strong"
        table.append({"kind": kind, "level": level, "severity": severity,
                      "categories": {r["category"] for r in rob_rows},
                      "image": mean_of(r["image_auroc"] for r in rob_rows),
                      "pixel": mean_of(r["pixel_auroc"] for r in rob_rows),
                      "recall": mean_of(cal(r, "recall") for r in rob_rows),
                      "fpr": mean_of(cal(r, "fpr") for r in rob_rows)})
    if not table:
        return []
    order = list(PERTURBATIONS)
    table.sort(key=lambda r: (order.index(r["kind"]), r["severity"] != "mild"))
    cats = set.intersection(*[r["categories"] for r in table])
    base = [r for r in rows if r["category"] in cats]
    clean_row = {"image": mean_of(r["image_auroc"] for r in base), "pixel": mean_of(r["pixel_auroc"] for r in base),
                 "recall": mean_of(cal(r, "recall") for r in base), "fpr": mean_of(cal(r, "fpr") for r in base)}
    both_themes(robustness_chart, out, "robustness", table, clean_row)

    lines = [f"## Robustness ({len(cats)} categories: {', '.join(sorted(cats))})", "",
             "| Corruption | Level | Image AUROC | vs clean | Pixel AUROC | Recall @ cal. | False alarms @ cal. |",
             "|---|---|---|---|---|---|---|",
             f"| none (clean) | – | {pct(clean_row['image'])} | – | {pct(clean_row['pixel'])} | "
             f"{pct(clean_row['recall'])} | {pct(clean_row['fpr'])} |"]
    for r in table:
        delta = None if r["image"] is None or clean_row["image"] is None else r["image"] - clean_row["image"]
        delta_txt = "–" if delta is None else f"{100 * delta:+.1f}"
        lines.append(f"| {PERTURBATIONS[r['kind']][1]} | {r['level']:g} | {pct(r['image'])} | {delta_txt} | "
                     f"{pct(r['pixel'])} | {pct(r['recall'])} | {pct(r['fpr'])} |")
    lines.append("")
    return lines


def search_section(rows: list[dict], search_dir: Path) -> list[str]:
    """Accuracy of the FAISS search settings against the exact-search main results."""
    entries = []
    for d in sorted(p for p in search_dir.glob("*") if (p / "results").is_dir()):
        srows = load_rows(d / "results")
        if not srows:
            continue
        r0 = srows[0]
        params = r0.get("search_params") or {}
        label = r0.get("search", d.name) + (" (" + ", ".join(f"{k}={v}" for k, v in params.items()) + ")"
                                            if params else " (defaults)")
        cats = {r["category"] for r in srows}
        entries.append((label, srows, [r for r in rows if r["category"] in cats]))
    if not entries:
        return []

    def stats(rs: list[dict]) -> dict:
        return {"image": mean_of(r["image_auroc"] for r in rs), "pixel": mean_of(r["pixel_auroc"] for r in rs),
                "aupro": mean_of(r.get("aupro") for r in rs), "recall": mean_of(cal(r, "recall") for r in rs),
                "fpr": mean_of(cal(r, "fpr") for r in rs)}

    exact = stats(rows)
    lines = ["## Search methods (accuracy on MVTec AD, same models and thresholds)", "",
             "| Search | Categories | Image AUROC | vs exact | Pixel AUROC | AUPRO | Recall @ cal. | "
             "False alarms @ cal. |", "|---|---|---|---|---|---|---|---|",
             f"| exact (reference) | {len(rows)} | {pct(exact['image'])} | – | {pct(exact['pixel'])} | "
             f"{pct(exact['aupro'])} | {pct(exact['recall'])} | {pct(exact['fpr'])} |"]
    for label, srows, base in entries:
        st, ref = stats(srows), stats(base)
        delta = None if st["image"] is None or ref["image"] is None else st["image"] - ref["image"]
        lines.append(f"| {label} | {len(srows)} | {pct(st['image'])} | "
                     f"{'–' if delta is None else f'{100 * delta:+.2f}'} | {pct(st['pixel'])} | {pct(st['aupro'])} | "
                     f"{pct(st['recall'])} | {pct(st['fpr'])} |")
    lines.append("")
    return lines


# ------------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--ablation", default="ablation", help="folder with one sub-folder per ablation")
    ap.add_argument("--fewshot", default="fewshot", help="folder with n<N>/results sub-folders")
    ap.add_argument("--robustness", default="robustness", help="folder with <kind>_<level>/results sub-folders")
    ap.add_argument("--search", default="search", help="folder with <setting>/results sub-folders")
    ap.add_argument("--out", default="assets")
    args = ap.parse_args()

    results, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load_rows(results)
    if not rows:
        raise SystemExit(f"no result JSONs in {results}")

    both_themes(per_category_chart, out, "per_category", rows)
    lines = main_section(rows)
    lines += ablation_section(rows, Path(args.ablation), out)
    lines += fewshot_section(rows, Path(args.fewshot), out)
    lines += robustness_section(rows, Path(args.robustness), out)
    lines += search_section(rows, Path(args.search))
    summary_md = "\n".join(lines) + "\n"
    (results / "SUMMARY.md").write_text(summary_md, encoding="utf-8")
    print(summary_md)

    demo = [(c.replace("_", " "), first(results / c / "examples", "confident_defect1")) for c in DEMO_CATEGORIES]
    panel_grid([(c, p) for c, p in demo if p], out / "demo.jpg")

    weakest = [r["category"] for r in sorted(rows, key=lambda r: r["image_auroc"])[:3]]
    fails = []
    for c in weakest:
        name = c.replace("_", " ")
        fails.append((f"{name}: lowest-scoring defect", first(results / c / "failures", "hard_defect1")))
        fails.append((f"{name}: highest-scoring good part", first(results / c / "failures", "hard_good1")))
    panel_grid([(c, p) for c, p in fails if p], out / "failures.jpg")


if __name__ == "__main__":
    main()
