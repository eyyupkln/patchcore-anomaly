"""Build the charts and tables of the README from the numbers in results/.

    python scripts/make_figures.py            # results/*.json -> assets/*.png and results/SUMMARY.md

The Colab notebook first packs the output of all its runs, one file per product and run, into one file per study. With
the panels that evaluate.py saved, it also builds assets/demo.jpg and assets/failures.jpg:

    python scripts/make_figures.py --run OUT --results OUT/publish/results --out OUT/publish/assets

Each chart comes in a light and a dark variant for GitHub's themes.
Needs matplotlib, which the package itself does not: pip install matplotlib
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from patchcore.perturb import PERTURBATIONS  # noqa: E402

# Paper numbers (Roth et al. 2022, MVTec AD means): image AUROC, pixel AUROC, PRO.
PAPER = {
    "PatchCore-1% (paper)": (99.0, 98.0, 93.1),
    "PatchCore-10% (paper)": (99.0, 98.1, 93.5),
    "PatchCore-25% (paper)": (99.1, 98.1, 93.4),
}
ABLATIONS = {
    "concat_layers": "layers concatenated",
    "coreset_1pct": "1% coreset",
    "coreset_25pct": "25% coreset",
    "resnet18": "ResNet-18 backbone",
}
STUDIES = ("ablation", "fewshot", "robustness", "search")
DEMO_CATEGORIES = ("bottle", "hazelnut", "screw", "carpet", "metal_nut", "wood", "cable", "tile")

THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  s1="#257de0", s2="#f47230", context="#b3b3b3", mild="#84b9f3", strong="#1b64be"),
    "dark": dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
                 s1="#338ced", s2="#e76624", context="#5c5c5c", mild="#1b64be", strong="#84b9f3"),
}


# ------------------------------------------------------------------------------ data
def collect(source: Path, target: Path) -> None:
    """Pack the files of a run of the notebook: benchmark.json {product: result}, others {run: {product: result}}."""
    def read(folder: Path) -> dict:
        return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))}

    packed = {"benchmark": read(source / "results")}
    packed |= {study: {d.name: read(d) for d in sorted((source / study).iterdir()) if any(d.glob("*.json"))}
               for study in STUDIES}
    target.mkdir(parents=True, exist_ok=True)
    for name, content in packed.items():
        (target / f"{name}.json").write_text(json.dumps(content, separators=(",", ":")), encoding="utf-8")


def mean(run: dict, key: str) -> float:
    """Mean of a metric over the products of a run; recall and false-alarm rate at the calibrated threshold."""
    return float(np.mean([(r["calibrated"] if key in ("recall", "fpr") else r)[key] for r in run.values()]))


def pct(value: float) -> str:
    return f"{100 * value:.1f}"


def interval(draws: np.ndarray) -> np.ndarray:
    """95 % interval, in percent, of the mean over the products, from their bootstrap draws (products x draws)."""
    return 100 * np.percentile(np.mean(draws, axis=0), [2.5, 97.5])


def draws_of(run: dict, products) -> np.ndarray:
    return np.array([run[c]["image_auroc_bootstrap"] for c in products])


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


def legend(owner, t: dict, **kwargs) -> None:
    drawn = owner.legend(frameon=False, fontsize=8.5, handletextpad=0.4, columnspacing=1.4, **kwargs)
    for text in drawn.get_texts():
        text.set_color(t["ink2"])


def draw_both(draw, out: Path, *args) -> None:
    for theme, t in THEMES.items():
        path = out.with_name(out.name + ("_dark.png" if theme == "dark" else ".png"))
        draw(t, *args).savefig(path, dpi=200, facecolor=t["surface"], bbox_inches="tight", pad_inches=0.15)
        plt.close()
        print("wrote", path)


# ----------------------------------------------------------------------------- charts
def per_category_chart(t: dict, main: dict):
    rows = sorted(main.values(), key=lambda r: r["image_auroc"])  # weakest at the bottom
    y = range(len(rows))
    fig, ax = plt.subplots(figsize=(7.2, 5.6), facecolor=t["surface"])
    style_axes(ax, t)
    ax.grid(axis="y", visible=False)

    paper = PAPER["PatchCore-10% (paper)"][0]
    ax.axvline(paper, color=t["ink2"], linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
    ax.set_ylim(-1.2, len(rows) - 0.5)  # room under the last row for the reference label
    ax.annotate(f"paper mean, image AUROC {paper:.1f}", xy=(paper, -0.85), xytext=(-6, 0), textcoords="offset points",
                ha="right", va="center", fontsize=8, color=t["ink2"])
    for i, r in enumerate(rows):  # 95 % bootstrap interval of the image AUROC
        ax.plot([100 * v for v in r["image_auroc_ci95"]], [i, i], color=t["s1"], linewidth=1.5, alpha=0.55, zorder=2.5,
                solid_capstyle="round")
    for key, marker, color, label in (("image_auroc", "o", "s1", "Image AUROC, 95 % CI (is the part defective?)"),
                                      ("pixel_auroc", "D", "s2", "Pixel AUROC (where is the defect?)")):
        ax.scatter([100 * r[key] for r in rows], y, s=60, marker=marker, color=t[color], edgecolors=t["surface"],
                   linewidths=2, zorder=3, label=label)

    ax.set_yticks(y, [r["category"].replace("_", " ") for r in rows], color=t["ink"], fontsize=9)
    lowest = min(min(r["image_auroc"], r["pixel_auroc"], r["image_auroc_ci95"][0]) for r in rows)
    ax.set_xlim(math.floor(lowest * 100 - 0.5), 100.4)
    ax.set_xlabel("AUROC (%)", color=t["ink2"], fontsize=9)
    ax.set_title("PatchCore on MVTec AD — per category", loc="left", color=t["ink"], fontsize=12, pad=40)
    legend(ax, t, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, borderaxespad=0.2)
    return fig


def fewshot_chart(t: dict, curves: dict[str, list[float]], sizes: list[str]):
    """Image AUROC by number of normal training images: the products as context, their mean emphasised."""
    fig, ax = plt.subplots(figsize=(7.2, 4.2), facecolor=t["surface"])
    style_axes(ax, t)
    x = range(len(sizes))
    for i, (product, values) in enumerate(curves.items()):
        ax.plot(x, values, color=t["context"], linewidth=1.5, zorder=2,
                label="individual categories" if i == 0 else None)
        if min(values) < 90:  # name the products that need many images; the others overlap at the top
            ax.annotate(product.replace("_", " "), xy=(1, values[1]), xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=8.5, color=t["ink2"])
    means = np.mean(list(curves.values()), axis=0)
    ax.plot(x, means, color=t["s1"], linewidth=2.5, marker="o", markersize=7, markeredgecolor=t["surface"],
            markeredgewidth=2, zorder=3, label=f"mean of {len(curves)} categories")
    for k, v in enumerate(means):  # below the line, except where a steep line ends
        ax.annotate(f"{v:.1f}", xy=(k, v), xytext=(0, 9 if k == x[-1] else -16), textcoords="offset points",
                    ha="center", fontsize=8, color=t["ink"])
    ax.set_xticks(x, sizes, color=t["ink2"])
    ax.set_xlabel("Normal training images per category", color=t["ink2"], fontsize=9)
    ax.set_ylabel("Image AUROC (%)", color=t["ink2"], fontsize=9)
    lowest = min(min(v) for v in curves.values())
    ax.set_ylim(math.floor(lowest - 3), 101.2)
    ax.set_yticks([tick for tick in ax.get_yticks() if lowest - 3 <= tick <= 100])
    ax.set_title("How many defect-free images are needed?", loc="left", color=t["ink"], fontsize=12, pad=28)
    legend(ax, t, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2)
    return fig


def robustness_chart(t: dict, table: list[dict], clean: dict):
    """Two small multiples sharing the corruption axis: AUROC (ranking) and false alarms (threshold)."""
    kinds = list(PERTURBATIONS)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 0.55 * len(kinds) + 1.9), facecolor=t["surface"], sharey=True)
    for ax, key, title in zip(axes, ("image_auroc", "fpr"),
                              ("Image AUROC (%)", "False alarms at calibrated threshold (%)"), strict=True):
        style_axes(ax, t)
        ax.grid(axis="y", visible=False)
        ax.axvline(100 * clean[key], color=t["ink2"], linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
        ax.annotate("clean", xy=(100 * clean[key], -0.55), xytext=(4, 0), textcoords="offset points", fontsize=8,
                    color=t["ink2"], va="top")
        for severity, offset in (("mild", 0.12), ("strong", -0.12)):
            rows = [r for r in table if r["severity"] == severity]
            ax.scatter([100 * r[key] for r in rows], [kinds.index(r["kind"]) + offset for r in rows], s=60,
                       color=t[severity], edgecolors=t["surface"], linewidths=2, zorder=3,
                       label=f"{severity} corruption")
        ax.set_title(title, loc="left", color=t["ink"], fontsize=10, pad=8)
        ax.set_ylim(len(kinds) - 0.2, -0.6)  # inverted: first corruption on top, as in the table
    axes[0].set_yticks(range(len(kinds)), [PERTURBATIONS[k][1].split(" (")[0] for k in kinds], color=t["ink"],
                       fontsize=9)
    lowest = math.floor(100 * min(r["image_auroc"] for r in table) - 1)
    axes[0].set_xlim(lowest, 100.5)
    axes[0].set_xticks([tick for tick in axes[0].get_xticks() if lowest <= tick <= 100])
    axes[1].set_xlim(0, 104)  # room for the marker of a point at 100 %
    axes[1].set_xticks(range(0, 101, 20))
    handles, labels = axes[0].get_legend_handles_labels()
    legend(fig, t, handles=handles, labels=labels, loc="upper left", bbox_to_anchor=(0.01, 0.925), ncol=2)
    fig.suptitle("Robustness to image corruptions (threshold and model unchanged)", x=0.01, ha="left",
                 color=t["ink"], fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def collage(items: list[tuple[str, Path]], out: Path, columns: int = 2, width: int = 1640) -> None:
    """Tile evaluation panels (input | ground truth | result) with a title above each."""
    panels = [Image.open(path).convert("RGB") for _, path in items]
    (w, h), title, gap = panels[0].size, 54, 48
    rows = math.ceil(len(items) / columns)
    sheet = Image.new("RGB", (columns * (w + gap) - gap, rows * (h + title + gap) - gap), "white")
    draw = ImageDraw.Draw(sheet)
    for i, ((caption, _), panel) in enumerate(zip(items, panels, strict=True)):
        left, top = i % columns * (w + gap), i // columns * (h + title + gap)
        draw.text((left, top), caption, fill="#191919", font=ImageFont.load_default(36))
        sheet.paste(panel, (left, top + title))
    sheet.resize((width, round(width * sheet.height / sheet.width)), Image.Resampling.LANCZOS).save(out, quality=88)
    print("wrote", out)


# ----------------------------------------------------------------------------- tables
def table(title: str, *rows: tuple) -> list[str]:
    """A markdown table; the first row is its head."""
    lines = ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return [f"## {title}", "", lines[0], "|" + "---|" * len(rows[0]), *lines[1:], ""]


def main_table(main: dict) -> list[str]:
    low, high = interval(draws_of(main, main))
    image, pixel, pro = PAPER["PatchCore-10% (paper)"]
    return table(
        "Main result (mean over categories)",
        ("", "Image AUROC (95 % CI)", "Pixel AUROC", "AUPRO", "Recall @ calibrated threshold",
         "False alarms @ calibrated threshold", "F1-max (oracle)"),
        ("**This implementation**", f"**{pct(mean(main, 'image_auroc'))}** ({low:.1f}–{high:.1f})",
         *(pct(mean(main, key)) for key in ("pixel_auroc", "aupro", "recall", "fpr", "f1_max"))),
        ("*PatchCore-10% (paper)*", f"*{image}*", f"*{pixel}*", f"*{pro}* (PRO)", "–", "–", "–"))


def ablation_table(main: dict, ablation: dict) -> list[str]:
    def cells(name: str, run: dict, versus: str, key: str = "image_auroc") -> tuple:
        return (name, pct(mean(run, key)), versus, pct(mean(run, "pixel_auroc")), pct(mean(run, "aupro")),
                f"{mean(run, 'ms_per_image'):.1f}", f"{mean(run, 'memory_bank_mb'):.0f}")

    def difference(run: dict) -> str:
        """In points. evaluate.py resamples the same test images in every run, so the bootstrap draws are paired."""
        low, high = interval(draws_of(run, main) - draws_of(main, main))
        return f"{100 * (mean(run, 'image_auroc') - mean(main, 'image_auroc')):+.2f} ({low:+.2f} to {high:+.2f})"

    without = f"{100 * (mean(main, 'image_auroc_max') - mean(main, 'image_auroc')):+.2f}"
    return table(
        "Ablations",
        ("Configuration", "Image AUROC", "vs default, points (95 % CI)", "Pixel AUROC", "AUPRO", "ms / image",
         "Memory bank (MB)"),
        cells("**PatchCore-10% (this repo)**", main, "–"),
        cells("10%, without re-weighting", main, without, "image_auroc_max"),
        *(cells(name, ablation[run], difference(ablation[run])) for run, name in ABLATIONS.items()),
        *((f"*{name}*", f"*{image}*", "", f"*{pixel}*", f"*{pro}* (PRO)", "", "")
          for name, (image, pixel, pro) in PAPER.items()))


def fewshot_table(curves: dict[str, list[float]], sizes: list[str], n_all: int) -> list[str]:
    return table(
        "Data efficiency (image AUROC, %)",
        ("Category", *sizes[:-1], f"all (~{n_all})"),
        *((product, *(f"{v:.1f}" for v in values)) for product, values in curves.items()),
        ("**mean**", *(f"**{v:.1f}**" for v in np.mean(list(curves.values()), axis=0))))


def robustness_table(rows: list[dict], clean: dict, products: list[str]) -> list[str]:
    def cells(row: dict) -> tuple:
        return tuple(pct(row[key]) for key in ("pixel_auroc", "recall", "fpr"))

    return table(
        f"Robustness ({len(products)} categories: {', '.join(products)})",
        ("Corruption", "Level", "Image AUROC", "vs clean", "Pixel AUROC", "Recall @ cal.", "False alarms @ cal."),
        ("none (clean)", "–", pct(clean["image_auroc"]), "–", *cells(clean)),
        *((PERTURBATIONS[r["kind"]][1], f"{r['level']:g}", pct(r["image_auroc"]),
           f"{100 * (r['image_auroc'] - clean['image_auroc']):+.1f}", *cells(r)) for r in rows))


def search_table(main: dict, search: dict) -> list[str]:
    def cells(name: str, run: dict, versus: str) -> tuple:
        return (name, len(run), pct(mean(run, "image_auroc")), versus,
                *(pct(mean(run, key)) for key in ("pixel_auroc", "aupro", "recall", "fpr")))

    def name(run: dict) -> str:
        first = next(iter(run.values()))
        return f"{first['search']} ({', '.join(f'{k}={v}' for k, v in first['search_params'].items()) or 'defaults'})"

    return table(
        "Search methods (accuracy on MVTec AD, same models and thresholds)",
        ("Search", "Categories", "Image AUROC", "vs exact", "Pixel AUROC", "AUPRO", "Recall @ cal.",
         "False alarms @ cal."),
        cells("exact (reference)", main, "–"),
        *(cells(name(run), run, f"{100 * (mean(run, 'image_auroc') - mean(main, 'image_auroc')):+.2f}")
          for run in search.values()))


# ------------------------------------------------------------------------------- main
def fewshot_section(main: dict, fewshot: dict, out: Path) -> list[str]:
    counts = sorted(fewshot, key=lambda run: int(run[1:]))  # n1, n5, ...
    sizes = [run[1:] for run in counts] + ["all"]
    curves = {c: [100 * run[c]["image_auroc"] for run in [*(fewshot[n] for n in counts), main]]
              for c in sorted(fewshot[counts[0]])}
    draw_both(fewshot_chart, out / "fewshot", curves, sizes)
    return fewshot_table(curves, sizes, int(np.mean([main[c]["n_train"] for c in curves])))


def robustness_section(main: dict, robustness: dict, out: Path) -> list[str]:
    def means(run: dict) -> dict:
        return {key: mean(run, key) for key in ("image_auroc", "pixel_auroc", "recall", "fpr")}

    products = sorted(next(iter(robustness.values())))
    clean = means({c: main[c] for c in products})
    rows = [{"kind": kind, "level": level, "severity": severity, **means(robustness[f"{kind}_{level:g}"])}
            for kind, (levels, _) in PERTURBATIONS.items()
            for severity, level in zip(("mild", "strong"), levels, strict=True)]
    draw_both(robustness_chart, out / "robustness", rows, clean)
    return robustness_table(rows, clean, products)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default="results", help="folder of the packed numbers")
    p.add_argument("--out", type=Path, default="assets", help="folder for the charts")
    p.add_argument("--run", type=Path, help="output folder of the notebook: pack its numbers first, use its panels")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.run:
        collect(args.run, args.results)
    benchmark, ablation, fewshot, robustness, search = (
        json.loads((args.results / f"{name}.json").read_text(encoding="utf-8")) for name in ("benchmark", *STUDIES))

    draw_both(per_category_chart, args.out / "per_category", benchmark)
    summary = main_table(benchmark)  # the notebook lets you leave studies out
    summary += ablation_table(benchmark, ablation) if ablation else []
    summary += fewshot_section(benchmark, fewshot, args.out) if fewshot else []
    summary += robustness_section(benchmark, robustness, args.out) if robustness else []
    summary += search_table(benchmark, search) if search else []
    (args.results / "SUMMARY.md").write_text("\n".join(summary) + "\n", encoding="utf-8")

    if args.run:
        def panel(product: str, kind: str) -> Path:
            return next((args.run / "results" / product).glob(f"*/{kind}_*.jpg"))

        collage([(c.replace("_", " "), panel(c, "confident_defect1")) for c in DEMO_CATEGORIES if c in benchmark],
                args.out / "demo.jpg")
        weakest = sorted(benchmark, key=lambda c: benchmark[c]["image_auroc"])[:3]
        kinds = (("hard_defect1", "lowest-scoring defect"), ("hard_good1", "highest-scoring good part"))
        collage([(f"{c.replace('_', ' ')}: {text}", panel(c, kind)) for c in weakest for kind, text in kinds],
                args.out / "failures.jpg")


if __name__ == "__main__":
    main()
