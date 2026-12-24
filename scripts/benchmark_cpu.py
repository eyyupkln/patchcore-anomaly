"""CPU latency of one-image inference: backbone x runtime, and nearest-neighbour search methods.

    python scripts/benchmark_cpu.py                     # writes results/benchmark_cpu.{json,md}
    python scripts/benchmark_cpu.py --bank-from models/bottle.pt   # search study on a real memory bank

Latency does not depend on the values of the weights, so random weights are used by
default (no download needed); pass --pretrained to use the ImageNet weights instead.
The memory bank is random too, with the size of a typical 10 % coreset (bottle: 16 k
entries), because nearest-neighbour search time depends only on its shape.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from patchcore.model import PatchCore, PatchCoreConfig  # noqa: E402
from patchcore.search import build_search  # noqa: E402

SEARCH_CONFIGS = [  # (label, method, params)
    ("exact (torch)", "exact", {}),
    ("FAISS flat (exact)", "faiss-flat", {}),
    ("FAISS IVF, nprobe 12 (default)", "faiss-ivf", {}),
    ("FAISS IVF, nprobe 4", "faiss-ivf", {"nprobe": 4}),
    ("FAISS HNSW, ef 128 (default)", "faiss-hnsw", {}),
    ("FAISS HNSW, ef 64", "faiss-hnsw", {"ef_search": 64}),
    ("FAISS HNSW, ef 32", "faiss-hnsw", {"ef_search": 32}),
]


def timed(fn, warmup: int, repeats: int) -> float:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return 1000 * statistics.median(samples)


def bench(backbone: str, runtime: str, args: argparse.Namespace) -> dict:
    model = PatchCore(PatchCoreConfig(backbone=backbone, pretrained=args.pretrained), device="cpu")
    x = torch.randn(1, 3, model.config.crop_size, model.config.crop_size)
    emb, (b, h, w) = model.embed(x)
    model.memory_bank = torch.randn(args.bank_size, emb.shape[1])

    if runtime == "onnxruntime":
        from patchcore.export import OnnxPatchCore, export_onnx

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:  # ~100 MB for WideResNet-50
            engine = OnnxPatchCore(model, export_onnx(model, Path(tmp) / f"{backbone}.onnx"), threads=args.threads)

        def features():
            return torch.from_numpy(engine.embed(x)).reshape(-1, emb.shape[1])

        def full():
            return engine.predict_detailed(x)
    else:
        def features():
            return model.embed(x)[0]

        def full():
            return model.predict_detailed(x)

    feats = features()
    feature_ms = timed(features, args.warmup, args.repeats)
    search_ms = timed(lambda: model.predict_from_embeddings(feats, (b, h, w), tuple(x.shape[-2:])),
                      args.warmup, args.repeats)
    total_ms = timed(full, args.warmup, args.repeats)
    row = {"backbone": backbone, "runtime": runtime, "features_ms": feature_ms, "search_ms": search_ms,
           "total_ms": total_ms, "images_per_s": 1000 / total_ms, "bank_size": args.bank_size,
           "feature_dim": int(emb.shape[1])}
    print(f"{backbone:16s} {runtime:12s} features {feature_ms:7.1f} ms | search+maps {search_ms:6.1f} ms | "
          f"total {total_ms:7.1f} ms")
    return row


def search_scaling(args: argparse.Namespace) -> list[dict]:
    """Search time for the bank sizes of a 1 / 10 / 25 % coreset of a typical category (164 k patches)."""
    model = PatchCore(PatchCoreConfig(pretrained=False), device="cpu")
    emb = torch.randn(28 * 28, 1024)
    rows = []
    for label, ratio in [("1 %", 0.01), ("10 %", 0.10), ("25 %", 0.25)]:
        size = int(163_856 * ratio)
        model.memory_bank = torch.randn(size, 1024)
        ms = timed(lambda: model.predict_from_embeddings(emb, (1, 28, 28), (224, 224)), args.warmup, args.repeats)
        rows.append({"coreset": label, "bank_size": size, "search_ms": ms})
        print(f"search with {label:>4s} coreset ({size:6d} entries): {ms:6.1f} ms")
    return rows


def search_study(args: argparse.Namespace) -> dict:
    """Speed and accuracy of each search method against exact search.

    Queries are 784 memory-bank vectors (one image's worth of patches) held out from the
    index: real "normal patch" features whose true nearest neighbour is known.
    """
    if args.bank_from:
        bank = torch.load(args.bank_from, map_location="cpu", weights_only=True)["memory_bank"].float()
        source = f"memory bank of {Path(args.bank_from).name}"
    else:
        bank = torch.randn(args.bank_size, 1024)
        source = "random vectors (pass --bank-from for a real memory bank)"
    order = torch.randperm(len(bank), generator=torch.Generator().manual_seed(0))
    queries, database = bank[order[:784]], bank[order[784:]]
    exact_d, exact_i = build_search(database).search(queries)
    exact_ms = None  # set by the first config, which is exact search

    model = PatchCore(PatchCoreConfig(pretrained=False), device="cpu")
    model.memory_bank = database
    rows = []
    for label, method, params in SEARCH_CONFIGS:
        try:
            t0 = time.perf_counter()
            searcher = build_search(database, method, params)
            build_s = time.perf_counter() - t0
        except ImportError:
            print(f"skipping {label}: faiss-cpu is not installed")
            continue
        d, i = searcher.search(queries)
        search_ms = timed(lambda s=searcher: s.search(queries), args.warmup, args.repeats)
        model.config.search, model.config.search_params = method, params
        total_ms = timed(lambda: model.predict_from_embeddings(queries, (1, 28, 28), (224, 224)),
                         args.warmup, args.repeats)
        exact_ms = exact_ms or search_ms
        rel_err = ((d - exact_d) / exact_d.clamp_min(1e-12)).numpy()
        rows.append({"method": label, "build_s": build_s, "search_ms": search_ms, "total_ms": total_ms,
                     "speedup": exact_ms / search_ms,
                     "recall_at_1": float((i == exact_i).float().mean()),
                     "max_rel_dist_error": float(rel_err.max()),
                     "patches_over_1pct_error": int((rel_err > 0.01).sum())})
        r = rows[-1]
        print(f"{label:32s} build {build_s:5.2f} s | search {search_ms:6.1f} ms | search+map {total_ms:6.1f} ms | "
              f"recall@1 {r['recall_at_1']:.3f} | worst distance error {100 * r['max_rel_dist_error']:.1f} %")
    return {"source": source, "database_size": len(database), "dim": int(bank.shape[1]), "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threads", type=int, default=torch.get_num_threads())
    ap.add_argument("--bank-size", type=int, default=16384)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=15)
    ap.add_argument("--pretrained", action="store_true")
    ap.add_argument("--bank-from", default=None, help="checkpoint whose memory bank is used for the search study")
    ap.add_argument("--runtimes", nargs="+", default=["pytorch", "onnxruntime"])
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    rows = [bench(bb, rt, args) for bb in ["wide_resnet50_2", "resnet18"] for rt in args.runtimes]
    scaling = search_scaling(args)
    study = search_study(args)
    hardware = {"cpu": platform.processor() or platform.machine(), "threads": args.threads,
                "python": platform.python_version(), "torch": torch.__version__}
    try:
        import onnxruntime

        hardware["onnxruntime"] = onnxruntime.__version__
    except ImportError:
        pass

    lines = ["| Backbone | Runtime | Features (ms) | Search + map (ms) | Total (ms) | Images / s |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['backbone']} | {r['runtime']} | {r['features_ms']:.0f} | {r['search_ms']:.0f} | "
                     f"{r['total_ms']:.0f} | {r['images_per_s']:.1f} |")
    lines.append("")
    lines.append(f"Batch 1, 224 × 224 input, memory bank of {args.bank_size:,} entries, {args.threads} CPU threads, "
                 f"median of {args.repeats} runs; torch {hardware['torch']}"
                 + (f", onnxruntime {hardware['onnxruntime']}" if "onnxruntime" in hardware else "") + ".")
    lines += ["", "Nearest-neighbour search + anomaly map vs. memory-bank size "
              "(wide_resnet50_2 features, D = 1024):", "",
              "| Coreset | Bank entries | Search + map (ms) |", "|---|---|---|"]
    for s in scaling:
        lines.append(f"| {s['coreset']} | {s['bank_size']:,} | {s['search_ms']:.0f} |")
    lines += ["", f"Search methods on the {study['source']} ({study['database_size']:,} × {study['dim']} vectors, "
              "784 held-out vectors as queries):", "",
              "| Method | Index build (s) | Search (ms) | Speed-up | Search + map (ms) | Recall@1 vs exact | "
              "Worst distance error | Patches > 1 % off |", "|---|---|---|---|---|---|---|---|"]
    for r in study["rows"]:
        lines.append(f"| {r['method']} | {r['build_s']:.2f} | {r['search_ms']:.0f} | {r['speedup']:.1f}× | "
                     f"{r['total_ms']:.0f} | {r['recall_at_1']:.3f} | {100 * r['max_rel_dist_error']:.1f} % | "
                     f"{r['patches_over_1pct_error']} / 784 |")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark_cpu.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    report = {"hardware": hardware, "rows": rows, "search_scaling": scaling, "search_study": study}
    (out / "benchmark_cpu.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
