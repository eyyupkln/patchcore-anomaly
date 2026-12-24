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
