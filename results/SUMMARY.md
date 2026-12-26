## Main result (mean over categories)

|  | Image AUROC (95 % CI) | Pixel AUROC | AUPRO | Recall @ calibrated threshold | False alarms @ calibrated threshold | F1-max (oracle) |
|---|---|---|---|---|---|---|
| **This implementation** | **98.9** (98.5–99.4) | 98.1 | 92.6 | 89.1 | 4.7 | 98.3 |
| *PatchCore-10% (paper)* | *99.0* | *98.1* | *93.5* (PRO) | – | – | – |

## Ablations

| Configuration | Image AUROC | vs default, points (95 % CI) | Pixel AUROC | AUPRO | ms / image | Memory bank (MB) |
|---|---|---|---|---|---|---|
| **PatchCore-10% (this repo)** | 98.9 | – | 98.1 | 92.6 | 16.8 | 37 |
| 10%, without re-weighting | 99.0 | +0.06 | 98.1 | 92.6 | 16.8 | 37 |
| layers concatenated | 98.7 | -0.24 (-0.50 to +0.03) | 97.9 | 91.0 | 16.8 | 37 |
| 1% coreset | 98.8 | -0.13 (-0.42 to +0.15) | 97.9 | 91.9 | 8.2 | 4 |
| 25% coreset | 99.0 | +0.03 (-0.11 to +0.19) | 98.0 | 92.5 | 30.7 | 93 |
| ResNet-18 backbone | 98.2 | -0.76 (-1.21 to -0.31) | 97.5 | 91.1 | 7.8 | 14 |
| *PatchCore-1% (paper)* | *99.0* |  | *98.0* | *93.1* (PRO) |  |  |
| *PatchCore-10% (paper)* | *99.0* |  | *98.1* | *93.5* (PRO) |  |  |
| *PatchCore-25% (paper)* | *99.1* |  | *98.1* | *93.4* (PRO) |  |  |

## Data efficiency (image AUROC, %)

| Category | 1 | 5 | 10 | 25 | 50 | all (~289) |
|---|---|---|---|---|---|---|
| bottle | 99.8 | 99.8 | 100.0 | 100.0 | 100.0 | 100.0 |
| carpet | 98.2 | 98.4 | 98.3 | 98.2 | 98.3 | 98.6 |
| hazelnut | 84.4 | 94.6 | 96.1 | 99.6 | 99.8 | 100.0 |
| screw | 42.3 | 44.1 | 47.1 | 65.4 | 80.0 | 98.3 |
| wood | 98.2 | 98.8 | 98.5 | 98.5 | 98.6 | 98.9 |
| **mean** | **84.6** | **87.1** | **88.0** | **92.4** | **95.3** | **99.2** |

## Robustness (5 categories: bottle, carpet, hazelnut, screw, wood)

| Corruption | Level | Image AUROC | vs clean | Pixel AUROC | Recall @ cal. | False alarms @ cal. |
|---|---|---|---|---|---|---|
| none (clean) | – | 99.2 | – | 98.1 | 90.5 | 7.1 |
| brighter lighting (factor) | 1.2 | 99.3 | +0.1 | 97.5 | 96.4 | 10.7 |
| brighter lighting (factor) | 1.5 | 90.4 | -8.8 | 82.9 | 99.7 | 50.5 |
| camera out of focus (Gaussian sigma, px) | 1 | 91.8 | -7.4 | 97.1 | 98.8 | 44.2 |
| camera out of focus (Gaussian sigma, px) | 2 | 85.3 | -13.9 | 94.3 | 100.0 | 97.0 |
| sensor noise (std, fraction of 255) | 0.02 | 97.2 | -2.0 | 96.9 | 98.6 | 48.4 |
| sensor noise (std, fraction of 255) | 0.05 | 86.6 | -12.6 | 92.6 | 100.0 | 100.0 |
| part misaligned (degrees) | 3 | 98.5 | -0.7 | 97.9 | 92.4 | 8.6 |
| part misaligned (degrees) | 10 | 98.2 | -1.0 | 97.8 | 92.7 | 20.0 |
| image compression (JPEG quality) | 50 | 92.2 | -7.0 | 93.5 | 99.0 | 68.1 |
| image compression (JPEG quality) | 20 | 80.0 | -19.2 | 81.9 | 100.0 | 100.0 |

## Search methods (accuracy on MVTec AD, same models and thresholds)

| Search | Categories | Image AUROC | vs exact | Pixel AUROC | AUPRO | Recall @ cal. | False alarms @ cal. |
|---|---|---|---|---|---|---|---|
| exact (reference) | 15 | 98.9 | – | 98.1 | 92.6 | 89.1 | 4.7 |
| faiss-hnsw (defaults) | 15 | 98.8 | -0.16 | 98.1 | 92.6 | 89.1 | 4.9 |
| faiss-hnsw (ef_search=32) | 15 | 90.5 | -8.44 | 98.1 | 92.6 | 90.7 | 20.1 |
| faiss-ivf (defaults) | 15 | 98.9 | +0.00 | 98.1 | 92.6 | 89.2 | 4.9 |

