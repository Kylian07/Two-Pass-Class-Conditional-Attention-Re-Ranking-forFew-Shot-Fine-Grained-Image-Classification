# Two-Pass Class-Conditional Attention Re-Ranking for Few-Shot Fine-Grained Image Classification

This repository contains the code, experimental configuration, and results for the paper:

> **Two-Pass Class-Conditional Attention Re-Ranking for Few-Shot Fine-Grained Image Classification**
> Rajdeep Pal, Jeetesh Abrol, Mahantapas Kundu, Ram Sarkar.
> Submitted to *Signal, Image and Video Processing* (Springer).

---

## Overview

We propose a **training-free, two-pass** framework that improves CLIP-based
recognition in few-shot settings by combining global semantic alignment with
localized, class-conditional evidence.

- **Pass 1 — global candidate generation.** Features from an OpenCLIP ViT-B/16
  encoder are fused with EfficientNet-B0 features and regularized with few-shot
  class prototypes to produce a compact, high-recall candidate set
  (top-*K*, *K* = 3).
- **Pass 2 — class-conditional refinement.** For each candidate class, a
  Grad-CAM attention map is thresholded (85th percentile), the informative
  region is cropped (30% box expansion, full-image fallback), re-encoded with
  CLIP, and scored against the class text. The local score is fused with the
  Pass-1 score (α = 0.3) to produce the final ranking.

No component is fine-tuned; prototypes are built offline, and the second pass
is applied only to the top-*K* candidates.

## Repository structure

```
.
├── notebooks/        # Experiment notebooks (add caltech101 / oxford-pets / cifar10 here)
├── results/          # All result tables as CSV + per-seed raw accuracies
├── splits/           # Seeds and few-shot split configuration
├── LICENSE
└── README.md
```

## Experimental setup

| Setting | Value |
|---|---|
| Backbone | OpenCLIP ViT-B/16 (LAION-2B) |
| CNN fusion (default, "Ours") | EfficientNet-B0 |
| Datasets | Caltech-101, Oxford-IIIT Pets, CIFAR-10 |
| Shots | 1, 3, 5, 10 |
| Seeds | 1234, 42, 2025, 100, 999 |
| Candidates *K* | 3 |
| Fusion weight α | 0.3 |

All in-protocol comparisons use an **identical backbone, splits, shot counts,
and the five seeds above**, and are reported as **mean ± standard deviation**
over those five seeds. See `splits/split_config.json` for full details.

## Results

The `results/` folder contains:

| File | Content |
|---|---|
| `table_S1_baselines.csv` | In-protocol comparison vs. zero-shot CLIP, linear probe, CoOp, CLIP-Adapter, Tip-Adapter(-F) |
| `table_S2_recall.csv` | Top-3 candidate recall (CLIP-only vs. fused) |
| `table_S3_crop_control.csv` | No-crop vs. class-agnostic vs. class-conditional crop |
| `table_S4_alpha_sensitivity.csv` | Accuracy across α ∈ {0.1, …, 0.5} |
| `table_S5_caltech_context.csv` | Cross-paper context comparison (Caltech-101) |
| `table_S6_pets_context.csv` | Cross-paper context comparison (Oxford-IIIT Pets) |
| `table_S7_cifar_context.csv` | Cross-paper context comparison (CIFAR-10) |
| `per_seed_raw_accuracy.csv` | Raw 10-shot accuracy for every method on every seed |

### Headline 10-shot results (mean ± SD over 5 seeds)

| Method | Caltech-101 | Oxford-IIIT Pets | CIFAR-10 |
|---|---|---|---|
| Our Pass-1 (baseline) | 93.64 ± 1.22 | 90.41 ± 0.34 | 90.13 ± 0.60 |
| **Our full two-pass** | **93.90 ± 1.12** | **90.49 ± 0.33** | **91.07 ± 0.58** |

## Reproducing the results

1. Add the three experiment notebooks to `notebooks/` (see `notebooks/README.md`).
2. Install dependencies: `open_clip_torch`, `torch`, `torchvision`, `timm`,
   `scikit-learn`, `numpy`, `pandas`, `opencv-python`, `pytorch-grad-cam`.
3. Run each notebook. Datasets are downloaded via `torchvision`; the five seeds
   in `splits/seeds.txt` regenerate the few-shot support sets deterministically.

## Citation

```bibtex
@article{pal2026twopass,
  title   = {Two-Pass Class-Conditional Attention Re-Ranking for Few-Shot Fine-Grained Image Classification},
  author  = {Pal, Rajdeep and Abrol, Jeetesh and Kundu, Mahantapas and Sarkar, Ram},
  journal = {Signal, Image and Video Processing},
  year    = {2026},
  note    = {Under review}
}
```

## License

Released under the MIT License — see [LICENSE](LICENSE).
