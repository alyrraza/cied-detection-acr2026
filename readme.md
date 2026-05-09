# CIED Detection — ACR 2026

**Generalizable Detection of Cardiac Implantable Electronic Devices
Using a Hybrid Transformer and CNN Framework**

Khan MM, Raza A, Ahmad F, Mansoor A, Manzoor M.
Abstract accepted — ACR 2026, American College of Radiology
Annual Meeting, Washington DC, May 2026.

---

## Overview

Cardiac implantable electronic devices appear in a significant
portion of chest X-rays globally. Automated generalizable detection
and manufacturer-level classification of these devices — pacemakers,
ICDs, CRT-D, CRT-P — remains an unsolved clinical challenge.

This project presents a three-stage end-to-end pipeline:

Stage 1 — Segmentation: MultiScaleDinoSeg isolates the device
region using a DINOv3 ViT-B/16 backbone with multi-scale CNN
decoder and skip connections from transformer blocks 3, 6, 9, 12.

Stage 2a — Manufacturer Classification: Hybrid dual-branch
architecture. Local branch uses DINOv3 with CLS + pooled patch
tokens (1536d). Global branch uses full image CLS token projected
to 512d. Fused to 2048d via MLP.

Stage 2b — Model Classification: Hierarchical classifier
conditioned on manufacturer prediction. DenseNet-121 (1024d) +
DINOv3 (768d) + manufacturer embedding (64d) fused to 1856d
via hierarchical MLP.

---

## Architecture diagrams

![Segmentation diagram](./seg_arc.jpeg)
![Manufacturer classification diagram](./man%20arc.jpeg)
![Model classification diagram](./model%20arc.jpeg)

---

## Key design decisions

Segmentation: DINOv3 replaces ResNet encoder from original
TransU-Net. Four transformer block hooks (3,6,9,12) provide
multi-scale patch token grids as skip connections.

Manufacturer classification: Standard DINOv3 uses CLS token
only. We concatenate CLS with avg-pooled patch tokens (1536d)
and fuse with full-image global branch via AdaptiveFusion gating.

Model classification: Manufacturer prediction used as learned
embedding (64d hierarchical prior) to condition the model
classifier — reduces cross-manufacturer confusion significantly.

Class imbalance handled via: FocalLoss (gamma=2.0),
WeightedRandomSampler, Mixup (alpha=0.2), Label smoothing,
SMOTE per-manufacturer in hybrid feature space.

---

## Status

Code release pending cleanup.
Abstract accepted ACR 2026.

---

## Contact

Ali Raza
mirzaalirazafsd@gmail.com
github.com/alyrraza
