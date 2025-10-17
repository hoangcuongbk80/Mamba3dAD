# Mamba3dAD

**Mamba3dAD** — Multi-Scale Token Fusion with Mamba Adapters for Efficient 3D Industrial Defect Detection.
This repository implements a modular PyTorch framework for 3D anomaly detection based on patch tokens, geometric-semantic sorting (GSAS), and Mamba adapters for efficient sequence modeling.

---

## Repository layout

```
src/
├── data/
│   ├── dataset.py           # PointCloudDataset, CollateFn
│   ├── augmentations.py
│
├── models/
│   ├── backbone.py          # PointNetEncoder, PointMAEWrapper
│   ├── patch.py             # PatchExtractor, PatchToPointMapper
│   ├── gsas/
│   │   ├── gsas.py          # GSAS pipeline
│   │   ├── sinkhorn.py      # Log-space Sinkhorn
│   │   └── local_descriptor.py
│   ├── adapter/
│   │   └── mamba_adapter.py # MambaAdapter, SpectralConstrainedTransition
│   ├── anomaly/
│   │   └── generator.py     # Synthetic anomaly generator
│   ├── disc/
│   │   └── discriminator.py # AttentionDiscriminator, PositionalEmbedding
│   └── reprojector.py       # Token → Patch → Point reprojector
│
├── training/
│   ├── trainer.py
│   ├── evaluator.py
│   └── checkpoint.py
│
├── utils/
│   ├── metrics.py
│   ├── viz.py
│   └── config.py
│
├── train.py                 # Training script
├── eval.py                  # Evaluation script
├── infer.py                 # Inference script
└── README.md
```

---

## Quick summary / features

* **GSAS (Geometric Semantic-Aware Sorting)**
  Converts unordered patch tokens into ordered slot sequences using local geometric descriptors and a differentiable Sinkhorn-based assignment.

* **Mamba Adapter**
  A lightweight state-space adapter with spectral constraints for long-range sequential modeling of sorted slots.

* **Patch-based processing**
  Point cloud → patches → tokens → ordered slots → adapted features → anomaly score.

* **Synthetic anomaly generation**
  Controlled injection of geometric perturbations (sparse, noise, mix, replace, sphere).

* **Attention-based discriminator**
  Learns to distinguish nominal and abnormal slots with positional encoding.

* **End-to-end training & evaluation pipeline**
  Modular trainer, evaluator, and checkpoint manager with AMP support.

---

## Requirements

Minimum recommended:

* Python 3.8+
* PyTorch ≥ 1.10
* numpy
* tqdm
* scikit-learn
* matplotlib
* PyYAML

Optional:

* open3d (for visualization)
* einops (for clean tensor rearrangements)

Install example:

```bash
pip install torch torchvision torchaudio
pip install numpy tqdm scikit-learn matplotlib pyyaml einops
# optional
pip install open3d
```

---

## Datasets

Supported:

* **Anomaly-ShapeNet**
  [https://github.com/Chopper-233/Anomaly-ShapeNet](https://github.com/Chopper-233/Anomaly-ShapeNet)

* **Real3D-AD**
  [https://github.com/M-3LAB/Real3D-AD](https://github.com/M-3LAB/Real3D-AD)

Place datasets under `./data/`:

```
data/
  Anomaly-ShapeNet/
  Real3D-AD/
```

Update `data.root` and dataset name in your config file.

---

## Training

Example command:

```bash
python train.py \
  --config configs/mamba3dad.yaml \
  --epochs 200 \
  --batch-size 4 \
  --device cuda:0 \
  --save-dir ./checkpoints/mamba3dad_exp1
```

Features:

* Automatic checkpoint saving (every `save_freq` epochs)
* Mixed precision support (`--use_amp`)
* Dataset loading with augmentation
* Logging to console and JSON (via config)

---

## Evaluation

Run evaluation with a saved checkpoint:

```bash
python eval.py \
  --config configs/mamba3dad.yaml \
  --checkpoint ./checkpoints/mamba3dad_exp1/checkpoint_epoch_100.pt \
  --split test \
  --out ./results/mamba3dad_eval.json
```

Outputs:

* Global metrics: AUROC, AUPR, PRO, IoU
* Optional per-sample predictions
* JSON summary file with all statistics

---

## Inference

Run anomaly inference on a single 3D object file (`.ply`, `.npy`, `.npz`, `.txt`):

```bash
python infer.py \
  --checkpoint ./checkpoints/mamba3dad_exp1/checkpoint_epoch_100.pt \
  --input ./examples/object001.npy \
  --out_dir ./outputs/infer \
  --visualize --save_ply
```

Generates:

* Per-point anomaly scores (`scores.npy`)
* Optional colorized PLY output
* Summary printed to console

---

## Configuration

Example minimal YAML (`configs/mamba3dad.yaml`):

```yaml
data:
  root: ./data
  dataset: Anomaly-ShapeNet
  num_points: 30000
  num_patches: 512
  patch_size: 256

model:
  pointnet:
    in_ch: 3
    out_dim: 256
  gsas:
    token_dim: 256
    d_a: 128
    num_slots: 1024
    k_local: 16
  adapter:
    state_dim: 256
  discriminator:
    dim: 256
    heads: 8
    depth: 2

training:
  batch_size: 8
  epochs: 200
  optimizer:
    type: AdamW
    lr: 1e-4
  use_amp: true
  save_dir: ./checkpoints/mamba3dad_exp1
```

Override any key from CLI, e.g.:

```bash
python train.py --config configs/mamba3dad.yaml --training.epochs 100
```

---


## Evaluation metrics

Implemented in `utils/metrics.py`:

* AUROC (point-level / patch-level)
* AUPR
* PRO (Per-Region Overlap)
* IoU@95

---

## Checkpointing

* Automatic checkpoint rotation and resuming (`training/checkpoint.py`)
* Checkpoints contain:

  * Model states (`model_gsas`, `model_adapter`, etc.)
  * Optimizer + scaler
  * Epoch and RNG state

Resume training:

```bash
python train.py --resume ./checkpoints/mamba3dad_exp1/checkpoint_epoch_50.pt
```

---


## Acknowledgements

This implementation draws inspiration from:

* [Anomaly-ShapeNet](https://github.com/Chopper-233/Anomaly-ShapeNet)
* [Real3D-AD](https://github.com/M-3LAB/Real3D-AD)
* Mamba: Selective State Space Models
* PointMAE / PointNet / PointNeXt backbones for point cloud encoding

---
