# infer.py
"""
Inference script for a single point cloud (or dataset sample) using the trained 3D anomaly model.

Usage examples:
    # infer from a single point cloud file (npy, npz, or ascii PLY)
    python infer.py --config configs/exp.yaml --checkpoint ./checkpoints/checkpoint_epoch_10.pt \
        --input data/pc.npy --out_dir ./out/infer --visualize --save_ply

    # infer on sample index 5 from dataset split 'test' defined in config
    python infer.py --config configs/exp.yaml --checkpoint ./checkpoints/checkpoint_epoch_10.pt \
        --dataset_split test --dataset_index 5 --out_dir ./out/infer

Notes:
 - The script tries to reuse builders from train.py to construct model components.
 - Input point-cloud loading supports: .npy, .npz (variable name 'points' or first array), .ply (ASCII with vertex x y z),
   and plain txt/xyz (whitespace-separated).
 - Output: per-point scores saved to an NPZ file, optional colored PLY written using utils.viz.save_point_cloud_ply,
   and optional matplotlib 3D scatter visualization.
"""

import os
import argparse
import json
from typing import Optional, Dict, Any, Tuple

import numpy as np
import torch

# flexible imports (works when running from repo root or from src/)
try:
    from src.utils.config import Config, set_random_seed
    from src.train import build_components, build_dataloader  # reuse builders
    from src.training.checkpoint import load_checkpoint
    from src.models.reprojector import slots_to_patch_logits, patch_logits_to_point_logits
    from src.utils import viz as viz_utils
except Exception:
    from utils.config import Config, set_random_seed  # type: ignore
    from train import build_components, build_dataloader  # type: ignore
    from training.checkpoint import load_checkpoint  # type: ignore
    from models.reprojector import slots_to_patch_logits, patch_logits_to_point_logits  # type: ignore
    from utils.viz import save_point_cloud_ply, plot_point_cloud  # type: ignore
    import utils.viz as viz_utils  # type: ignore


def parse_args():
    p = argparse.ArgumentParser(description="Inference for 3D anomaly model (single cloud or dataset sample)")
    p.add_argument("--config", type=str, default=None, help="Config YAML/JSON (optional; used to build components/dataset)")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint (.pt)")
    p.add_argument("--input", type=str, default=None, help="Path to input point cloud (.npy/.npz/.ply/.txt).")
    p.add_argument("--dataset_split", type=str, default=None, help="If using dataset from config, split name (train/val/test).")
    p.add_argument("--dataset_index", type=int, default=None, help="Index within dataset split to run inference on.")
    p.add_argument("--out_dir", type=str, default="./out/infer", help="Directory to save outputs (scores, optionally PLY).")
    p.add_argument("--device", type=str, default=None, help="Device to run (e.g. cuda:0 or cpu).")
    p.add_argument("--visualize", action="store_true", help="Show matplotlib 3D scatter of colored scores.")
    p.add_argument("--save_ply", action="store_true", help="Save colored PLY of point cloud with scores as RGB.")
    p.add_argument("--threshold", type=float, default=None, help="Optional threshold to binarize scores (for quick inspection).")
    p.add_argument("--seed", type=int, default=None, help="Random seed override.")
    return p.parse_args()


def load_pointcloud(path: str) -> np.ndarray:
    """Load points from various formats into an (N,3) numpy array (float32)."""
    path = os.path.expanduser(path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Input file not found: {path}")
    ext = os.path.splitext(path)[1].lower()
    if ext in (".npy",):
        arr = np.load(path)
        if arr.ndim == 2 and arr.shape[1] >= 3:
            return arr[:, :3].astype(np.float32)
        # some .npy might be dict-like saved with np.savez -- but .npz handled below
        raise ValueError("Loaded .npy does not contain an (N,>=3) array.")
    if ext in (".npz",):
        d = np.load(path)
        # try common keys
        for key in ("points", "xyz", "pc", "points_xyz", "arr_0"):
            if key in d:
                a = d[key]
                if a.ndim == 2 and a.shape[1] >= 3:
                    return a[:, :3].astype(np.float32)
        # fallback: take first array
        for k in d.files:
            a = d[k]
            if a.ndim == 2 and a.shape[1] >= 3:
                return a[:, :3].astype(np.float32)
        raise ValueError("Could not find a suitable (N,3) array inside .npz file.")
    if ext in (".ply",):
        # try to use open3d if available for robust PLY reading
        try:
            import open3d as o3d  # type: ignore
            pc = o3d.io.read_point_cloud(path)
            pts = np.asarray(pc.points)
            if pts.ndim == 2 and pts.shape[1] >= 3:
                return pts[:, :3].astype(np.float32)
        except Exception:
            # fallback simple ascii PLY parser (only supports vertex list)
            pts = []
            with open(path, "r") as f:
                header_ended = False
                vert_count = 0
                read_vertices = False
                for line in f:
                    if not header_ended:
                        if line.startswith("element vertex"):
                            parts = line.split()
                            if len(parts) >= 3:
                                vert_count = int(parts[2])
                        if line.strip() == "end_header":
                            header_ended = True
                            read_vertices = True
                            continue
                        else:
                            continue
                    else:
                        if len(pts) >= vert_count and vert_count > 0:
                            break
                        parts = line.strip().split()
                        if len(parts) < 3:
                            continue
                        x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                        pts.append((x, y, z))
                if len(pts) == 0:
                    raise ValueError("PLY parsing failed or file contains no vertices.")
                return np.asarray(pts, dtype=np.float32)
    # txt / xyz
    # attempt to read whitespace-separated floats with 3 columns
    try:
        a = np.loadtxt(path)
        if a.ndim == 2 and a.shape[1] >= 3:
            return a[:, :3].astype(np.float32)
    except Exception:
        pass
    raise ValueError(f"Unsupported or malformed point cloud file: {path}")


def main():
    args = parse_args()

    # load config
    if args.config:
        cfg = Config.load_any(args.config)
    else:
        cfg = Config.default()

    # device & seed
    device = torch.device(args.device if args.device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[infer] Using device: {device}")
    if args.seed is not None:
        set_random_seed(int(args.seed))
    else:
        # optional seed from config
        set_random_seed(int(cfg.get_by_key("seed", 0)))

    # build components
    print("[infer] Building model components...")
    components = build_components(cfg, device)

    # load checkpoint
    print(f"[infer] Loading checkpoint: {args.checkpoint}")
    ckpt = load_checkpoint(args.checkpoint, map_location=str(device))
    # attempt to load component weights from checkpoint
    for name, comp in components.items():
        if not isinstance(comp, torch.nn.Module):
            continue
        key = f"model_{name}"
        if key in ckpt:
            try:
                comp.load_state_dict(ckpt[key], strict=False)
                print(f"[infer] Loaded weights for component '{name}'")
            except Exception as e:
                print(f"[infer] Warning: failed to fully load weights for '{name}': {e}")
        else:
            print(f"[infer] No weights for component '{name}' in checkpoint.")

    # prepare output dir
    out_dir = os.path.expanduser(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    # load input points: either from file or from dataset sample
    if args.input is not None:
        pts_np = load_pointcloud(args.input)
        sample_meta = os.path.basename(args.input)
    elif args.dataset_split is not None and args.dataset_index is not None:
        # load dataset and pick sample
        try:
            # reuse dataset builder from train.py: build_dataloader then dataset
            dataset = None
            # we try to instantiate PointCloudDataset directly using train.build_dataloader internals
            from src.data.dataset import PointCloudDataset  # type: ignore
            data_cfg = cfg.get_by_key("data", {})
            ds = PointCloudDataset(root=data_cfg.get("root", "./data"),
                                   split=args.dataset_split,
                                   dataset_name=data_cfg.get("dataset", None),
                                   num_points=int(data_cfg.get("num_points", 30000)),
                                   cfg=data_cfg)
            sample = ds[args.dataset_index]
            # sample expected to be dict with 'points' key
            pts_np = sample['points']
            if isinstance(pts_np, torch.Tensor):
                pts_np = pts_np.cpu().numpy()
            sample_meta = sample.get('meta', f"dataset_{args.dataset_split}_{args.dataset_index}")
        except Exception as e:
            raise RuntimeError(f"Could not load dataset sample: {e}")
    else:
        raise RuntimeError("Either --input or both --dataset_split and --dataset_index must be provided.")

    print(f"[infer] Loaded point cloud with {pts_np.shape[0]} points (meta={sample_meta})")

    # prepare batch-like tensors (concatenated single-sample batch)
    pts = torch.from_numpy(pts_np.astype(np.float32)).to(device)
    N = pts.shape[0]
    # dummy labels zeros
    labels = torch.zeros((N,), dtype=torch.long, device=device)
    batch_idx = torch.zeros((N,), dtype=torch.long, device=device)
    offsets = torch.tensor([0, N], dtype=torch.long, device=device)

    # extract patches -> patch_points (B=1, M, K, C), centers (B, M, 3), indices (B, M, K)
    patch_extractor = components['patch_extractor']
    # Many PatchExtractor implementations accept the concatenated interface (points, batch_idx, offsets)
    patch_out = patch_extractor(pts, batch_idx=batch_idx, offsets=offsets, return_patch_points=True)
    patch_points = patch_out['patch_points']    # (1, M, K, C)
    patch_centers = patch_out['centers']        # (1, M, 3)
    patch_indices = patch_out['indices']        # (1, M, K)

    # encode patches -> tokens
    pointnet = components['pointnet']
    tokens = pointnet(patch_points)  # expected (1, M, D)
    backbone = components.get('backbone', None)
    if backbone is not None:
        tokens_list = backbone(tokens)
        tokens_for_gsas = tokens_list[-1] if isinstance(tokens_list, (list, tuple)) else tokens_list
    else:
        tokens_for_gsas = tokens
    tokens_for_gsas = tokens_for_gsas.to(device)

    # GSAS -> ordered slots, P, slot_coords
    gsas = components['gsas']
    T_ord, P, slot_coords, _ = gsas(tokens_for_gsas, patch_centers, compute_regularizers=False)

    # Adapter
    adapter = components['adapter']
    adapted = adapter(T_ord)

    # Discriminator -> slot logits
    disc = components['discriminator']
    slot_logits = disc(adapted, slot_coords=slot_coords)  # (1, S)

    # Map to patch logits and then to per-point logits
    patch_logits = slots_to_patch_logits(P, slot_logits)  # (1, M)
    # Convert patch_indices to local indices (subtract s=0)
    patch_idxs_local = patch_indices[0]  # (M, K) already local since single sample
    # patch_logits[0] is (M,)
    point_logits = patch_logits_to_point_logits(patch_logits[0], patch_idxs_local, num_points=N, reduction='max')  # (N,) tensor
    if isinstance(point_logits, torch.Tensor):
        point_scores = point_logits.detach().cpu().numpy().ravel()
    else:
        point_scores = np.asarray(point_logits).ravel()

    # Save results as compressed NPZ
    base_name = os.path.splitext(str(sample_meta))[0]
    out_npz = os.path.join(out_dir, f"{base_name}_scores.npz")
    np.savez_compressed(out_npz, points=pts_np, scores=point_scores)
    print(f"[infer] Saved scores to: {out_npz}")

    # Optionally save colored PLY (map scores to colormap)
    if args.save_ply:
        # normalize scores to [0,1]
        sc = point_scores
        mn, mx = float(np.nanmin(sc)), float(np.nanmax(sc))
        if mx - mn > 1e-8:
            norm = (sc - mn) / (mx - mn)
        else:
            norm = np.zeros_like(sc)
        # map to RGB using matplotlib colormap
        import matplotlib.cm as cm
        cmap = cm.get_cmap("viridis")
        rgb = cmap(norm)[:, :3]  # (N,3) in 0..1
        # save ply with colors scaled to 0..255
        ply_path = os.path.join(out_dir, f"{base_name}_scores.ply")
        viz_utils.save_point_cloud_ply(ply_path, pts_np, colors=(rgb * 255.0).astype(np.float32))
        print(f"[infer] Saved colored PLY to: {ply_path}")

    # Optionally visualize inline using matplotlib
    if args.visualize:
        viz_utils.plot_point_cloud(pts_np, colors=point_scores, cmap="viridis", s=2, title=f"Inference scores: {base_name}", show=True)

    # print quick summary
    max_score = float(np.max(point_scores)) if point_scores.size > 0 else float('nan')
    mean_score = float(np.mean(point_scores)) if point_scores.size > 0 else float('nan')
    print(f"[infer] Point-score summary: max={max_score:.6f}, mean={mean_score:.6f}, n_points={N}")

    # Optional thresholding report
    if args.threshold is not None:
        thr = float(args.threshold)
        n_anom = int((point_scores >= thr).sum())
        print(f"[infer] Using threshold {thr:.4f}: {n_anom} points marked anomalous ({100.0 * n_anom / max(1, N):.2f}%)")
        # save binary mask
        mask_path = os.path.join(out_dir, f"{base_name}_mask_thr_{thr:.6f}.npz")
        np.savez_compressed(mask_path, mask=(point_scores >= thr).astype(np.uint8))
        print(f"[infer] Saved mask to: {mask_path}")

    print("[infer] Done.")


if __name__ == "__main__":
    main()
