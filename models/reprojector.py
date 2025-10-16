"""
Reprojector utilities: map slot-level logits back to per-patch and per-point anomaly scores.

This module provides flexible helpers for reprojection used during training and inference:
 - slot_logits -> patch_logits via soft assignment matrix P (B, T, S)
 - patch_logits -> point_logits using patch->point indices (B, T, K) (indices are global
   indices into concatenated point tensor or local per-sample indices depending on calling code)
 - optional median smoothing or voxel-grid smoothing on per-point scores
 - deterministic conversion of soft P to hard assignment (argmax) for faster inference

Assumptions / conventions used in this repository:
 - tokens / patches count is T (per-sample). In other parts of the code we used `T` for
   original tokens/patches and `S` for slots. Here we preserve that notation.
 - P is shaped (B, T, S) where P[b, t, s] is probability of token t assigned to slot s.
 - slot_logits is shaped (B, S) (one logit per slot). If you have per-slot logits per-class,
   adapt accordingly.
 - patch_indices is shaped (B, T, K) holding integer indices into the point array of that sample
   (or into the concatenated batch points if that's the convention used upstream).
 - If your pipeline uses concatenated points + offsets, pass the same indexing convention used
   during PatchExtractor (i.e., global indices). If patch_indices are local (0..n_b-1) then you
   should first convert them to global indices by adding the per-sample offset.
"""

from typing import Optional, Tuple, Dict, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def slots_to_patch_logits(
    P: torch.Tensor,
    slot_logits: torch.Tensor,
    reduce: str = "weighted_sum",
) -> torch.Tensor:
    """
    Map slot logits (B, S) to patch logits (B, T) via soft assignment P (B, T, S).

    Args:
        P: Tensor[B, T, S] soft assignment matrix (probabilities).
        slot_logits: Tensor[B, S] slot-level logits (raw scores).
        reduce: how to combine when slot_logits contains more than one value per slot.
                For scalar slot_logits 'weighted_sum' is used. Supported: 'weighted_sum'.

    Returns:
        patch_logits: Tensor[B, T] (per-token / per-patch scores)
    """
    if P.ndim != 3:
        raise ValueError("P must be (B, T, S)")
    if slot_logits.ndim == 2:
        # (B,S) -> (B,S,1) then broadcast
        slot_logits_exp = slot_logits.unsqueeze(-1)  # (B, S, 1)
    elif slot_logits.ndim == 3:
        # (B, S, C) multi-channel: currently not directly supported for final scalar projection
        raise ValueError("slot_logits with channel dim not supported by slots_to_patch_logits; provide (B,S) logits")
    else:
        raise ValueError("slot_logits must be (B,S)")

    # P: (B, T, S) ; slot_logits_exp: (B, S, 1) -> permute slot_logits to (B, 1, S) to bmm
    # We want patch_logits[b, t] = sum_s P[b,t,s] * slot_logits[b,s]
    # Implement as: (B, T, S) * (B, S) -> (B, T)
    # Use batch matrix multiplication: P (B, T, S) @ slot_logits (B, S, 1) -> (B, T, 1)
    patch_logits = torch.bmm(P, slot_logits.unsqueeze(-1)).squeeze(-1)  # (B, T)
    return patch_logits


def patch_logits_to_point_logits(
    patch_logits: torch.Tensor,
    patch_indices: torch.Tensor,
    num_points: Optional[int] = None,
    reduction: str = "max",
) -> torch.Tensor:
    """
    Map patch-level logits to per-point logits.

    Args:
        patch_logits: Tensor[B, T] or (T,) if batchless
        patch_indices: LongTensor[B, T, K] containing indices of points belonging to each patch.
                       Indices are integers in the indexing space of the target point array:
                         - if you're using per-sample point arrays of length n_b, indices range 0..n_b-1
                         - if you're using concatenated batch points, indices are global indices into that
                           concatenated array. The caller must ensure consistency.
                       If patch_indices has no batch dim (T, K) it will be broadcast to batch.
        num_points: optional number of points per-sample (if known) so we can produce a fixed-size
                    (B, N) output. If None, we compute N = max index + 1 across patch_indices per-sample.
        reduction: how to aggregate multiple patch scores that map to the same point. Options:
                   'max' (default), 'mean', 'sum'.

    Returns:
        point_logits: Tensor[B, N] where N = num_points or computed per batch (same N for all batch elements).
                      Points with no covering patches will receive -inf (if reduction == 'max') or 0.0 (mean/sum).
    """
    # normalize inputs
    if patch_logits.ndim == 1:
        patch_logits = patch_logits.unsqueeze(0)  # (1, T)
    if patch_logits.ndim != 2:
        raise ValueError("patch_logits must be (B, T) or (T,)")

    B, T = patch_logits.shape
    # ensure patch_indices has batch dim
    if patch_indices.ndim == 2:
        # (T, K) -> (1, T, K) -> expand
        patch_indices = patch_indices.unsqueeze(0).expand(B, -1, -1).contiguous()
    if patch_indices.ndim != 3:
        raise ValueError("patch_indices must be (B, T, K) or (T, K)")

    Bp, Tp, K = patch_indices.shape
    if Bp != B:
        # allow patch_indices with B=1 to be broadcast
        if Bp == 1:
            patch_indices = patch_indices.expand(B, -1, -1).contiguous()
        else:
            raise ValueError(f"Batch size mismatch: patch_logits batch {B} vs patch_indices batch {Bp}")

    device = patch_indices.device
    # compute number of points if not provided
    if num_points is None:
        # compute max index per batch and take max across batch
        max_idx = int(patch_indices.max().item())
        N = max_idx + 1
    else:
        N = int(num_points)

    # Prepare output tensor
    if reduction == "max":
        # initialize with very low values so that max works
        point_logits = torch.full((B, N), -1e9, dtype=patch_logits.dtype, device=device)
    else:
        point_logits = torch.zeros((B, N), dtype=patch_logits.dtype, device=device)
    # Also maintain counts for mean
    if reduction == "mean":
        counts = torch.zeros((B, N), dtype=patch_logits.dtype, device=device)

    # For each batch, scatter-reduce patch logits into point positions
    # We'll vectorize using scatter_reduce where available (PyTorch >= 1.10 supports scatter_reduce)
    # Construct indices and values flattened along patches and K
    # For batch b: we have patch_indices[b] (T, K) and patch_logits[b] (T,)
    # For vectorized scatter, make index tensor of shape (B, T*K) with flattened indices and values repeated K times.
    flat_idx = patch_indices.reshape(B, -1)  # (B, T*K)
    # Repeat patch logits K times to align (B, T) -> (B, T*K)
    values = patch_logits.unsqueeze(-1).expand(-1, -1, K).reshape(B, -1)  # (B, T*K)

    if reduction == "max":
        # Use scatter_reduce (if available)
        try:
            point_logits = point_logits.to(device=device)
            for b in range(B):
                idx_b = flat_idx[b]  # (T*K,)
                vals_b = values[b]
                # scatter_reduce with op='amax'
                point_logits[b].scatter_reduce_(0, idx_b, vals_b, reduce='amax', include_self=True)
        except Exception:
            # fallback to loop per batch & per-element (less efficient)
            for b in range(B):
                idx_b = flat_idx[b].tolist()
                vals_b = values[b].tolist()
                for ix, v in zip(idx_b, vals_b):
                    if v > point_logits[b, ix]:
                        point_logits[b, ix] = v
        # Replace untouched locations (-1e9) with a low value (e.g., -1e9 stays)
        return point_logits

    elif reduction in ("sum", "mean"):
        try:
            # sum via scatter_add_
            for b in range(B):
                idx_b = flat_idx[b]
                vals_b = values[b]
                point_logits[b].scatter_add_(0, idx_b, vals_b)
                if reduction == "mean":
                    # for counts, add 1 for every assignment to index
                    ones = torch.ones_like(vals_b, dtype=point_logits.dtype, device=device)
                    counts[b].scatter_add_(0, idx_b, ones)
        except Exception:
            # fallback loops
            for b in range(B):
                idx_b = flat_idx[b].tolist()
                vals_b = values[b].tolist()
                for ix, v in zip(idx_b, vals_b):
                    point_logits[b, ix] += v
                    if reduction == "mean":
                        counts[b, ix] += 1
        if reduction == "mean":
            # avoid division by zero
            nz = counts > 0
            point_logits[nz] = point_logits[nz] / counts[nz]
            # optionally set zero-count positions to 0.0 (they already are)
        return point_logits
    else:
        raise ValueError(f"Unknown reduction: {reduction}")


def point_logits_to_cloud_score(point_logits: torch.Tensor, reduction: str = "max") -> torch.Tensor:
    """
    Aggregate per-point logits to a cloud-level anomaly score.

    Args:
        point_logits: Tensor[B, N] per-point scores
        reduction: 'max' (default), 'mean', or 'percentile' (requires percentile param elsewhere)

    Returns:
        cloud_scores: Tensor[B] aggregated anomaly score per sample
    """
    if point_logits.ndim == 1:
        point_logits = point_logits.unsqueeze(0)
    B, N = point_logits.shape
    if reduction == "max":
        return point_logits.max(dim=1).values
    elif reduction == "mean":
        return point_logits.mean(dim=1)
    else:
        raise ValueError("Unsupported reduction for cloud score. Use 'max' or 'mean'.")


def softP_to_hard_assignment(P: torch.Tensor, mode: str = "argmax") -> torch.Tensor:
    """
    Convert soft assignment P (B, T, S) into a hard assignment mapping each token to a single slot.

    Args:
        P: (B, T, S)
        mode: 'argmax' supported (select slot s with largest P[b,t,s]). 'topk' can be added later.

    Returns:
        hard_assign: LongTensor[B, T] with slot indices in {0..S-1}
    """
    if mode != "argmax":
        raise ValueError("Currently only 'argmax' supported")
    hard = torch.argmax(P, dim=2)  # (B, T)
    return hard


def hard_assign_to_patch_logits(hard_assign: torch.Tensor, slot_logits: torch.Tensor) -> torch.Tensor:
    """
    Map hard assignments (B, T) and slot_logits (B, S) to per-patch logits (B, T).

    Equivalent to patch_logits = slot_logits[b, hard_assign[b, t]]

    Args:
        hard_assign: LongTensor[B, T]
        slot_logits: Tensor[B, S]

    Returns:
        patch_logits: Tensor[B, T]
    """
    if hard_assign.ndim == 1:
        hard_assign = hard_assign.unsqueeze(0)
    B, T = hard_assign.shape
    if slot_logits.ndim != 2:
        raise ValueError("slot_logits must be (B, S)")
    S = slot_logits.shape[1]
    device = hard_assign.device
    # gather
    batch_idx = torch.arange(B, device=device).unsqueeze(1).expand(-1, T)  # (B, T)
    patch_logits = slot_logits[batch_idx, hard_assign]  # (B, T)
    return patch_logits


def median_smoothing(point_logits: torch.Tensor, window_size: int = 3) -> torch.Tensor:
    """
    Simple 1D median smoothing across the point index dimension.
    Note: this is a heuristic and assumes point ordering has locality. For spatial median filtering,
    use voxel_grid_smoothing instead.

    Args:
        point_logits: Tensor[B, N]
        window_size: odd integer window size

    Returns:
        smoothed: Tensor[B, N]
    """
    if window_size <= 1:
        return point_logits
    pad = window_size // 2
    B, N = point_logits.shape
    # pad with edge values
    padded = F.pad(point_logits.unsqueeze(1), (pad, pad), mode='replicate').squeeze(1)  # (B, N+2*pad)
    # sliding window median (inefficient but simple)
    windows = padded.unfold(dimension=1, size=window_size, step=1)  # (B, N, window_size)
    med = windows.median(dim=2).values  # (B, N)
    return med


def voxel_grid_smoothing(points: torch.Tensor, point_logits: torch.Tensor, voxel_size: float = 0.01) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Aggregate point logits into a voxel grid and then map back to per-point scores using voxel averages.
    This is useful to perform spatial smoothing.

    Args:
        points: Tensor[B, N, 3] point coordinates (per-batch)
        point_logits: Tensor[B, N] per-point scores
        voxel_size: float voxel grid size

    Returns:
        (smoothed_point_logits: Tensor[B, N], voxel_means: Tensor[B, V]) where V is number of voxels (varies per batch)
    """
    if points.ndim != 3:
        raise ValueError("points must be (B, N, 3)")
    if point_logits.ndim == 1:
        point_logits = point_logits.unsqueeze(0)
    B, N = point_logits.shape
    device = points.device
    out_smoothed = torch.zeros_like(point_logits)
    # naive per-batch implementation
    for b in range(B):
        pts_b = points[b]  # (N,3)
        logits_b = point_logits[b]  # (N,)
        # compute voxel coordinates
        coords = torch.floor(pts_b / voxel_size).to(torch.int64)  # (N, 3)
        # compute unique voxel ids via hashing
        keys = coords[:, 0] * 73856093 ^ coords[:, 1] * 19349663 ^ coords[:, 2] * 83492791
        # map keys -> indices
        keys_np = keys.cpu().numpy()
        unique_keys, inverse_idx = np.unique(keys_np, return_inverse=True)
        inv = torch.from_numpy(inverse_idx).to(device)
        V = unique_keys.shape[0]
        # aggregate means per-voxel
        voxel_sum = torch.zeros((V,), device=device, dtype=logits_b.dtype)
        voxel_count = torch.zeros((V,), device=device, dtype=logits_b.dtype)
        voxel_sum = voxel_sum.scatter_add(0, inv, logits_b)
        voxel_count = voxel_count.scatter_add(0, inv, torch.ones_like(logits_b))
        voxel_mean = voxel_sum / (voxel_count + 1e-9)
        # assign back to points
        smoothed_b = voxel_mean[inv]
        out_smoothed[b] = smoothed_b
    return out_smoothed, None


# -------------------------
# Smoke test
# -------------------------
if __name__ == "__main__":
    import torch
    torch.manual_seed(0)

    B = 2
    T = 16
    S = 8
    K = 32
    N = 128  # total points per sample assumed for index space

    # fake P, slot_logits
    P = torch.rand(B, T, S)
    P = P / P.sum(dim=2, keepdim=True)  # normalize rows to sum=1 (not necessary but OK)
    slot_logits = torch.randn(B, S)

    patch_logits = slots_to_patch_logits(P, slot_logits)  # (B, T)
    print("patch_logits:", patch_logits.shape)

    # fake patch indices (B, T, K) referencing 0..N-1
    patch_indices = torch.randint(0, N, (B, T, K))
    point_logits = patch_logits_to_point_logits(patch_logits, patch_indices, num_points=N, reduction='max')
    print("point_logits:", point_logits.shape)

    cloud_scores = point_logits_to_cloud_score(point_logits, reduction='max')
    print("cloud_scores:", cloud_scores.shape)

    hard = softP_to_hard_assignment(P)
    patch_logits2 = hard_assign_to_patch_logits(hard, slot_logits)
    print("patch_logits2 equals patch_logits? shapes:", patch_logits2.shape, patch_logits.shape)

    # median smoothing
    smooth = median_smoothing(point_logits, window_size=3)
    print("median smoothed shape:", smooth.shape)

    print("Reprojector smoke test done.")
