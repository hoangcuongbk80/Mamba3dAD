"""
Patch extraction utilities for point-cloud pipeline.

Provides:
 - PatchExtractor: builds patch centers via Farthest Point Sampling (FPS) per-sample
                   and returns indices of K nearest points per center (KNN).
 - utilities: fps (torch), knn (torch), helpers to handle batched concatenated point tensors.

API (high-level):
    extractor = PatchExtractor(M=256, K=256, method='fps', deterministic=False)
    out = extractor(points=batch_points, batch_idx=batch_idx, offsets=offsets)
    # out -> {
    #   'centers': Tensor[B, M, 3],
    #   'indices': LongTensor[B, M, K],   # indices into concatenated `points` tensor
    #   'patch_points': Tensor[B, M, K, 3]
    # }

Notes:
 - This implementation favours clarity over extreme speed. The FPS implementation is O(N*M)
   and is implemented in PyTorch for GPU support. For very large clouds (>200k pts) you may
   want to replace FPS with a CUDA-optimized library (fairscale, kaolin, pointops, etc).
 - KNN uses torch.cdist and topk (computes full pairwise distances between centers and points
   for each sample). This is memory heavy if a single sample has many points; in practice we
   partition or reduce num_points beforehand.
"""

from typing import Optional, Tuple, Dict, Any
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def fps_torch(x: torch.Tensor, m: int, random_start: bool = True) -> torch.Tensor:
    """
    Farthest Point Sampling (FPS) implemented in pure PyTorch.

    Args:
        x: Tensor[N, 3] point coordinates (float32/64)
        m: number of samples to pick
        random_start: if True start from a random point; else start from index 0.

    Returns:
        idx: LongTensor[m] indices of selected points in x
    """
    assert x.ndim == 2 and x.shape[1] >= 3, "fps_torch expects (N, >=3) tensor"
    N = x.shape[0]
    if m <= 0:
        return x.new_empty((0,), dtype=torch.long)
    if m >= N:
        return torch.arange(N, device=x.device, dtype=torch.long)

    device = x.device
    # distances to chosen set (initialize to +inf)
    # use float32 for distance accumulation for stability
    x = x.to(torch.float32)
    dist = torch.full((N,), float('inf'), device=device, dtype=torch.float32)

    if random_start:
        far_idx = torch.randint(0, N, (1,), device=device).item()
    else:
        far_idx = 0

    outs = []
    for i in range(m):
        outs.append(far_idx)
        centroid = x[far_idx:far_idx + 1]  # (1,3)
        # compute squared distance from centroid to all points
        # incremental update for distances: keep minimum distance to the chosen set
        d2 = torch.sum((x - centroid) ** 2, dim=1)
        mask = d2 < dist
        dist[mask] = d2[mask]
        # pick next farthest
        far_idx = torch.argmax(dist).item()
    return torch.tensor(outs, dtype=torch.long, device=device)


def knn_torch(points: torch.Tensor, centers: torch.Tensor, K: int) -> torch.Tensor:
    """
    K-Nearest Neighbors using full distance computation.

    Args:
        points: Tensor[N, 3]
        centers: Tensor[M, 3]
        K: number of neighbors to return

    Returns:
        indices: LongTensor[M, K] indices into `points`
    """
    # cdist -> (M, N)
    # handle degenerate cases
    N = points.shape[0]
    M = centers.shape[0]
    if N == 0 or M == 0:
        return torch.zeros((M, K), dtype=torch.long, device=points.device)
    # compute squared distances
    # torch.cdist may return float64 depending on input dtype; cast to float32
    d = torch.cdist(centers.to(torch.float32), points.to(torch.float32), p=2.0)  # (M, N)
    # topk smallest distances
    K_eff = min(K, N)
    vals, idx = torch.topk(d, k=K_eff, largest=False, dim=1)
    if K_eff < K:
        # pad with last index repeatedly if not enough points
        pad = idx[:, -1:].repeat(1, K - K_eff)
        idx = torch.cat([idx, pad], dim=1)
    return idx  # (M, K)


class PatchExtractor(nn.Module):
    """
    Build patch centers via FPS per-sample and extract KNN indices per center.

    Args:
        M: number of patch centers per sample
        K: number of points per patch (neighbors)
        method: 'fps' or 'grid' (only fps implemented now)
        deterministic: if True, FPS starts from index 0 (deterministic); else random start
    """
    def __init__(self, M: int = 256, K: int = 256, method: str = 'fps', deterministic: bool = False):
        super().__init__()
        assert method in ('fps',), "Currently only 'fps' method is implemented"
        self.M = int(M)
        self.K = int(K)
        self.method = method
        self.deterministic = deterministic

    def forward(
        self,
        points: torch.Tensor,
        batch_idx: Optional[torch.Tensor] = None,
        offsets: Optional[torch.Tensor] = None,
        return_patch_points: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            points: Tensor[P, C] where C >= 3 (typically C=3)
            batch_idx: LongTensor[P] mapping each point to sample index in batch [0..B-1].
                       If None, offsets must be provided.
            offsets: LongTensor[B+1] giving start offsets per sample in concatenated `points`.
                     If both batch_idx and offsets are None, assume single-sample batch (B=1).
            return_patch_points: whether to return patch_points tensor (B, M, K, C)

        Returns dict with:
            'centers': Tensor[B, M, 3]
            'indices': LongTensor[B, M, K]   # indices into `points` (global indices)
            'patch_points': Tensor[B, M, K, C] (optional)
            'batch_sizes': LongTensor[B] (number of points per sample)
        """
        P, C = points.shape
        device = points.device

        # Determine batch splits
        if batch_idx is not None:
            if offsets is None:
                # derive offsets from batch_idx
                unique_bs = torch.arange(batch_idx.min().item(), batch_idx.max().item() + 1, device=device)
                B = int(batch_idx.max().item()) + 1
                offsets = torch.zeros((B + 1,), dtype=torch.long, device=device)
                for b in range(B):
                    offsets[b] = (batch_idx == b).nonzero(as_tuple=False).min() if ((batch_idx == b).any()) else offsets[b]
                # simpler approach: compute counts then cumsum
                counts = torch.zeros((B,), dtype=torch.long, device=device)
                for b in range(B):
                    counts[b] = (batch_idx == b).sum()
                offsets[0] = 0
                offsets[1:] = torch.cumsum(counts, dim=0)
            else:
                B = offsets.shape[0] - 1
        elif offsets is not None:
            B = offsets.shape[0] - 1
        else:
            # single sample
            B = 1
            offsets = torch.tensor([0, P], dtype=torch.long, device=device)
            batch_idx = torch.zeros((P,), dtype=torch.long, device=device)

        # Ensure offsets on device
        offsets = offsets.to(device)
        # Prepare outputs
        centers_all = []
        indices_all = []
        patch_points_all = [] if return_patch_points else None
        batch_sizes = []

        # For each sample, slice points
        for b in range(B):
            s = offsets[b].item()
            e = offsets[b + 1].item()
            pts = points[s:e]  # (n_b, C)
            n_b = pts.shape[0]
            batch_sizes.append(n_b)
            if n_b == 0:
                # empty sample -> pad zeros
                centers = torch.zeros((self.M, 3), dtype=points.dtype, device=device)
                idxs = torch.zeros((self.M, self.K), dtype=torch.long, device=device)
                centers_all.append(centers)
                indices_all.append(idxs)
                if return_patch_points:
                    patch_points_all.append(torch.zeros((self.M, self.K, C), dtype=points.dtype, device=device))
                continue

            # determine FPS indices on pts (local indices 0..n_b-1)
            if self.method == 'fps':
                # convert to float32 for fps stability
                # choose deterministic start behavior
                rand_start = (not self.deterministic)
                local_idx = fps_torch(pts[:, :3], min(self.M, n_b), random_start=rand_start)  # (m_local,)
                m_local = local_idx.shape[0]
                # if we requested more centers than points, repeat some indices
                if m_local < self.M:
                    # pad by repeating indices from start
                    repeat_factor = math.ceil(self.M / m_local)
                    tiled = local_idx.repeat(repeat_factor)[:self.M]
                    local_idx = tiled
                else:
                    # if m_local > M (shouldn't happen since fps limited to min(self.M,n_b)), slice
                    local_idx = local_idx[:self.M]
            else:
                raise NotImplementedError(f"Method {self.method} not implemented")

            # centers coordinates
            centers = pts[local_idx, :3]  # (M, 3)

            # compute knn for each center -> local indices into 0..n_b-1
            knn_local = knn_torch(pts[:, :3], centers[:, :3], self.K)  # (M, K)

            # convert to global indices (indices into points)
            # global_idx = s + local_idx_of_point
            global_idx = knn_local + s  # broadcast (M,K) + scalar offset

            # ensure shapes: (M, K)
            indices_all.append(global_idx.to(dtype=torch.long))
            centers_all.append(centers)
            if return_patch_points:
                # gather point coordinates for patch -> shape (M, K, C)
                # we need to index into pts (local). Use gather
                # knn_local is (M, K) indices into local pts
                # gather via advanced indexing
                pts_expand = pts[knn_local]  # (M, K, C) - works because knn_local indexes first dim of pts
                patch_points_all.append(pts_expand)

        # stack outputs
        centers_tensor = torch.stack(centers_all, dim=0)  # (B, M, 3)
        indices_tensor = torch.stack(indices_all, dim=0)  # (B, M, K)
        out: Dict[str, Any] = {
            'centers': centers_tensor,
            'indices': indices_tensor,
            'batch_sizes': torch.tensor(batch_sizes, dtype=torch.long, device=device),
        }
        if return_patch_points:
            patch_tensor = torch.stack(patch_points_all, dim=0)  # (B, M, K, C)
            out['patch_points'] = patch_tensor

        return out


# -------------------------
# Convenience function for single-sample usage
# -------------------------
def extract_patches_single(points: torch.Tensor, M: int = 256, K: int = 256, deterministic: bool = False):
    """
    Helper: run PatchExtractor on a single point cloud tensor (N, C).
    Returns centers (M,3), indices (M,K), patch_points (M,K,C)
    """
    extractor = PatchExtractor(M=M, K=K, deterministic=deterministic)
    res = extractor(points, batch_idx=None, offsets=None, return_patch_points=True)
    # res contains batch dimension B=1
    centers = res['centers'][0]
    indices = res['indices'][0]
    patch_points = res['patch_points'][0]
    return centers, indices, patch_points


# -------------------------
# Smoke tests
# -------------------------
if __name__ == "__main__":
    # Simple test: single sample
    import numpy as np
    torch.manual_seed(0)
    N = 2048
    pts = torch.from_numpy(np.random.rand(N, 3).astype('float32'))
    centers, idxs, pps = extract_patches_single(pts, M=32, K=64, deterministic=True)
    print("Single-sample: centers", centers.shape, "indices", idxs.shape, "patch_points", pps.shape)

    # Batched concatenated test
    B = 3
    samples = []
    offsets = [0]
    for b in range(B):
        n = 1024 + b * 100
        samples.append(torch.from_numpy(np.random.rand(n, 3).astype('float32')))
        offsets.append(offsets[-1] + n)
    points_cat = torch.cat(samples, dim=0)
    offsets_t = torch.tensor(offsets, dtype=torch.long)
    extractor = PatchExtractor(M=16, K=32, deterministic=False)
    out = extractor(points_cat, offsets=offsets_t, return_patch_points=True)
    print("Batched: centers", out['centers'].shape, "indices", out['indices'].shape, "patch_points", out['patch_points'].shape)
