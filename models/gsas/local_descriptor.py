"""
Local descriptor builder for GSAS.

This module implements a vectorized LocalDescriptorBuilder that aggregates neighbor
token features and relative coordinates to produce a per-token local descriptor.

API
---
class LocalDescriptorBuilder(nn.Module):
    forward(tokens: Tensor[B, T, D],
            centers: Tensor[B, T, 3],
            knn_idx: Optional[LongTensor[B, T, k_local]]) -> Tensor[B, T, d_a]

Notes
-----
- If knn_idx is None the builder computes k-NN among centers using torch.cdist.
- The implementation avoids Python loops over tokens; it uses batched advanced indexing
  to gather neighbor features and coordinates.
- The MLP is applied to flattened (B*T*k, edge_dim) for efficiency and then reshaped
  back to (B, T, k, d_a) before max-pooling over neighbors.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class LocalDescriptorBuilder(nn.Module):
    def __init__(self, in_dim: int, d_a: int = 128, k_local: int = 16, hidden: int = 128):
        """
        Args:
            in_dim: dimensionality of input token features (D)
            d_a: output descriptor dimension
            k_local: number of neighbors to aggregate (including self)
            hidden: hidden dimension of the per-edge MLP
        """
        super().__init__()
        self.in_dim = int(in_dim)
        self.d_a = int(d_a)
        self.k_local = int(k_local)
        self.edge_dim = self.in_dim + 3  # neighbor feature concat relative coords

        # simple MLP applied to each "edge" (neighbor feature + rel coord)
        self.mlp = nn.Sequential(
            nn.Linear(self.edge_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, self.d_a),
            nn.GELU(),
        )

    def forward(
        self,
        tokens: torch.Tensor,
        centers: torch.Tensor,
        knn_idx: Optional[torch.LongTensor] = None,
    ) -> torch.Tensor:
        """
        Build local descriptors.

        Args:
            tokens: (B, T, D)
            centers: (B, T, 3)
            knn_idx: Optional (B, T, k_local) indices into token positions [0..T-1].
                     If provided without batch dim (T, k) it will be broadcast to batch.

        Returns:
            descriptors: (B, T, d_a)
        """
        if tokens.ndim != 3:
            raise ValueError("tokens must be (B, T, D)")
        if centers.ndim != 3:
            raise ValueError("centers must be (B, T, 3)")

        B, T, D = tokens.shape
        device = tokens.device
        k = self.k_local

        # prepare knn_idx
        if knn_idx is None:
            # compute knn on centers
            with torch.no_grad():
                # centers: (B, T, 3) -> pairwise dists (B, T, T)
                dist = torch.cdist(centers, centers, p=2.0)  # (B, T, T)
                k_eff = min(k, T)
                _, knn_local = torch.topk(dist, k=k_eff, largest=False, dim=-1)  # (B, T, k_eff)
                if k_eff < k:
                    # pad last column
                    pad = knn_local[..., -1:].repeat(1, 1, k - k_eff)
                    knn_local = torch.cat([knn_local, pad], dim=-1)
                knn_idx = knn_local.long()
        else:
            # ensure knn_idx is on correct device and shape
            knn_idx = knn_idx.to(device)
            if knn_idx.ndim == 2:
                # (T, k) -> broadcast to (B, T, k)
                knn_idx = knn_idx.unsqueeze(0).expand(B, -1, -1).contiguous()
            if knn_idx.shape[0] != B:
                # if provided with single batch or mismatched, try to expand
                if knn_idx.shape[0] == 1:
                    knn_idx = knn_idx.expand(B, -1, -1).contiguous()
                else:
                    raise ValueError(f"knn_idx batch size {knn_idx.shape[0]} doesn't match tokens batch {B}")

            # adjust k dimension if needed
            if knn_idx.shape[-1] != k:
                k_eff = knn_idx.shape[-1]
                if k_eff < k:
                    pad = knn_idx[..., -1:].repeat(1, 1, k - k_eff)
                    knn_idx = torch.cat([knn_idx, pad], dim=-1)
                else:
                    knn_idx = knn_idx[..., :k]

        # knn_idx: (B, T, k)
        # gather neighbor token features: tokens (B, T, D) -> neighbors (B, T, k, D)
        # Use advanced indexing: create batch_idx of shape (B, T, k)
        batch_idx = torch.arange(B, device=device).view(B, 1, 1).expand(-1, T, k)  # (B, T, k)
        neighbors = tokens[batch_idx, knn_idx]  # (B, T, k, D)

        # gather neighbor centers: (B, T, k, 3)
        neighbor_centers = centers[batch_idx, knn_idx]  # (B, T, k, 3)

        # compute relative coordinates
        rel_coords = neighbor_centers - centers.unsqueeze(2)  # (B, T, k, 3)

        # compose edge features
        edge_feats = torch.cat([neighbors, rel_coords], dim=-1)  # (B, T, k, D+3)

        # flatten and run MLP
        BTk = B * T * k
        edge_flat = edge_feats.reshape(BTk, -1)  # (B*T*k, edge_dim)
        processed = self.mlp(edge_flat)  # (B*T*k, d_a)
        processed = processed.reshape(B, T, k, self.d_a)  # (B, T, k, d_a)

        # max-pool across neighbors to produce descriptor per token
        descriptors, _ = torch.max(processed, dim=2)  # (B, T, d_a)

        return descriptors


# -------------------------
# Smoke test
# -------------------------
if __name__ == "__main__":
    import torch
    torch.manual_seed(0)

    B = 2
    T = 64
    D = 32
    k = 8
    tokens = torch.randn(B, T, D)
    centers = torch.randn(B, T, 3)

    # Build trivial knn indices (self + next cyclic indices)
    knn_idx = torch.zeros((B, T, k), dtype=torch.long)
    for b in range(B):
        for t in range(T):
            idxs = [(t + i) % T for i in range(k)]
            knn_idx[b, t] = torch.tensor(idxs, dtype=torch.long)

    builder = LocalDescriptorBuilder(in_dim=D, d_a=64, k_local=k, hidden=128)
    desc = builder(tokens, centers, knn_idx=knn_idx)
    print("descriptors shape:", desc.shape)  # expect (B, T, d_a)
