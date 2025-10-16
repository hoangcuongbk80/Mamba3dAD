"""
GSAS (Geometric Semantic-Aware Sorter) high-level module.

This file composes the local descriptor builder, an affinity projector and a
numerically-stable Sinkhorn solver to produce an approximately doubly-stochastic
soft assignment matrix P (B, T, S) that maps input tokens -> ordered slots.

Exports:
 - AffinityProjector: small linear head from descriptor -> slot logits
 - GSAS: end-to-end module producing ordered slots, P, slot_coords and optional regularizers

Dependencies:
 - local_descriptor.LocalDescriptorBuilder
 - sinkhorn.Sinkhorn
"""

from typing import Optional, Tuple, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

# local imports (assumes package layout)
from .local_descriptor import LocalDescriptorBuilder
from .sinkhorn import Sinkhorn


class AffinityProjector(nn.Module):
    """
    Linear projector from local descriptor space -> slot affinity logits.

    Input: descriptors (B, T, d_a)
    Output: logits (B, T, S)
    """
    def __init__(self, d_a: int = 128, num_slots: int = 1024, bias: bool = True):
        super().__init__()
        self.d_a = int(d_a)
        self.num_slots = int(num_slots)
        self.linear = nn.Linear(self.d_a, self.num_slots, bias=bias)

    def forward(self, descriptors: torch.Tensor) -> torch.Tensor:
        """
        descriptors: (B, T, d_a)
        returns: logits (B, T, S)
        """
        return self.linear(descriptors)


class GSAS(nn.Module):
    """
    High-level GSAS module.

    Args:
        token_dim: D dimension of input tokens
        d_a: local descriptor dim
        num_slots: S number of slots (ordered positions)
        k_local: neighbors for local descriptor
        sinkhorn_iters: iterations for Sinkhorn solver
        tau: temperature for Sinkhorn
        entropy_reg_weight: weight for entropy regularizer (applied to each batch element)
        locality_reg_weight: weight for locality regularizer
    """
    def __init__(
        self,
        token_dim: int = 768,
        d_a: int = 128,
        num_slots: int = 1024,
        k_local: int = 16,
        sinkhorn_iters: int = 8,
        tau: float = 0.2,
        entropy_reg_weight: float = 1e-2,
        locality_reg_weight: float = 1e-1,
    ):
        super().__init__()
        self.token_dim = int(token_dim)
        self.d_a = int(d_a)
        self.num_slots = int(num_slots)
        self.k_local = int(k_local)
        self.entropy_reg_weight = float(entropy_reg_weight)
        self.locality_reg_weight = float(locality_reg_weight)

        # components
        self.local_builder = LocalDescriptorBuilder(in_dim=self.token_dim, d_a=self.d_a, k_local=self.k_local)
        self.affinity = AffinityProjector(d_a=self.d_a, num_slots=self.num_slots)
        self.sinkhorn = Sinkhorn(iters=sinkhorn_iters, tau=tau)

    def forward(
        self,
        tokens: torch.Tensor,
        centers: torch.Tensor,
        knn_idx: Optional[torch.LongTensor] = None,
        compute_regularizers: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """
        Compute GSAS mapping.

        Args:
            tokens: (B, T, D)
            centers: (B, T, 3)
            knn_idx: optional (B, T, k_local) tensor of neighbor indices into token dimension.
                     If provided without batch dim (T, k) it will be broadcast.
            compute_regularizers: if True returns dict with 'entropy' and 'locality' losses

        Returns:
            T_ord: (B, S, D) ordered slot tokens (P^T @ tokens)
            P: (B, T, S) soft assignment matrix
            slot_coords: (B, S, 3) P^T @ centers
            regs: optional dict {'entropy': Tensor[B], 'locality': Tensor[B]}
        """
        if tokens.ndim != 3:
            raise ValueError("tokens must have shape (B, T, D)")
        if centers.ndim != 3:
            raise ValueError("centers must have shape (B, T, 3)")

        B, T, D = tokens.shape
        if D != self.token_dim:
            raise ValueError(f"Token dim mismatch (got {D}, expected {self.token_dim})")
        if centers.shape[0] != B or centers.shape[1] != T:
            raise ValueError("centers must match tokens batch & token count")

        # 1) local descriptors
        descriptors = self.local_builder(tokens, centers, knn_idx=knn_idx)  # (B, T, d_a)

        # 2) compute affinity logits (B, T, S)
        logits = self.affinity(descriptors)

        # 3) sinkhorn -> soft assignments P (B, T, S)
        P = self.sinkhorn(logits)  # (B, T, S)

        # 4) ordered tokens: P^T @ tokens -> (B, S, D)
        # transpose P to (B, S, T) then bmm with tokens (B, T, D)
        P_t = P.permute(0, 2, 1)  # (B, S, T)
        T_ord = torch.bmm(P_t, tokens)  # (B, S, D)

        # 5) slot coordinates similarly P^T @ centers -> (B, S, 3)
        slot_coords = torch.bmm(P_t, centers)  # (B, S, 3)

        regs = None
        if compute_regularizers:
            entropy = self._entropy_regularizer(P)      # (B,)
            locality = self._locality_regularizer(P, centers, slot_coords)  # (B,)
            regs = {'entropy': entropy, 'locality': locality}

        return T_ord, P, slot_coords, regs

    def _entropy_regularizer(self, P: torch.Tensor) -> torch.Tensor:
        """
        Compute per-batch entropy regularizer over slot columns.

        P: (B, T, S) -> permute to (B, S, T) then compute H = -sum_t p log p per slot,
        average over slots -> (B,)
        Weighted by entropy_reg_weight before return.
        """
        eps = 1e-8
        P_st = P.permute(0, 2, 1)  # (B, S, T)
        ent = - (P_st * torch.log(P_st + eps)).sum(dim=2)  # (B, S)
        ent_mean = ent.mean(dim=1)  # (B,)
        return ent_mean * self.entropy_reg_weight

    def _locality_regularizer(self, P: torch.Tensor, centers: torch.Tensor, slot_coords: torch.Tensor) -> torch.Tensor:
        """
        Locality regularizer encourages tokens assigned to a slot to be spatially close to the slot coordinate.

        Compute expected squared distance per slot: sum_t P_{t,s} * ||center_t - slot_coord_s||^2,
        average over slots -> (B,)
        Weighted by locality_reg_weight before return.
        """
        # centers: (B, T, 3), slot_coords: (B, S, 3)
        # compute squared distances between centers and slots: (B, S, T)
        # expand and compute diff
        centers_exp = centers.unsqueeze(1)      # (B, 1, T, 3)
        slots_exp = slot_coords.unsqueeze(2)    # (B, S, 1, 3)
        diff = centers_exp - slots_exp          # (B, S, T, 3)
        dist2 = (diff ** 2).sum(dim=-1)         # (B, S, T)

        # P permuted to (B, S, T)
        P_st = P.permute(0, 2, 1)               # (B, S, T)
        expected = (P_st * dist2).sum(dim=2)    # (B, S)
        expected_mean = expected.mean(dim=1)    # (B,)
        return expected_mean * self.locality_reg_weight


# -------------------------
# Simple smoke test
# -------------------------
if __name__ == "__main__":
    import torch
    torch.manual_seed(0)

    B = 2
    T = 64
    D = 32
    S = 80
    k = 8

    tokens = torch.randn(B, T, D)
    centers = torch.randn(B, T, 3)

    # Build simple knn indices (self + cyclic neighbors)
    knn_idx = torch.zeros((B, T, k), dtype=torch.long)
    for b in range(B):
        for t in range(T):
            idxs = [(t + i) % T for i in range(k)]
            knn_idx[b, t] = torch.tensor(idxs, dtype=torch.long)

    gsas = GSAS(token_dim=D, d_a=64, num_slots=S, k_local=k, sinkhorn_iters=6, tau=0.2)
    T_ord, P, slot_coords, regs = gsas(tokens, centers, knn_idx=knn_idx, compute_regularizers=True)

    print("T_ord:", T_ord.shape)       # (B, S, D)
    print("P:", P.shape)               # (B, T, S)
    print("slot_coords:", slot_coords.shape)  # (B, S, 3)
    print("regs:", {k: v.shape for k, v in regs.items()})
    # verify column sums approx 1
    col_sums = P.sum(dim=1)  # (B, S)
    print("col sums mean/std:", col_sums.mean().item(), col_sums.std().item())
