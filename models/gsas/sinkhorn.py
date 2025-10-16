```python
# src/models/gsas/sinkhorn.py
"""
Numerically-stable Sinkhorn / matrix scaling implementation.

This module provides a log-space Sinkhorn implementation suitable for converting
affinity logits into an approximately doubly-stochastic assignment matrix P.

API
---
class Sinkhorn(nn.Module):
    forward(logits: Tensor[B, T, S]) -> Tensor[B, T, S]

Notes
-----
- The implementation works in log-space (using log-sum-exp) to avoid overflow/underflow
  when exponentiating large logits. Internally we scale logits by temperature tau before
  the log-space Sinkhorn iterations.
- By default we normalize rows and columns to sum to 1. If T != S this still produces a
  matrix whose rows and columns are iteratively normalized (it is the standard Sinkhorn-Knopp
  procedure without explicit target marginals).
- The implementation casts to float32 for numerically-sensitive ops; if input is fp16 we
  temporarily compute in fp32 then cast back (if requested).
- Optional arguments allow specifying target row / column marginals (as tensors or scalars).
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _logsumexp(x: torch.Tensor, dim: int, keepdim: bool = False) -> torch.Tensor:
    """Stable log-sum-exp across `dim`."""
    # use torch.logsumexp when available (stable)
    return torch.logsumexp(x, dim=dim, keepdim=keepdim)


def _normalize_log_matrix(
    log_matrix: torch.Tensor,
    axis: int,
    target_log_sum: Optional[torch.Tensor] = None,
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Normalize log_matrix along `axis` so that exponentiated sums along that axis equal target (in log domain).
    If target_log_sum is None, normalize to log(1) = 0 (i.e., make sums = 1).
    """
    if target_log_sum is None:
        # subtract log-sum-exp to make sums == 1 in probability space
        lse = _logsumexp(log_matrix, dim=axis, keepdim=True)  # shape with keepdim
        return log_matrix - lse
    else:
        # target_log_sum shape should be broadcastable to the reduce-dim result
        # compute current log-sum-exp
        lse = _logsumexp(log_matrix, dim=axis, keepdim=True)
        # subtract lse and add target_log_sum
        # ensure shapes are compatible
        return log_matrix - lse + target_log_sum.reshape([1 if i != axis else -1 for i in range(log_matrix.ndim)])


class Sinkhorn(nn.Module):
    """
    Log-space Sinkhorn implementation.

    Parameters
    ----------
    iters : int
        Number of Sinkhorn iterations (row/col normalizations).
    tau : float
        Temperature to divide logits by before exponentiation/log-sum-exp steps.
    eps : float
        Small epsilon to avoid division by zero (used only when converting back to prob space).
    force_dtype : Optional[torch.dtype]
        If set, the final returned P will be cast to this dtype (e.g., torch.float32).
        If None, returns same dtype as input (after internal safe casting).
    """

    def __init__(
        self,
        iters: int = 8,
        tau: float = 0.2,
        eps: float = 1e-6,
        force_dtype: Optional[torch.dtype] = torch.float32,
    ):
        super().__init__()
        self.iters = int(iters)
        self.tau = float(tau)
        self.eps = float(eps)
        self.force_dtype = force_dtype

    def forward(
        self,
        logits: torch.Tensor,
        row_target: Optional[torch.Tensor] = None,
        col_target: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute approximate doubly-stochastic matrix P from input `logits`.

        Args
        ----
        logits : Tensor[B, T, S]
            Affinity logits (not probabilities). Higher means stronger affinity between token t and slot s.
        row_target : Optional[Tensor] or None
            Target row sums in probability space (shape broadcastable to (B, T) or scalar).
            If None, rows are normalized to sum to 1.
        col_target : Optional[Tensor] or None
            Target column sums in probability space (shape broadcastable to (B, S) or scalar).
            If None, columns are normalized to sum to 1.

        Returns
        -------
        P : Tensor[B, T, S]
            Soft assignment matrix (probabilities), dtype controlled by `force_dtype`.
        """
        if logits.ndim != 3:
            raise ValueError("logits must be a 3D tensor of shape (B, T, S)")

        # For numerics, do computation in float32 (or float64 if user provided float64)
        compute_dtype = torch.float32
        orig_dtype = logits.dtype
        x = logits.to(compute_dtype)

        # scale by temperature
        if abs(self.tau - 1.0) > 1e-12:
            x = x / (self.tau + 1e-12)

        # work in log domain: start with log_K = x (we will normalize in log-space)
        log_K = x  # (B, T, S)

        # subtract per-column max (over T) for additional stability (like softmax stabilizer)
        # compute max over T dim (dim=1)
        max_over_rows = torch.amax(log_K, dim=1, keepdim=True)  # (B,1,S)
        log_K = log_K - max_over_rows

        # Now iterative normalization in log-space (alternate normalize rows and columns)
        # Normalizing rows -> subtract logsumexp over S (dim=2)
        # Normalizing columns -> subtract logsumexp over T (dim=1)
        # If user supplies row_target/col_target, convert them to log and use adjustments.
        log_row_target = None
        log_col_target = None
        if row_target is not None:
            # row_target can be scalar or tensor shape (B,T) or (T,) etc. convert to log
            row_target_t = row_target.clone() if isinstance(row_target, torch.Tensor) else torch.tensor(row_target, dtype=compute_dtype, device=log_K.device)
            log_row_target = torch.log(row_target_t.to(compute_dtype) + 1e-20)
            # ensure shape broadcastable to (B, T)
            # we'll reshape later when used
        if col_target is not None:
            col_target_t = col_target.clone() if isinstance(col_target, torch.Tensor) else torch.tensor(col_target, dtype=compute_dtype, device=log_K.device)
            log_col_target = torch.log(col_target_t.to(compute_dtype) + 1e-20)

        # Main iterations
        for i in range(self.iters):
            # normalize rows (sum over S -> dim=2)
            log_K = log_K - _logsumexp(log_K, dim=2, keepdim=True)
            if log_row_target is not None:
                # add target log-sum back (broadcast)
                # target should broadcast to (B, T, 1)
                tgt = log_row_target
                if tgt.ndim == 0:
                    tgt_b = tgt
                elif tgt.ndim == 1:
                    # ambiguous: could be (T,) or (B,)
                    if tgt.shape[0] == log_K.shape[1]:
                        tgt_b = tgt.view(1, -1).to(log_K.device)  # (1, T)
                    else:
                        tgt_b = tgt.view(-1, 1).to(log_K.device)
                else:
                    tgt_b = tgt
                # reshape to (B, T, 1) if necessary
                try:
                    tgt_b = tgt_b.view(-1, log_K.shape[1], 1)
                except Exception:
                    tgt_b = tgt_b.reshape((1, log_K.shape[1], 1)).to(log_K.device)
                log_K = log_K + tgt_b

            # normalize columns (sum over T -> dim=1)
            log_K = log_K - _logsumexp(log_K, dim=1, keepdim=True)
            if log_col_target is not None:
                tgtc = log_col_target
                if tgtc.ndim == 0:
                    tgtc_b = tgtc
                elif tgtc.ndim == 1:
                    if tgtc.shape[0] == log_K.shape[2]:
                        tgtc_b = tgtc.view(1, 1, -1).to(log_K.device)
                    else:
                        tgtc_b = tgtc.view(1, -1, 1).to(log_K.device)
                else:
                    tgtc_b = tgtc
                try:
                    tgtc_b = tgtc_b.view(-1, 1, log_K.shape[2])
                except Exception:
                    tgtc_b = tgtc_b.reshape((1, 1, log_K.shape[2])).to(log_K.device)
                log_K = log_K + tgtc_b

        # Exponentiate to get probabilities. Cast to force_dtype if requested.
        P = torch.exp(log_K)

        # Small numeric clamp to avoid exact zeros
        P = P.clamp(min=self.eps)

        # Optionally cast back to original dtype or force_dtype
        out_dtype = self.force_dtype if self.force_dtype is not None else orig_dtype
        P = P.to(out_dtype)

        return P


# -------------------------
# Smoke tests
# -------------------------
if __name__ == "__main__":
    import torch
    torch.manual_seed(0)

    B = 2
    T = 32
    S = 40

    logits = torch.randn(B, T, S) * 3.0  # varied logits
    sink = Sinkhorn(iters=20, tau=0.2, eps=1e-9)
    P = sink(logits)  # (B, T, S)

    print("P shape:", P.shape)
    # Row sums (over S) should be close to 1
    row_sums = P.sum(dim=2)
    print("Row sums (mean,std):", row_sums.mean().item(), row_sums.std().item())
    # Column sums (over T) should be close to 1 (approximately if T != S)
    col_sums = P.sum(dim=1)
    print("Col sums (mean,std):", col_sums.mean().item(), col_sums.std().item())

    # Check stability for large magnitude logits
    logits2 = torch.randn(B, T, S) * 50.0
    P2 = sink(logits2)
    print("Large-logits test done. max P:", P2.max().item(), "min P:", P2.min().item())

