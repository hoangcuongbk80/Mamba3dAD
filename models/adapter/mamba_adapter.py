# src/adapter/mamba_adapter.py
"""
Mamba-style adapter (SSM-like recurrent adapter) for ordered slot tokens.

Provides:
 - SpectralConstrainedTransition: parameterization + spectral-norm clipping of transition matrix A
 - MambaAdapter: token-conditioned SSM recurrence that maps ordered slots (B, S, D) -> adapted slots (B, S, D)

Design notes
------------
- We implement a discrete recurrence:
      h_t = A_clipped @ h_{t-1} + B @ x_t
  where A_clipped is A after spectral-norm clipping (max singular value clamp).
- Output:
      q_tilde_t = C @ h_t + D @ x_t
      q_t = LayerNorm( x_t + sigma(g(x_t)) * q_tilde_t )
  where sigma is sigmoid gating and g is a small MLP.
- For stability:
  - Computations for the recurrence use float32 internally.
  - Spectral clipping uses power iteration to estimate the largest singular value and rescales A when needed.
- For efficiency:
  - We vectorize across batch B but loop across sequence length S (S is typically <= 2048).
  - If S is large, consider replacing python loop with a custom CUDA kernel or use existing SSM libraries.

API
---
class SpectralConstrainedTransition(torch.nn.Module):
    forward() -> Tensor[state_dim, state_dim]  # returns clipped A

class MambaAdapter(torch.nn.Module):
    forward(T_ord: Tensor[B, S, D]) -> Tensor[B, S, D]
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConstrainedTransition(nn.Module):
    """
    Parameterize transition matrix A and provide a method to obtain a spectrally-clipped
    version with max singular value <= max_spectral.

    Parameters
    ----------
    state_dim : int
        Dimension of the hidden state.
    init_scale : float
        Initial scalar multiplier for A (helps stability).
    max_spectral : float
        Maximum allowed spectral norm (largest singular value) of A.
    n_power_iters : int
        Number of power iterations to estimate largest singular value during clipping.
    """
    def __init__(self, state_dim: int, init_scale: float = 0.9, max_spectral: float = 0.95, n_power_iters: int = 5):
        super().__init__()
        self.state_dim = int(state_dim)
        self.init_scale = float(init_scale)
        self.max_spectral = float(max_spectral)
        self.n_power_iters = int(n_power_iters)

        # base parameter: initialize near scaled orthonormal-ish matrix using normal init then scale
        A = torch.randn(self.state_dim, self.state_dim) * (1.0 / (self.state_dim ** 0.5))
        A = A * self.init_scale
        self.A = nn.Parameter(A)  # raw matrix to be projected/clipped at forward time

        # buffer for power-iteration vector (for speed). Not a parameter.
        self.register_buffer('_u', torch.randn(1, self.state_dim))

    def forward(self) -> torch.Tensor:
        """
        Return a spectrally-clipped version of A (dtype & device match A).
        We estimate the largest singular value by power iteration and rescale A if needed.
        """
        A = self.A
        device = A.device
        dtype = A.dtype
        u = self._u
        if u.shape[1] != self.state_dim:
            u = torch.randn(1, self.state_dim, device=device, dtype=dtype)
            self._u = u

        # power iteration to estimate spectral norm: iterate v = u A ; u = v A^T normalized
        # operate in float32 for increased numerical stability
        Av = None
        u_iter = u.to(torch.float32).detach()
        A_float = A.detach().to(torch.float32)
        for _ in range(self.n_power_iters):
            # v = u_iter @ A
            v = F.normalize(torch.matmul(u_iter, A_float), dim=1, eps=1e-6)
            u_iter = F.normalize(torch.matmul(v, A_float.t()), dim=1, eps=1e-6)
        # estimate sigma = u A v^T (Rayleigh quotient)
        v = F.normalize(torch.matmul(u_iter, A_float), dim=1, eps=1e-6)
        sigma = torch.matmul(torch.matmul(u_iter, A_float), v.t()).squeeze().item()
        # update buffer u with latest normalized vector (store on same device/dtype as buffer)
        try:
            self._u = u_iter.to(device).detach()
        except Exception:
            # ignore if can't write back
            pass

        # if sigma <= max_spectral -> return A as-is, else rescale
        if sigma <= self.max_spectral or sigma <= 0.0:
            return A
        else:
            scale = self.max_spectral / (sigma + 1e-12)
            A_clipped = A * scale
            return A_clipped


class MambaAdapter(nn.Module):
    """
    Mamba-style recurrent adapter.

    Parameters
    ----------
    input_dim : int
        Dimensionality of input tokens x_t (D).
    state_dim : int
        Hidden state dimension (S_h).
    gated : bool
        Whether to use gating on the adapter output.
    use_layernorm : bool
        Use LayerNorm on the final residual.
    max_spectral : float
        Maximum spectral norm for transition matrix A.
    init_scale : float
        Initial scale for A parameterization.
    """
    def __init__(
        self,
        input_dim: int = 768,
        state_dim: int = 256,
        gated: bool = True,
        use_layernorm: bool = True,
        max_spectral: float = 0.95,
        init_scale: float = 0.9,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.state_dim = int(state_dim)
        self.gated = gated
        self.use_layernorm = use_layernorm

        # Transition matrix A with spectral constraint
        self.transition = SpectralConstrainedTransition(state_dim=self.state_dim, init_scale=init_scale, max_spectral=max_spectral)

        # Input-to-state (B) and state-to-output (C) and input residual (D)
        # B: maps input token x_t (D) -> state_dim
        self.B = nn.Linear(self.input_dim, self.state_dim, bias=True)
        # C: maps state h_t -> output token contribution (state -> D_out). We'll map to input_dim to allow residual addition.
        self.C = nn.Linear(self.state_dim, self.input_dim, bias=True)
        # D: optional direct linear from input to output (we'll include it as residual projection)
        self.D = nn.Linear(self.input_dim, self.input_dim, bias=True)

        # gating network g(x): small MLP producing a scalar per feature or a vector of size input_dim (we use vector gating)
        if self.gated:
            self.gate = nn.Sequential(
                nn.Linear(self.input_dim, max(64, self.input_dim // 8)),
                nn.GELU(),
                nn.Linear(max(64, self.input_dim // 8), self.input_dim),
            )
        else:
            self.gate = None

        # optional layernorm on final output (normalized over feature dim)
        if self.use_layernorm:
            self.ln = nn.LayerNorm(self.input_dim)
        else:
            self.ln = nn.Identity()

        # initialize weights sensibly
        self._init_weights()

    def _init_weights(self):
        # Kaiming for linear
        for m in (self.B, self.C, self.D):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        if self.gated is True and self.gate is not None:
            for m in self.gate:
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def forward(self, T_ord: torch.Tensor, hx0: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass of the adapter.

        Args:
            T_ord: (B, S, D) ordered slot tokens (input sequence)
            hx0: Optional initial state (B, state_dim). If None, initialized to zeros.

        Returns:
            adapted: (B, S, D) adapted slot tokens q_t
        """
        if T_ord.ndim != 3:
            raise ValueError("T_ord must be (B, S, D)")
        B, S, D = T_ord.shape
        assert D == self.input_dim, f"Input dim mismatch: got {D}, expected {self.input_dim}"

        device = T_ord.device
        dtype = T_ord.dtype

        # obtain clipped transition matrix A (state_dim, state_dim)
        A_clipped = self.transition().to(device=device, dtype=torch.float32)  # ensure float32 for recurrence

        # prepare linear modules (B, C, D) cast to float32 for stable recurrence math
        B_lin = self.B
        C_lin = self.C
        D_lin = self.D

        # convert inputs to float32 for recurrence computations
        x = T_ord.to(torch.float32)  # (B, S, D)
        # compute B @ x_t^T efficiently: we'll apply B_lin to x at each time step

        # initial state
        if hx0 is None:
            h_t = torch.zeros((B, self.state_dim), dtype=torch.float32, device=device)
        else:
            h_t = hx0.to(device=device, dtype=torch.float32)
            if h_t.ndim == 1:
                h_t = h_t.unsqueeze(0).expand(B, -1)

        # pre-compute D*x term (residual projection)
        D_x = D_lin(x)  # (B, S, D) but still float32? ensure cast
        # We'll produce outputs_seq list and stack at end
        outputs = []

        # For speed: prepare A_clipped as torch.matmul inside loop; if A sparse could optimize
        # Use: h_t = (h_t @ A_clipped.T) + B_lin(x_t)
        A_T = A_clipped.t()  # (state_dim, state_dim) transposed to do h @ A_T

        # iterate over time dimension
        for t in range(S):
            x_t = x[:, t, :]  # (B, D)
            # B @ x_t -> state contribution (B, state_dim)
            Bx = B_lin(x_t)  # maps (B, D) -> (B, state_dim)
            # state recurrence
            # h_{t} = h_{t-1} @ A^T + B x_t
            h_t = torch.matmul(h_t, A_T) + Bx  # (B, state_dim)

            # compute q_tilde = C @ h_t + D @ x_t
            Ct = C_lin(h_t)  # (B, D)
            # D_x precomputed per-timestep
            Dx_t = D_x[:, t, :]  # (B, D)
            q_tilde = Ct + Dx_t  # (B, D)

            # gating
            if self.gated and (self.gate is not None):
                g_t = torch.sigmoid(self.gate(x_t))  # (B, D)
                gated = g_t * q_tilde
            else:
                gated = q_tilde

            # residual add and layernorm
            out_t = x_t + gated  # (B, D)
            out_t = self.ln(out_t)  # (B, D)
            outputs.append(out_t)

        # stack outputs -> (B, S, D)
        adapted = torch.stack(outputs, dim=1)

        # cast back to original dtype (often float32) - preserve input dtype for compatibility
        adapted = adapted.to(dtype)

        return adapted


# -------------------------
# Smoke test
# -------------------------
if __name__ == "__main__":
    import torch
    torch.manual_seed(0)

    B = 2
    S = 64
    D = 128
    state_dim = 64

    x = torch.randn(B, S, D)
    adapter = MambaAdapter(input_dim=D, state_dim=state_dim, gated=True, use_layernorm=True)
    out = adapter(x)  # (B, S, D)
    print("Input shape:", x.shape, "Output shape:", out.shape)
    # quick numerical checks
    assert out.shape == x.shape
    print("MambaAdapter forward OK.")
