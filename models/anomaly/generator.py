"""
Anomaly (pseudo-anomaly) generator for training.

This module provides a flexible, training-only component that corrupts a sparse subset
of slot tokens to synthesize anomalies. The generated anomalies are intentionally simple
(noisy / replaced features) but configurable — you can later swap in more realistic
corruptions (surface-aware, structural cracks, etc).

Main class:
    AnomalyGenerator(nn.Module)
        forward(slots: Tensor[B, S, D], slot_coords: Optional[Tensor[B, S, 3]] = None, training: bool = True)
            -> (corrupted_slots: Tensor[B, S, D], mask: BoolTensor[B, S], noise: Tensor[B, S, D])

Design & choices
----------------
- By default uses sparse independent Bernoulli corruption per slot with rate p_corrupt.
- Adds isotropic Gaussian noise and rescales it by a learnable scalar `rho` (initialized small).
- Optional structured corruptions:
    * 'replace'  : replace corrupted slots with random Gaussian vectors (simulates arbitrary anomaly)
    * 'mix'      : mix a corrupted slot with a random other slot (simulates local structural anomaly)
    * 'sphere'   : if slot coordinates are provided, corrupt all slots within a random spatial sphere
- Randomness is seeded via torch.Generator if `seed` is provided in forward(), enabling deterministic debugging.

Returned values
---------------
- corrupted_slots: Tensor[B, S, D] (same dtype/device as input `slots`)
- mask: BoolTensor[B, S] where True indicates corrupted slots
- noise: Tensor[B, S, D] the noise that was added (zero where not corrupted)
"""

from typing import Optional, Tuple
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class AnomalyGenerator(nn.Module):
    def __init__(
        self,
        p_corrupt: float = 0.05,
        sigma_noise: float = 0.05,
        rho_init: float = 0.05,
        mode: str = "sparse_gaussian",
        structured_prob: float = 0.0,
        max_sphere_radius: float = 0.2,
        mix_ratio: float = 0.5,
        device: Optional[torch.device] = None,
    ):
        """
        Args:
            p_corrupt: per-slot independent corruption probability (Bernoulli).
            sigma_noise: std of isotropic Gaussian noise added to corrupted slots.
            rho_init: initial scalar multiplier for noise (learnable).
            mode: one of {'sparse_gaussian', 'replace', 'mix', 'sphere'}.
                  'sparse_gaussian' = add gaussian noise only.
                  'replace' = replace slot vector with random gaussian.
                  'mix' = convex mix with another random slot vector.
                  'sphere' = corrupt slots within a random spatial sphere (requires slot_coords).
            structured_prob: probability of using structured corruption modes ('sphere'/'mix' etc)
            max_sphere_radius: max radius used for 'sphere' mode (in coordinate units).
            mix_ratio: for 'mix' mode, fraction of foreign vector mixed in.
            device: optional device; if None uses input device in forward.
        """
        super().__init__()
        assert 0.0 <= p_corrupt <= 1.0
        assert sigma_noise >= 0.0
        assert mode in ("sparse_gaussian", "replace", "mix", "sphere")
        self.p_corrupt = float(p_corrupt)
        self.sigma_noise = float(sigma_noise)
        # learnable rescale for noise (single scalar per-model)
        self.rho = nn.Parameter(torch.tensor(float(rho_init), dtype=torch.float32))
        self.mode = mode
        self.structured_prob = float(structured_prob)
        self.max_sphere_radius = float(max_sphere_radius)
        self.mix_ratio = float(mix_ratio)
        self.device = device

    def forward(
        self,
        slots: torch.Tensor,
        slot_coords: Optional[torch.Tensor] = None,
        training: bool = True,
        seed: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            slots: (B, S, D) input slot tokens (float tensor)
            slot_coords: optional (B, S, 3) coordinates for structured corruptions (sphere mode)
            training: if False, no corruption applied (returns original slots, zero mask).
            seed: optional int seed for deterministic corruption (useful for debugging)

        Returns:
            corrupted_slots: (B, S, D)
            mask: BoolTensor (B, S) True where corrupted
            noise: Tensor (B, S, D) noise added (zero where not corrupted)
        """
        if not training or self.p_corrupt <= 0.0:
            mask = torch.zeros(slots.shape[0], slots.shape[1], dtype=torch.bool, device=slots.device)
            zero_noise = torch.zeros_like(slots)
            return slots, mask, zero_noise

        B, S, D = slots.shape
        device = slots.device if self.device is None else self.device
        dtype = slots.dtype

        # generator for deterministic behavior if seed provided
        gen = torch.Generator(device=device)
        if seed is not None:
            gen.manual_seed(int(seed))

        # Bernoulli mask per-slot
        # Use torch.rand with generator
        prob_tensor = torch.full((B, S), self.p_corrupt, device=device, dtype=torch.float32)
        rand = torch.rand((B, S), device=device, generator=gen)
        mask = rand < prob_tensor  # BoolTensor

        # Optionally apply structured corruption selection per-sample
        use_structured = False
        if self.structured_prob > 0.0:
            # decide per-batch whether to apply structured corruption mode for each sample
            structured_rand = torch.rand((B,), device=device, generator=gen)
            structured_flag = structured_rand < self.structured_prob  # (B,)
            # We'll apply structured corruption only to those batch elements
            use_structured = structured_flag.any().item()

        corrupted = slots.clone()
        noise = torch.zeros_like(slots)

        # simple gaussian noise
        if self.mode == "sparse_gaussian":
            # sample noise (B,S,D)
            eps = torch.randn((B, S, D), device=device, dtype=torch.float32, generator=gen) * self.sigma_noise
            # scale by learnable rho (apply positive constraint via abs or softplus)
            rho_safe = torch.abs(self.rho) + 1e-8
            noise = (rho_safe * eps).to(dtype)
            corrupted = corrupted + noise * mask.unsqueeze(-1).to(dtype)
            return corrupted.to(dtype), mask, noise.to(dtype)

        # for other modes we will iterate per-batch for clarity
        for b in range(B):
            mb = mask[b]  # (S,)
            if not mb.any():
                continue
            mb_idx = torch.nonzero(mb, as_tuple=False).squeeze(1)  # (k_b,)
            k_b = mb_idx.shape[0]

            if self.mode == "replace":
                # replace each corrupted slot with random gaussian vector (mean=0, std=sigma_noise)
                r = torch.randn((k_b, D), device=device, dtype=torch.float32, generator=gen) * self.sigma_noise
                rho_safe = torch.abs(self.rho) + 1e-8
                r = (rho_safe * r).to(dtype)
                corrupted[b, mb_idx, :] = r
                noise[b, mb_idx, :] = r  # treat replaced vector as 'noise'
            elif self.mode == "mix":
                # mix each corrupted slot with a random other slot from same sample
                # choose random donor indices
                donor_idx = torch.randint(0, S, (k_b,), device=device, generator=gen)
                donor_vecs = slots[b, donor_idx, :].to(torch.float32)
                orig = slots[b, mb_idx, :].to(torch.float32)
                mixed = (1.0 - self.mix_ratio) * orig + self.mix_ratio * donor_vecs
                # optionally add small gaussian noise
                eps = torch.randn_like(mixed) * self.sigma_noise
                rho_safe = torch.abs(self.rho) + 1e-8
                mixed = mixed + rho_safe * eps
                corrupted[b, mb_idx, :] = mixed.to(dtype)
                noise[b, mb_idx, :] = (mixed - orig).to(dtype)
            elif self.mode == "sphere":
                # require slot_coords
                if slot_coords is None:
                    # fallback to sparse gaussian on this batch element
                    eps = torch.randn((k_b, D), device=device, dtype=torch.float32, generator=gen) * self.sigma_noise
                    rho_safe = torch.abs(self.rho) + 1e-8
                    eps = (rho_safe * eps).to(dtype)
                    corrupted[b, mb_idx, :] = slots[b, mb_idx, :] + eps
                    noise[b, mb_idx, :] = eps
                else:
                    # choose a random center among slot_coords[b]
                    coords_b = slot_coords[b]  # (S,3)
                    # pick random center index
                    center_idx = int(torch.randint(0, S, (1,), device=device, generator=gen).item())
                    center = coords_b[center_idx]  # (3,)
                    # choose radius uniform in [0, max_sphere_radius]
                    r = float(torch.rand(1, device=device, generator=gen).item()) * self.max_sphere_radius
                    # compute distances and corrupt all slots within radius (overrides mask for these)
                    dists = torch.norm(coords_b - center.unsqueeze(0), dim=1)  # (S,)
                    in_sphere = dists <= r
                    # combine with mb mask (we corrupt union of both to ensure sphere effect)
                    to_corrupt = in_sphere | mb
                    idxs = torch.nonzero(to_corrupt, as_tuple=False).squeeze(1)
                    k2 = idxs.shape[0]
                    # replacement: replace with gaussian vectors
                    rvecs = torch.randn((k2, D), device=device, dtype=torch.float32, generator=gen) * self.sigma_noise
                    rho_safe = torch.abs(self.rho) + 1e-8
                    rvecs = (rho_safe * rvecs).to(dtype)
                    corrupted[b, idxs, :] = rvecs
                    noise[b, idxs, :] = rvecs
                    # ensure mask marks these as corrupted
                    mask[b, idxs] = True
            else:
                # unknown mode: fallback to gaussian
                eps = torch.randn((k_b, D), device=device, dtype=torch.float32, generator=gen) * self.sigma_noise
                rho_safe = torch.abs(self.rho) + 1e-8
                eps = (rho_safe * eps).to(dtype)
                corrupted[b, mb_idx, :] = slots[b, mb_idx, :] + eps
                noise[b, mb_idx, :] = eps

        return corrupted.to(dtype), mask, noise.to(dtype)

    def positive_class_weight(self) -> float:
        """
        Return a heuristic weight for positive class to be used in BCE:
        weight = (1 - p) / p to balance positives and negatives.
        """
        p = float(self.p_corrupt)
        if p <= 0.0:
            return 1.0
        return (1.0 - p) / (p + 1e-12)


# -------------------------
# Smoke test
# -------------------------
if __name__ == "__main__":
    import torch
    torch.manual_seed(0)

    B = 3
    S = 128
    D = 64
    slots = torch.randn(B, S, D)

    # test sparse gaussian
    ag = AnomalyGenerator(p_corrupt=0.05, sigma_noise=0.02, rho_init=0.05, mode="sparse_gaussian")
    corrupted, mask, noise = ag(slots, training=True, seed=42)
    print("sparse_gaussian: corrupted shape:", corrupted.shape, "mask sum:", mask.sum().item())

    # test replace
    ag2 = AnomalyGenerator(p_corrupt=0.1, sigma_noise=0.1, mode="replace")
    c2, m2, n2 = ag2(slots, training=True, seed=1)
    print("replace: mask sum:", m2.sum().item())

    # test mix
    ag3 = AnomalyGenerator(p_corrupt=0.08, sigma_noise=0.02, mode="mix", mix_ratio=0.6)
    c3, m3, n3 = ag3(slots, training=True, seed=7)
    print("mix: mask sum:", m3.sum().item())

    # test sphere (requires coords)
    coords = torch.randn(B, S, 3)
    ag4 = AnomalyGenerator(p_corrupt=0.02, mode="sphere", max_sphere_radius=0.5, structured_prob=1.0)
    c4, m4, n4 = ag4(slots, slot_coords=coords, training=True, seed=123)
    print("sphere: mask sum:", m4.sum().item())
