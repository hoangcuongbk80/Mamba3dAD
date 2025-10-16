"""
AttentionDiscriminator + PositionalEmbedding for slot-level anomaly scoring.

Provides:
 - PositionalEmbedding: small MLP that maps 3D coordinates -> token-dim embeddings
 - AttentionDiscriminator: stack of transformer encoder layers (or single MHA + FFN)
   that produces a scalar anomaly logit per slot.

Usage:
    pos_emb = PositionalEmbedding(coord_dim=3, out_dim=D)
    disc = AttentionDiscriminator(dim=D, heads=8, depth=2, mlp_hidden=D//2, dropout=0.1)
    logits = disc(slots, slot_coords)  # logits shape (B, S)

Design notes:
 - We add positional embedding (addition) to slot tokens before feeding to transformer.
 - TransformerEncoder from PyTorch is used for simplicity and good performance.
 - The classification head is a small 2-layer MLP producing a scalar per slot.
 - Dropout, LayerNorm, and GELU nonlinearities are used.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEmbedding(nn.Module):
    """
    Small MLP that maps 3D coordinates to an embedding of size out_dim.

    Args:
        coord_dim: input coordinate dim (default 3)
        out_dim: desired embedding dimension (must match token dim)
        hidden: hidden layer size for MLP; if None uses out_dim//2
        use_norm: whether to apply LayerNorm at the end
    """
    def __init__(self, coord_dim: int = 3, out_dim: int = 768, hidden: Optional[int] = None, use_norm: bool = True):
        super().__init__()
        self.coord_dim = int(coord_dim)
        self.out_dim = int(out_dim)
        h = hidden if hidden is not None else max(32, out_dim // 4)
        self.mlp = nn.Sequential(
            nn.Linear(self.coord_dim, h),
            nn.GELU(),
            nn.Linear(h, out_dim),
        )
        self.use_norm = use_norm
        self.ln = nn.LayerNorm(out_dim) if use_norm else nn.Identity()

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """
        coords: (B, S, coord_dim) or (S, coord_dim) or (B, S, 3)
        returns: (B, S, out_dim)
        """
        if coords is None:
            raise ValueError("coords must be provided to PositionalEmbedding")
        if coords.ndim == 2:
            # (S, 3) -> add batch dim
            coords = coords.unsqueeze(0)
        B, S, C = coords.shape
        x = self.mlp(coords)  # (B, S, out_dim)
        x = self.ln(x)
        return x


class AttentionDiscriminator(nn.Module):
    """
    Attention-based discriminator that returns per-slot anomaly logits.

    Args:
        dim: token feature dimension (D)
        heads: number of attention heads
        depth: number of Transformer encoder layers
        mlp_hidden: hidden size for final MLP head
        dropout: dropout probability for transformer & head
        use_pos: whether to add positional embeddings (requires slot_coords)
        attn_dropout: dropout inside multihead attention (PyTorch's TransformerEncoderLayer uses dropout param)
    """
    def __init__(
        self,
        dim: int = 768,
        heads: int = 8,
        depth: int = 2,
        mlp_hidden: Optional[int] = None,
        dropout: float = 0.1,
        use_pos: bool = True,
        coord_dim: int = 3,
        attn_dropout: float = 0.0,
    ):
        super().__init__()
        self.dim = int(dim)
        self.heads = int(heads)
        self.depth = int(depth)
        self.use_pos = bool(use_pos)
        self.coord_dim = int(coord_dim)

        # Positional embedding
        if self.use_pos:
            self.pos_emb = PositionalEmbedding(coord_dim=self.coord_dim, out_dim=self.dim, hidden=max(32, self.dim // 8))
        else:
            self.pos_emb = None

        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.dim,
            nhead=self.heads,
            dim_feedforward=max(self.dim * 2, 2048),
            dropout=dropout,
            activation='gelu',
            batch_first=True  # PyTorch >=1.9 supports batch_first
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=self.depth)

        # Classification head: per-slot MLP -> scalar logit
        mh = mlp_hidden if mlp_hidden is not None else max(32, self.dim // 2)
        self.head = nn.Sequential(
            nn.LayerNorm(self.dim),
            nn.Linear(self.dim, mh),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mh, 1)  # scalar logit
        )

        # small initialization
        self._init_weights()

    def _init_weights(self):
        # Initialize linear layers (Xavier) and biases to zero
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        slots: torch.Tensor,
        slot_coords: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            slots: (B, S, D) float tensor of slot features
            slot_coords: optional (B, S, 3) float tensor of slot coordinates, required if use_pos=True
            attn_mask: optional attention mask passed to Transformer (shape (B, S) or (S, S) as per PyTorch)
        Returns:
            slot_logits: (B, S) float tensor of logits (not passed through sigmoid)
        """
        if slots.ndim != 3:
            raise ValueError("slots must be (B, S, D)")
        B, S, D = slots.shape
        device = slots.device
        x = slots

        # add positional embeddings
        if self.use_pos:
            if slot_coords is None:
                raise ValueError("slot_coords must be provided when use_pos=True")
            pos = self.pos_emb(slot_coords)  # (B, S, D)
            x = x + pos

        # Transformer encoder expects (B, S, D) with batch_first=True
        # attn_mask: PyTorch transformer supports src_key_padding_mask (B, S) to mask padding tokens
        if attn_mask is not None:
            # If attn_mask is bool mask (B,S) where True indicates to attend? PyTorch expects True for padding.
            # We'll assume attn_mask follows src_key_padding_mask semantics (True -> ignore).
            x = self.transformer(x, src_key_padding_mask=attn_mask)
        else:
            x = self.transformer(x)

        # head -> (B, S, 1) -> squeeze to (B, S)
        logits = self.head(x).squeeze(-1)
        return logits


# -------------------------
# Smoke test
# -------------------------
if __name__ == "__main__":
    import torch
    torch.manual_seed(0)

    B = 2
    S = 128
    D = 256

    slots = torch.randn(B, S, D)
    coords = torch.randn(B, S, 3)

    disc = AttentionDiscriminator(dim=D, heads=8, depth=2, mlp_hidden=D//2, dropout=0.1, use_pos=True)
    logits = disc(slots, slot_coords=coords)  # (B, S)
    print("Logits shape:", logits.shape)
    assert logits.shape == (B, S)
    # test with padding mask (mask True indicates padding/unavailable tokens)
    padding_mask = torch.zeros((B, S), dtype=torch.bool)
    padding_mask[0, -10:] = True  # last 10 tokens of sample 0 are padding
    logits2 = disc(slots, slot_coords=coords, attn_mask=padding_mask)
    print("With padding mask logits shape:", logits2.shape)
    print("Discriminator smoke test passed.")
