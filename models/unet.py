"""
Customized U-Net for gene expression vectors (Altos Labs style).
Operates in gene expression space with time-dependent dynamics.
Uses 1D-style encoder-decoder with skip connections for high-dim vectors.
"""

import math
import torch
import torch.nn as nn
from typing import Optional


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal time embedding for continuous t in [0, 1]."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (B,) in [0, 1]
        half_dim = self.dim // 2
        emb = math.log(10_000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device, dtype=t.dtype) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb


class ResidualBlock(nn.Module):
    """Residual block: x + F(x) with layer norm."""

    def __init__(self, dim: int, cond_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim + cond_dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = torch.cat([h, cond], dim=-1)
        h = self.act(self.fc1(h))
        h = self.fc2(h)
        return x + h


class GeneExpressionUNet(nn.Module):
    """
    U-Net for gene expression velocity field.
    Input: x_t (B, G), time t (B,), perturbation conditioning.
    Output: velocity vector (B, G).
    Uses encoder-decoder with skip connections over a bottleneck.
    """

    def __init__(
        self,
        n_genes: int,
        n_perturbations: int,
        time_embed_dim: int = 64,
        cond_embed_dim: int = 64,
        hidden_dims: Optional[list] = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.n_genes = n_genes
        self.n_perturbations = n_perturbations

        if hidden_dims is None:
            # Encoder: n_genes -> 512 -> 256 -> 128 (bottleneck)
            hidden_dims = [512, 256, 128]

        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(time_embed_dim),
            nn.Linear(time_embed_dim, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )
        self.pert_embed = nn.Embedding(n_perturbations + 1, cond_embed_dim)  # +1 for control / padding
        cond_dim = time_embed_dim + cond_embed_dim

        # Encoder: project gene vector through decreasing dims
        dims = [n_genes] + hidden_dims  # e.g. [G, 512, 256, 128]
        self.encoder_blocks = nn.ModuleList()
        self.encoder_proj = nn.ModuleList()
        for i in range(len(dims) - 1):
            in_d, out_d = dims[i], dims[i + 1]
            self.encoder_proj.append(nn.Linear(in_d, out_d))
            self.encoder_blocks.append(ResidualBlock(out_d, cond_dim))

        # Bottleneck
        bottleneck_dim = dims[-1]
        self.bottleneck = ResidualBlock(bottleneck_dim, cond_dim)

        # Decoder: mirror with skip connections (skip from same-resolution encoder)
        self.decoder_blocks = nn.ModuleList()
        self.decoder_proj = nn.ModuleList()
        for i in range(len(dims) - 1):
            # Decoder level i: we have hidden_dims[i] from prev, concat skip hidden_dims[i]
            in_d = dims[-1 - i]  # 128, 256, 512
            skip_d = dims[-1 - i]  # skip from encoder at same level
            out_d = dims[-2 - i] if i < len(dims) - 2 else n_genes  # 256, 512, n_genes
            self.decoder_proj.append(nn.Linear(in_d + skip_d, out_d))
            self.decoder_blocks.append(ResidualBlock(out_d, cond_dim))

        self.final_norm = nn.LayerNorm(n_genes)
        self.final_proj = nn.Linear(n_genes, n_genes)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        pert_id: torch.Tensor,
    ) -> torch.Tensor:
        """
        x: (B, G) gene expression at time t
        t: (B,) time in [0, 1]
        pert_id: (B,) integer perturbation indices in [0, n_perturbations-1]
        Returns: (B, G) predicted velocity
        """
        B = x.shape[0]
        t_emb = self.time_embed(t)           # (B, time_embed_dim)
        p_emb = self.pert_embed(pert_id)     # (B, cond_embed_dim)
        cond = torch.cat([t_emb, p_emb], dim=-1)  # (B, cond_dim)

        # Encoder with skips (same order as decoder expects)
        skips = []
        h = x
        for proj, block in zip(self.encoder_proj, self.encoder_blocks):
            h = proj(h)
            h = self.dropout(h)
            h = block(h, cond)
            skips.append(h)

        h = self.bottleneck(h, cond)

        # Decoder with skip connections (skips[-1] is 128, skips[-2] 256, skips[-3] 512)
        for i, (proj, block) in enumerate(zip(self.decoder_proj, self.decoder_blocks)):
            skip = skips[-(i + 1)]
            h = torch.cat([h, skip], dim=-1)
            h = proj(h)
            h = self.dropout(h)
            h = block(h, cond)

        # h is (B, n_genes)
        h = self.final_norm(h)
        v = self.final_proj(h)
        return v
