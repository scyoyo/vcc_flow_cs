"""
Flow matching for perturbation response (Altos Labs approach).
Learns time-dependent velocity field in gene expression space.
Uses optimal transport path: x_t = (1-t)*x_0 + t*x_1, u_t = x_1 - x_0.
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional
from .unet import GeneExpressionUNet


class FlowMatching(nn.Module):
    """
    Flow matching generative model.
    - Training: given (x_0, x_1, pert_id), sample t, set x_t = (1-t)*x_0 + t*x_1,
      target velocity u_t = x_1 - x_0, loss = ||v_theta(x_t, t, pert) - u_t||^2.
    - Sampling: from x_0, integrate dx/dt = v_theta(x, t, pert) from t=0 to 1.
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
        self.velocity_net = GeneExpressionUNet(
            n_genes=n_genes,
            n_perturbations=n_perturbations,
            time_embed_dim=time_embed_dim,
            cond_embed_dim=cond_embed_dim,
            hidden_dims=hidden_dims,
            dropout=dropout,
        )
        self.n_genes = n_genes
        self.n_perturbations = n_perturbations

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        pert_id: torch.Tensor,
    ) -> torch.Tensor:
        """Predict velocity v_theta(x_t, t, pert_id)."""
        return self.velocity_net(x_t, t, pert_id)

    def flow_matching_loss(
        self,
        x_0: torch.Tensor,
        x_1: torch.Tensor,
        pert_id: torch.Tensor,
    ) -> torch.Tensor:
        """
        Conditional flow matching loss (OT path).
        x_0: (B, G) control expression
        x_1: (B, G) perturbed expression
        pert_id: (B,) perturbation indices
        """
        B = x_0.shape[0]
        device = x_0.device
        t = torch.rand(B, device=device, dtype=x_0.dtype)
        # Linear interpolation: x_t = (1-t)*x_0 + t*x_1
        t_b = t.view(-1, 1)
        x_t = (1 - t_b) * x_0 + t_b * x_1
        # Target velocity (constant for OT path)
        u_t = x_1 - x_0
        v_pred = self.velocity_net(x_t, t, pert_id)
        return torch.nn.functional.mse_loss(v_pred, u_t)

    @torch.no_grad()
    def sample(
        self,
        x_0: torch.Tensor,
        pert_id: torch.Tensor,
        num_steps: int = 50,
        method: str = "euler",
    ) -> torch.Tensor:
        """
        Integrate ODE from t=0 to t=1 to get x_1 from x_0.
        x_0: (B, G) or (B, n_cells, G) control expression(s)
        pert_id: (B,) or (B, n_cells) perturbation id per sample
        Returns: (B, G) or (B, n_cells, G) predicted perturbed expression.
        """
        squeeze = False
        if x_0.dim() == 2:
            squeeze = True
            x_0 = x_0.unsqueeze(1)  # (B, 1, G)
        if pert_id.dim() == 1:
            pert_id = pert_id.unsqueeze(1).expand(-1, x_0.size(1))

        B, N, G = x_0.shape
        x = x_0.reshape(B * N, G)
        pert_flat = pert_id.reshape(B * N)

        dt = 1.0 / num_steps
        for step in range(num_steps):
            t = torch.full((x.size(0),), step * dt, device=x.device, dtype=x.dtype)
            v = self.velocity_net(x, t, pert_flat)
            if method == "euler":
                x = x + dt * v
            else:
                # Heun / midpoint
                x_mid = x + 0.5 * dt * v
                t_mid = t + 0.5 * dt
                v_mid = self.velocity_net(x_mid, t_mid, pert_flat)
                x = x + dt * v_mid

        x = x.reshape(B, N, G)
        if squeeze:
            x = x.squeeze(1)
        return x
