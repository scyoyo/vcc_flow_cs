"""
Inference: predict perturbed gene expression from control + perturbation.
Given control cells (or mean control) and target_gene id/name, sample from flow.
"""

import torch
import numpy as np
from typing import Union, List, Optional

from models.flow_matching import FlowMatching


def load_checkpoint(path: str, device: Optional[torch.device] = None) -> tuple:
    """Load model and metadata from checkpoint."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = FlowMatching(
        n_genes=ckpt["n_genes"],
        n_perturbations=ckpt["n_perturbations"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt.get("id2gene", []), ckpt.get("gene2id", {})


def predict_perturbation(
    model: FlowMatching,
    control_expr: Union[torch.Tensor, np.ndarray],
    pert_id: Union[int, torch.Tensor],
    n_ode_steps: int = 50,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """
    Predict gene expression after perturbation.
    control_expr: (n_cells, n_genes) or (n_genes,) log1p expression
    pert_id: int or (n_cells,) perturbation index
    Returns: (n_cells, n_genes) or (n_genes,) predicted log1p expression
    """
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    if isinstance(control_expr, np.ndarray):
        control_expr = torch.from_numpy(control_expr).float().to(device)
    else:
        control_expr = control_expr.float().to(device)
    if control_expr.dim() == 1:
        control_expr = control_expr.unsqueeze(0)
    if isinstance(pert_id, int):
        pert_id = torch.full((control_expr.size(0),), pert_id, device=device, dtype=torch.long)
    else:
        pert_id = torch.as_tensor(pert_id, device=device, dtype=torch.long)
    with torch.no_grad():
        pred = model.sample(control_expr, pert_id, num_steps=n_ode_steps, method="euler")
    return pred.cpu().numpy()


def predict_pseudo_bulk(
    model: FlowMatching,
    control_expr: np.ndarray,
    pert_id: int,
    n_cells: int = 1000,
    n_ode_steps: int = 50,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """
    Predict by sampling n_cells from control distribution (e.g. bootstrap),
    running flow for each, then mean. control_expr: (N, G) pool of control cells.
    Returns: (n_genes,) mean predicted expression.
    """
    rng = np.random.default_rng()
    idx = rng.choice(control_expr.shape[0], size=min(n_cells, control_expr.shape[0]), replace=True)
    cells = control_expr[idx]
    pred = predict_perturbation(model, cells, pert_id, n_ode_steps=n_ode_steps, device=device)
    return np.mean(pred, axis=0)
