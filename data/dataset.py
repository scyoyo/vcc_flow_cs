"""
Dataset utilities for flow matching on perturbation data.
Supports AnnData (e.g. Virtual Cell Challenge adata_Training.h5ad).
Builds (control, perturbed, pert_id) pairs for flow matching training.
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Optional, Dict, List, Tuple, Union
import logging

logger = logging.getLogger(__name__)

try:
    import anndata
    HAS_ANNDATA = True
except ImportError:
    HAS_ANNDATA = False


def get_perturbation_vocab(adata: "anndata.AnnData", control_label: str = "non-targeting") -> Tuple[Dict[str, int], List[str]]:
    """
    Build gene_symbol -> integer id from adata.obs['target_gene'].
    Control (non-targeting) is excluded from perturbation list; control samples
    are paired with perturbed, so we only need ids for perturbed targets.
    Returns: gene2id, id2gene (list, index = id)
    """
    if not HAS_ANNDATA:
        raise ImportError("anndata is required; install with: pip install anndata")
    targets = adata.obs["target_gene"].astype(str).values
    unique = sorted([t for t in np.unique(targets) if t != control_label])
    gene2id = {g: i for i, g in enumerate(unique)}
    id2gene = unique
    return gene2id, id2gene


def _get_expression_matrix(adata: "anndata.AnnData", layer: Optional[str] = None) -> np.ndarray:
    if layer and layer in adata.layers:
        X = adata.layers[layer]
    else:
        X = adata.X
    if hasattr(X, "toarray"):
        X = X.toarray()
    return np.asarray(X, dtype=np.float32)


def log1p_normalize(X: np.ndarray) -> np.ndarray:
    return np.log1p(X)


class PerturbationPairDataset(Dataset):
    """
    Pairs (x_0, x_1, pert_id) for flow matching.
    x_0 = control expression, x_1 = perturbed expression, pert_id = perturbation index.
    Control cells are sampled from adata; for each perturbed cell we pair with a random control.
    """

    def __init__(
        self,
        adata: "anndata.AnnData",
        control_label: str = "non-targeting",
        layer: Optional[str] = None,
        log1p: bool = True,
        gene_subset: Optional[np.ndarray] = None,
        n_genes: Optional[int] = None,
        max_pairs_per_pert: Optional[int] = None,
        seed: int = 0,
    ):
        if not HAS_ANNDATA:
            raise ImportError("anndata is required")
        self.control_label = control_label
        self.log1p = log1p
        rng = np.random.default_rng(seed)

        X = _get_expression_matrix(adata, layer)
        if log1p:
            X = log1p_normalize(X)

        obs = adata.obs
        if "target_gene" not in obs.columns:
            raise ValueError("adata.obs must have 'target_gene'")
        target_genes = obs["target_gene"].astype(str).values

        control_mask = target_genes == control_label
        pert_mask = ~control_mask

        self.control_idx = np.where(control_mask)[0]
        self.pert_idx = np.where(pert_mask)[0]
        self.pert_genes = target_genes[self.pert_idx]

        self.gene2id, self.id2gene = get_perturbation_vocab(adata, control_label)
        self.n_perturbations = len(self.id2gene)

        if gene_subset is not None:
            X = X[:, gene_subset]
        if n_genes is not None and X.shape[1] > n_genes:
            # Optionally subset to first n_genes (e.g. HVGs)
            X = X[:, :n_genes]

        self.X_control = X[self.control_idx]
        self.X_pert = X[self.pert_idx]
        self.pert_ids = np.array([self.gene2id[g] for g in self.pert_genes], dtype=np.int64)

        n_pairs = len(self.pert_idx)
        if max_pairs_per_pert is not None:
            # Subsample to balance / limit dataset size
            n_per_pert = max(1, max_pairs_per_pert)
            chosen = []
            for pid in range(self.n_perturbations):
                idx = np.where(self.pert_ids == pid)[0]
                if len(idx) > n_per_pert:
                    idx = rng.choice(idx, size=n_per_pert, replace=False)
                chosen.append(idx)
            chosen = np.concatenate(chosen)
            rng.shuffle(chosen)
            self.pair_indices = chosen
        else:
            self.pair_indices = np.arange(n_pairs)
            rng.shuffle(self.pair_indices)

        self.n_genes = X.shape[1]
        logger.info(
            "PerturbationPairDataset: n_genes=%d, n_perturbations=%d, n_pairs=%d",
            self.n_genes, self.n_perturbations, len(self.pair_indices),
        )

    def __len__(self) -> int:
        return len(self.pair_indices)

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        idx = self.pair_indices[i]
        x_1 = self.X_pert[idx]
        pert_id = self.pert_ids[idx]
        control_idx = np.random.randint(0, len(self.control_idx))
        x_0 = self.X_control[control_idx]
        return (
            torch.from_numpy(x_0),
            torch.from_numpy(x_1),
            pert_id,
        )


def collate_pairs(batch: List[Tuple[torch.Tensor, torch.Tensor, int]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x_0 = torch.stack([b[0] for b in batch])
    x_1 = torch.stack([b[1] for b in batch])
    pert_id = torch.tensor([b[2] for b in batch], dtype=torch.long)
    return x_0, x_1, pert_id


def create_dummy_adata(
    n_cells: int = 2000,
    n_genes: int = 500,
    n_perturbations: int = 20,
    control_label: str = "non-targeting",
) -> "anndata.AnnData":
    """Create a small dummy AnnData for testing without real challenge data."""
    if not HAS_ANNDATA:
        raise ImportError("anndata is required")
    rng = np.random.default_rng(42)
    n_control = n_cells // 2
    n_pert = n_cells - n_control
    genes = [f"gene_{i}" for i in range(n_genes)]
    target_genes = [control_label] * n_control + [f"PERT_{i % n_perturbations}" for i in range(n_pert)]
    X = rng.lognormal(0, 2, size=(n_cells, n_genes)).astype(np.float32)
    adata = anndata.AnnData(X, obs={"target_gene": target_genes}, var={"gene_name": genes})
    return adata
