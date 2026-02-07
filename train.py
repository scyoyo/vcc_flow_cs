"""
Training script for flow matching model (Altos Labs style).
Usage:
  python train.py --dummy   # small dummy data, for quick test
  python train.py --adata path/to/adata_Training.h5ad --epochs 10
"""

import argparse
import os
import torch
from torch.utils.data import DataLoader

from models.flow_matching import FlowMatching
from data.dataset import (
    PerturbationPairDataset,
    collate_pairs,
    create_dummy_adata,
    get_perturbation_vocab,
)


def train_one_epoch(model: FlowMatching, loader: DataLoader, optimizer: torch.optim.Optimizer, device: torch.device) -> float:
    model.train()
    total_loss = 0.0
    n = 0
    for x_0, x_1, pert_id in loader:
        x_0, x_1, pert_id = x_0.to(device), x_1.to(device), pert_id.to(device)
        optimizer.zero_grad()
        loss = model.flow_matching_loss(x_0, x_1, pert_id)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * x_0.size(0)
        n += x_0.size(0)
    return total_loss / max(n, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adata", type=str, default=None, help="Path to adata_Training.h5ad (or similar)")
    p.add_argument("--dummy", action="store_true", help="Use dummy data (no download)")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--n_genes", type=int, default=None, help="Subset to first n_genes (for speed)")
    p.add_argument("--max_pairs", type=int, default=None, help="Max pairs per perturbation (subsample)")
    p.add_argument("--hidden_dims", type=str, default="512,256,128", help="Comma-separated hidden dims")
    p.add_argument("--save", type=str, default=None, help="Path to save checkpoint")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.dummy:
        adata = create_dummy_adata(n_cells=2000, n_genes=500, n_perturbations=20)
        print("Using dummy data: 2000 cells, 500 genes, 20 perturbations")
    else:
        if not args.adata or not os.path.isfile(args.adata):
            raise FileNotFoundError("Provide --adata path to adata_Training.h5ad or use --dummy")
        import anndata
        adata = anndata.read_h5ad(args.adata)
        print(f"Loaded adata: {adata.n_obs} cells, {adata.n_vars} genes")

    dataset = PerturbationPairDataset(
        adata,
        control_label="non-targeting",
        log1p=True,
        n_genes=args.n_genes,
        max_pairs_per_pert=args.max_pairs,
        seed=args.seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_pairs,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    hidden_dims = [int(x) for x in args.hidden_dims.split(",")]
    model = FlowMatching(
        n_genes=dataset.n_genes,
        n_perturbations=dataset.n_perturbations,
        hidden_dims=hidden_dims,
        dropout=0.1,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)

    for epoch in range(args.epochs):
        loss = train_one_epoch(model, loader, optimizer, device)
        print(f"Epoch {epoch+1}/{args.epochs}  loss={loss:.6f}")

    if args.save:
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        torch.save({
            "model_state": model.state_dict(),
            "n_genes": dataset.n_genes,
            "n_perturbations": dataset.n_perturbations,
            "id2gene": dataset.id2gene,
            "gene2id": dataset.gene2id,
        }, args.save)
        print(f"Saved to {args.save}")


if __name__ == "__main__":
    main()
