# Go-with-the-Flow: Flow Matching for Perturbation Response

Implementation of the **Altos Labs** (Generalist Prize) approach from the [Virtual Cell Challenge 2025](https://arcinstitute.org/news/virtual-cell-challenge-2025-wrap-up): a flow matching generative model in gene expression space with a customized U-Net, to infer heterogeneous cellular responses to perturbations.

## Method (from wrap-up)

- **Flow matching** in gene expression space: learn time-dependent velocity field to transport control → perturbed expression.
- **Customized U-Net** parameterizes the velocity; conditioning on perturbation (target gene) and time.
- **Training**: OT path — sample \(t\), \(x_t = (1-t)x_0 + t x_1\), target \(u_t = x_1 - x_0\), loss = MSE(\(v_\theta(x_t, t)\), \(u_t\)).
- **Inference**: ODE integration from \(t=0\) to \(1\): start from control \(x_0\), integrate \(\mathrm{d}x/\mathrm{d}t = v_\theta(x, t)\).

## Project layout

- `models/unet.py` — U-Net for gene expression vectors (encoder–decoder + skip connections).
- `models/flow_matching.py` — Flow matching loss and ODE sampling.
- `data/dataset.py` — AnnData loading, (control, perturbed, pert_id) pairs.
- `train.py` — Training script.
- `inference.py` — Predict perturbed expression from control + pert_id.
- `go_with_the_flow_colab.ipynb` — **Google Colab notebook** (install + train + infer).

## Quick start (local)

```bash
pip install -r requirements.txt
# Dummy data (no download)
python train.py --dummy --epochs 5 --save ckpt.pt
# With Challenge training data
python train.py --adata adata_Training.h5ad --epochs 10 --save ckpt.pt
```

## Google Colab

Open **`go_with_the_flow_colab.ipynb`** in Colab. It:

1. Installs `torch`, `anndata`, `numpy`.
2. Uses the repo code (clone or upload `vcc_flow_cursor`).
3. Trains on **dummy data** by default (no external files).
4. Optionally loads real data from Drive or path and runs inference.

Runtime: **GPU** recommended (T4 is enough for dummy/small data).

## Data

- **Virtual Cell Challenge**: [Training data](https://virtualcellchallenge.org/datasets) (`adata_Training.h5ad`) — 221,273 cells × 18,080 genes, 150 perturbations + control.
- `obs['target_gene']`: `"non-targeting"` = control; others = perturbed gene symbol.
- Expression: use raw counts and log1p in the pipeline (dataset applies log1p by default).

## License

MIT.
