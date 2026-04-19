# Self-Pruning Neural Networks on CIFAR-10

Learnable per-weight gates plus L1-style sparsity pressure train a dense network to **switch off redundant connections during optimization**—no separate pruning schedule or magnitude heuristic. The experiment shows that aggressive masking can coexist with stable accuracy when the base model has slack capacity.

---

## Overview

Each linear weight is multiplied by **σ(gate_score)** so effective weights live in a bounded range. Classification loss trains weights and gates jointly; a λ-weighted penalty on gate activations pushes mass toward zero unless task gradients justify keeping a connection active.

---

## Key Results

| λ | Test accuracy | Sparsity (gates below threshold) |
|---|----------------|-------------------------------------|
| **1.0** | 63.56% | 21.87% |
| **5.0** | 63.89% | 65.44% |
| **15.0** | **64.33%** | **85.62%** |

**Best headline setting:** λ = **15.0** → **64.33%** test accuracy at **85.62%** sparsity (mean gate **0.0617**).

**Balanced operating point:** λ = **5.0** → **63.89%** accuracy with **65.44%** sparsity—large compression with accuracy essentially unchanged versus λ = 1.0 (**63.56%**).

Across all three runs, accuracy spans less than **0.8** percentage points while sparsity rises sharply—consistent with strong **over-parameterization** for this FC baseline on CIFAR-10.

---

## How It Works

1. **Effective weight:** `w_eff = w · σ(g)` with unconstrained `g` per weight.
2. **Loss:** `L = CrossEntropy + λ · (1/N) · Σ σ(g_i)` so the sparsity term matches the scale of the classification loss (N = number of gates).
3. **Competition:** Task gradients move important gates up; the sparsity term drives the rest down—redundant links get pruned in place.

---

## Results (Visuals)

Figures are written to `plots/` after `main.py` runs.

| File | What it shows |
|------|----------------|
| `training_curves.png` | Training/validation loss and accuracy over **50** epochs for each λ—higher λ starts with a much larger total loss (sparsity term at init) but converges to similar classification quality. |
| `sparsity_vs_accuracy.png` | Sparsity–accuracy trade-off for the sweep: sparsity increases monotonically with λ while accuracy **does not** fall. |
| `gate_distributions_all.png` | Side-by-side gate histograms: low λ leaves a broad mass; high λ collapses most mass **near 0** with a thin tail. |
| `gate_distribution_best.png` | Best-run gate histogram: **strong near-zero concentration** and rapid decay—typical of a network where the sparsity term has “won” for most connections. |

Text table: `results_table.txt` · full run log: `training.log`.

---

## How to Run

**Requirements:** Python ≥ 3.9, `torch` ≥ 2.0, `torchvision` ≥ 0.15, `matplotlib` ≥ 3.7, `numpy` ≥ 1.24, `tabulate` ≥ 0.9 (see `requirements.txt`).

```bash
git clone <repo>
cd self_pruning_nn
pip install -r requirements.txt
```

```bash
# Default: train + evaluate for λ ∈ {1, 5, 15}
python main.py

# Custom sweep
python main.py --lambda-values 1.0 5.0 15.0

# Evaluate from checkpoints only
python main.py --skip-train

# Override schedule
python main.py --epochs 50 --learning-rate 3e-3
```

---

## Project Structure

```
self_pruning_nn/
├── main.py           # CLI and pipeline
├── model.py          # PrunableLinear, SelfPruningNet
├── train.py          # Loop, sparsity loss, LR schedule
├── evaluate.py       # Test metrics & sparsity
├── visualize.py      # Plot generation
├── config.py         # Defaults (threshold, λ list, paths)
├── utils.py          # Seeds, logging, checkpoints
├── report.md         # Technical write-up
├── requirements.txt
├── checkpoints/      # Per-λ checkpoints
└── plots/            # Figures (PNG)
```

---

## Key Insights

- **Sparse masking did not hurt accuracy here.** The strongest λ modestly **improved** test accuracy versus mild regularization—consistent with sparsity acting as **implicit regularization** on noisy/redundant weights (not proven without a no-sparsity baseline).
- **Monotone sparsity, flat accuracy** implies the baseline has far more degrees of freedom than needed for this task; pruning **85.62%** of gated connections still leaves enough signal paths.
- **Gate histograms reflect who wins the tug-of-war:** at high λ, classification gradients rarely overcome uniform sparsity pressure, so mass piles **near zero** rather than forming a clean “on” cluster near 1—interpretable as **capacity slack plus aggressive λ**, not a broken gate mechanism.
- **Normalization of the sparsity term by N** makes λ comparable across widths and avoids dwarfing cross-entropy—essential for meaningful sweeps.

For derivations, failure modes addressed during implementation, and limitations, see **`report.md`**.
