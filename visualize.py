"""
Visualization module for the Self-Pruning Neural Network.

Generates publication-quality matplotlib plots for gate distributions,
training curves, and the sparsity-accuracy trade-off. All plots use a
consistent color scheme and are saved as high-resolution PNGs.
"""

import os
import logging
from typing import Dict, List

import numpy as np
import matplotlib.pyplot as plt
import matplotlib

# Use non-interactive backend for server/CI compatibility
matplotlib.use("Agg")

# Consistent color palette across all plots
COLORS = ["#2196F3", "#FF9800", "#E91E63"]  # Blue, Orange, Pink
BACKGROUND = "#FAFAFA"
GRID_COLOR = "#E0E0E0"

# Global plot styling
plt.rcParams.update({
    "figure.facecolor": BACKGROUND,
    "axes.facecolor": "#FFFFFF",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.color": GRID_COLOR,
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
})


def _ensure_dir(path: str) -> None:
    """Create parent directories for a file path if they don't exist.

    Args:
        path: File path whose parent directories should be created.

    Returns:
        None
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)


def plot_gate_distribution(
    gate_stats_dict: Dict, lambda_val: float, save_path: str
) -> None:
    """Plot a histogram of gate values for a single experiment.

    The expected distribution is bimodal: a large spike near 0 (pruned
    connections) and a smaller cluster near 1 (active connections).

    Args:
        gate_stats_dict: Output of compute_gate_stats(), containing 'all_gates',
                         'pct_near_zero', and 'mean' keys.
        lambda_val: The λ value used in this experiment (for labeling).
        save_path: File path to save the plot (PNG).

    Returns:
        None
    """
    _ensure_dir(save_path)
    fig, ax = plt.subplots(figsize=(8, 5))

    gates = gate_stats_dict["all_gates"]
    ax.hist(gates, bins=100, range=(0, 1), color=COLORS[0], alpha=0.8,
            edgecolor="white", linewidth=0.5)

    ax.set_xlabel("Gate Value (σ(g))")
    ax.set_ylabel("Count")
    ax.set_title(f"Gate Distribution — λ = {lambda_val:.1e}")
    ax.set_xlim(0, 1)

    # Annotate with key statistics
    sparsity_pct = gate_stats_dict["pct_near_zero"] * 100
    mean_gate = gate_stats_dict["mean"]
    stats_text = (
        f"Sparsity: {sparsity_pct:.1f}%\n"
        f"Mean gate: {mean_gate:.4f}"
    )
    ax.text(
        0.95, 0.95, stats_text, transform=ax.transAxes,
        verticalalignment="top", horizontalalignment="right",
        fontsize=10, bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                                edgecolor=GRID_COLOR, alpha=0.9),
    )

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logging.info(f"Plot saved: {save_path}")


def plot_all_gate_distributions(
    all_experiment_results: List[Dict], save_path: str
) -> None:
    """Plot gate distributions for all λ values side by side.

    Creates a 1×3 subplot grid, each showing the gate histogram for one λ.

    Args:
        all_experiment_results: List of experiment result dicts, each containing
                                'lambda', 'model', and 'sparsity_level' keys.
        save_path: File path to save the combined plot (PNG).

    Returns:
        None
    """
    from evaluate import compute_gate_stats

    _ensure_dir(save_path)
    n = len(all_experiment_results)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5), sharey=True)

    if n == 1:
        axes = [axes]

    for i, result in enumerate(all_experiment_results):
        ax = axes[i]
        gate_stats = compute_gate_stats(result["model"])
        gates = gate_stats["all_gates"]

        ax.hist(gates, bins=100, range=(0, 1), color=COLORS[i % len(COLORS)],
                alpha=0.8, edgecolor="white", linewidth=0.5)

        sparsity_pct = result["sparsity_level"] * 100
        ax.set_title(f"λ = {result['lambda']:.1e}\nSparsity: {sparsity_pct:.1f}%")
        ax.set_xlabel("Gate Value (σ(g))")
        ax.set_xlim(0, 1)

        if i == 0:
            ax.set_ylabel("Count")

    plt.suptitle("Gate Distributions Across λ Values", fontsize=14, y=1.02)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logging.info(f"Plot saved: {save_path}")


def plot_training_curves(
    all_experiment_results: List[Dict], save_path: str
) -> None:
    """Plot training accuracy and total loss curves for all λ values.

    Creates a 2×1 subplot: top panel shows train accuracy over epochs,
    bottom panel shows total loss over epochs. Each λ gets its own line.

    Args:
        all_experiment_results: List of experiment result dicts, each containing
                                'lambda' and 'history' (list of per-epoch dicts) keys.
        save_path: File path to save the plot (PNG).

    Returns:
        None
    """
    _ensure_dir(save_path)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    for i, result in enumerate(all_experiment_results):
        lam = result["lambda"]
        history = result["history"]
        epochs = [h["epoch"] for h in history]
        accs = [h["train_acc"] for h in history]
        losses = [h["train_loss"] for h in history]
        color = COLORS[i % len(COLORS)]

        ax1.plot(epochs, accs, color=color, linewidth=2, label=f"λ = {lam:.1e}",
                 marker="o", markersize=3)
        ax2.plot(epochs, losses, color=color, linewidth=2, label=f"λ = {lam:.1e}",
                 marker="o", markersize=3)

    ax1.set_ylabel("Train Accuracy (%)")
    ax1.set_title("Training Accuracy Over Epochs")
    ax1.legend(loc="lower right")

    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Total Loss")
    ax2.set_title("Total Training Loss Over Epochs")
    ax2.legend(loc="upper right")

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logging.info(f"Plot saved: {save_path}")


def plot_sparsity_vs_accuracy(
    experiment_results: List[Dict], save_path: str
) -> None:
    """Plot the sparsity-accuracy trade-off as a scatter + line plot.

    X-axis: sparsity level (%), Y-axis: test accuracy (%).
    Each point is annotated with its λ value.

    Args:
        experiment_results: List of experiment result dicts, each containing
                           'lambda', 'test_acc', and 'sparsity_level' keys.
        save_path: File path to save the plot (PNG).

    Returns:
        None
    """
    _ensure_dir(save_path)
    fig, ax = plt.subplots(figsize=(8, 6))

    # Sort by sparsity for a clean connecting line
    sorted_results = sorted(experiment_results, key=lambda r: r["sparsity_level"])

    sparsities = [r["sparsity_level"] * 100 for r in sorted_results]
    accuracies = [r["test_acc"] for r in sorted_results]
    lambdas = [r["lambda"] for r in sorted_results]

    # Plot connecting line
    ax.plot(sparsities, accuracies, color=COLORS[0], linewidth=2,
            linestyle="--", alpha=0.6, zorder=1)

    # Plot scatter points
    ax.scatter(sparsities, accuracies, color=COLORS[1], s=120,
               edgecolors="white", linewidth=2, zorder=2)

    # Annotate each point with its λ value
    for x, y, lam in zip(sparsities, accuracies, lambdas):
        ax.annotate(
            f"λ={lam:.1e}",
            (x, y),
            textcoords="offset points",
            xytext=(10, 10),
            fontsize=9,
            arrowprops=dict(arrowstyle="->", color="gray", lw=0.8),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                     edgecolor=GRID_COLOR, alpha=0.9),
        )

    ax.set_xlabel("Sparsity Level (%)")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Sparsity vs. Accuracy Trade-off")

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logging.info(f"Plot saved: {save_path}")
