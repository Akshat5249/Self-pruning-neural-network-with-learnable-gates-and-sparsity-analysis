"""
Evaluation module for the Self-Pruning Neural Network.

Provides functions for test-set evaluation, gate statistics computation,
and formatted results table output.
"""

import logging
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model import SelfPruningNet, PrunableLinear


def evaluate(
    model: SelfPruningNet, loader: DataLoader, device: torch.device
) -> Dict[str, float]:
    """Evaluate model accuracy and loss on a data loader.

    Args:
        model: The trained SelfPruningNet model.
        loader: Data loader (typically the test set).
        device: Compute device (CPU or CUDA).

    Returns:
        dict with keys: 'test_acc' (percentage), 'test_loss' (average cross-entropy).
    """
    model.eval()
    criterion = nn.CrossEntropyLoss()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = logits.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    return {
        "test_acc": 100.0 * correct / total,
        "test_loss": running_loss / total,
    }


def compute_gate_stats(model: SelfPruningNet) -> Dict:
    """Collect and analyze gate values across all PrunableLinear layers.

    Gathers all sigmoid(gate_scores) values into a flat numpy array and
    computes summary statistics useful for understanding the network's
    learned pruning structure.

    Args:
        model: A trained SelfPruningNet model.

    Returns:
        dict with keys:
            - 'all_gates': np.ndarray of all gate values (flat).
            - 'mean': Mean gate value across all connections.
            - 'std': Standard deviation of gate values.
            - 'pct_near_zero': Fraction of gates < 0.01 (effectively pruned).
            - 'pct_near_one': Fraction of gates > 0.99 (fully active).
    """
    all_gates = []
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = module.get_gates().cpu().numpy().flatten()
            all_gates.append(gates)

    all_gates = np.concatenate(all_gates)
    return {
        "all_gates": all_gates,
        "mean": float(np.mean(all_gates)),
        "std": float(np.std(all_gates)),
        "pct_near_zero": float(np.mean(all_gates < 1e-2)),
        "pct_near_one": float(np.mean(all_gates > 0.99)),
    }


def print_results_table(
    experiment_results: List[Dict], save_path: str = "results_table.txt"
) -> None:
    """Print and save a formatted results table for all experiments.

    Outputs a clean ASCII table with Lambda, Test Accuracy, Sparsity Level,
    and Mean Gate Value columns.

    Args:
        experiment_results: List of experiment result dicts, each containing
                           'lambda', 'test_acc', 'sparsity_level', and 'model'.
        save_path: File path to save the table text. Default: 'results_table.txt'.

    Returns:
        None
    """
    # Compute gate stats for each experiment
    rows = []
    for result in experiment_results:
        gate_stats = compute_gate_stats(result["model"])
        rows.append({
            "lambda": result["lambda"],
            "test_acc": result["test_acc"],
            "sparsity": result["sparsity_level"] * 100.0,
            "mean_gate": gate_stats["mean"],
        })

    # Build table
    header = f"{'Lambda (λ)':>12} | {'Test Accuracy (%)':>18} | {'Sparsity Level (%)':>19} | {'Mean Gate Value':>16}"
    separator = "-" * len(header)
    lines = [separator, header, separator]
    for row in rows:
        line = (
            f"{row['lambda']:>12.1e} | "
            f"{row['test_acc']:>18.2f} | "
            f"{row['sparsity']:>19.2f} | "
            f"{row['mean_gate']:>16.4f}"
        )
        lines.append(line)
    lines.append(separator)

    table_str = "\n".join(lines)

    # Print to console
    logging.info("\n" + table_str)
    print("\n" + table_str + "\n")

    # Save to file
    with open(save_path, "w") as f:
        f.write(table_str + "\n")
    logging.info(f"Results table saved to {save_path}")
