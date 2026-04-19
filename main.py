"""
Main entry point for the Self-Pruning Neural Network experiments.

Orchestrates the complete pipeline: configuration, training across multiple
λ values, evaluation, gate analysis, results tabulation, and visualization.

Usage:
    python main.py                              # Run with default settings
    python main.py --lambda-values 1e-4 1e-3    # Custom λ sweep
    python main.py --epochs 50 --seed 123       # Override hyperparameters
    python main.py --skip-train                 # Eval from checkpoints only
"""

import argparse
import logging
import os
import time
from typing import List

import torch

from config import ExperimentConfig
from utils import setup_logging, get_device, set_seed, load_checkpoint
from model import SelfPruningNet
from train import run_experiment, get_cifar10_loaders
from evaluate import evaluate, compute_gate_stats, print_results_table
from visualize import (
    plot_gate_distribution,
    plot_all_gate_distributions,
    plot_training_curves,
    plot_sparsity_vs_accuracy,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments with defaults from config.py.

    Args:
        None

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    defaults = ExperimentConfig()

    parser = argparse.ArgumentParser(
        description="Self-Pruning Neural Network — CIFAR-10 Experiments",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--epochs", type=int, default=defaults.epochs,
        help="Number of training epochs per experiment",
    )
    parser.add_argument(
        "--batch-size", type=int, default=defaults.batch_size,
        help="Mini-batch size for training",
    )
    parser.add_argument(
        "--lambda-values", type=float, nargs="+",
        default=defaults.lambda_values,
        help="Space-separated list of λ values for the sparsity sweep",
    )
    parser.add_argument(
        "--seed", type=int, default=defaults.seed,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--data-dir", type=str, default=defaults.data_dir,
        help="Directory for CIFAR-10 dataset",
    )
    parser.add_argument(
        "--skip-train", action="store_true",
        help="Skip training and load from checkpoints for evaluation only",
    )
    return parser.parse_args()


def load_from_checkpoints(
    config: ExperimentConfig, device: torch.device
) -> List[dict]:
    """Load trained models from checkpoints for evaluation.

    Args:
        config: Experiment configuration.
        device: Compute device.

    Returns:
        List of experiment result dicts with loaded models.
    """
    results = []
    _, test_loader = get_cifar10_loaders(config.batch_size, config.data_dir)

    for lam in config.lambda_values:
        ckpt_dir = os.path.join(config.checkpoint_dir, f"lambda_{lam}")
        ckpt_path = os.path.join(ckpt_dir, f"epoch_{config.epochs}.pt")

        if not os.path.exists(ckpt_path):
            logging.warning(f"Checkpoint not found: {ckpt_path}, skipping λ={lam}")
            continue

        model = SelfPruningNet().to(device)
        load_checkpoint(ckpt_path, model)
        model.eval()

        test_metrics = evaluate(model, test_loader, device)
        sparsity = model.get_sparsity_level(config.sparsity_threshold)

        model = model.cpu()
        results.append({
            "lambda": lam,
            "test_acc": test_metrics["test_acc"],
            "test_loss": test_metrics["test_loss"],
            "sparsity_level": sparsity,
            "history": [],
            "model": model,
        })
        logging.info(
            f"Loaded λ={lam}: Acc={test_metrics['test_acc']:.2f}%, "
            f"Sparsity={sparsity:.4f}"
        )

    return results


def main() -> None:
    """Main pipeline: train, evaluate, analyze, and visualize.

    Args:
        None

    Returns:
        None
    """
    args = parse_args()

    # Build config from args
    config = ExperimentConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lambda_values=args.lambda_values,
        seed=args.seed,
        data_dir=args.data_dir,
    )

    # Setup
    setup_logging(config.log_file)
    logging.info("=" * 70)
    logging.info("SELF-PRUNING NEURAL NETWORK — CIFAR-10 EXPERIMENT SUITE")
    logging.info("=" * 70)
    logging.info(f"Config: {config}")

    start_time = time.time()
    device = get_device()

    # ── Step 1: Run experiments (or load from checkpoints) ──
    if args.skip_train:
        logging.info("--skip-train: Loading models from checkpoints")
        all_results = load_from_checkpoints(config, device)
        if not all_results:
            logging.error("No checkpoints found. Run training first.")
            return
    else:
        all_results = []
        for lam in config.lambda_values:
            result = run_experiment(lam, config)
            all_results.append(result)

    # ── Step 2: Print results table ──
    logging.info("\n" + "=" * 70)
    logging.info("RESULTS SUMMARY")
    logging.info("=" * 70)
    print_results_table(all_results)

    # ── Step 3: Compute gate stats for the best model (highest accuracy) ──
    best_result = max(all_results, key=lambda r: r["test_acc"])
    best_gate_stats = compute_gate_stats(best_result["model"])
    logging.info(
        f"Best model: λ={best_result['lambda']:.1e} | "
        f"Acc={best_result['test_acc']:.2f}% | "
        f"Sparsity={best_result['sparsity_level']*100:.1f}% | "
        f"Gates near 0: {best_gate_stats['pct_near_zero']*100:.1f}% | "
        f"Gates near 1: {best_gate_stats['pct_near_one']*100:.1f}%"
    )

    # ── Step 4: Generate all plots ──
    os.makedirs(config.plot_dir, exist_ok=True)

    # Plot 1: Gate distribution for the best model
    plot_gate_distribution(
        best_gate_stats,
        best_result["lambda"],
        os.path.join(config.plot_dir, "gate_distribution_best.png"),
    )

    # Plot 2: Side-by-side gate distributions for all λ values
    plot_all_gate_distributions(
        all_results,
        os.path.join(config.plot_dir, "gate_distributions_all.png"),
    )

    # Plot 3: Training curves (accuracy and loss over epochs)
    if not args.skip_train:
        plot_training_curves(
            all_results,
            os.path.join(config.plot_dir, "training_curves.png"),
        )

    # Plot 4: Sparsity vs. accuracy trade-off
    plot_sparsity_vs_accuracy(
        all_results,
        os.path.join(config.plot_dir, "sparsity_vs_accuracy.png"),
    )

    # ── Step 5: Final summary ──
    elapsed = time.time() - start_time
    logging.info(f"\nTotal runtime: {elapsed / 60:.1f} minutes")

    # Print summary banner
    banner = f"""
╔══════════════════════════════════════════════════════════════╗
║              EXPERIMENT COMPLETE — SUMMARY                  ║
╠══════════════════════════════════════════════════════════════╣
║  Best λ:           {best_result['lambda']:<40.1e} ║
║  Test Accuracy:    {best_result['test_acc']:<40.2f} ║
║  Sparsity Level:   {best_result['sparsity_level']*100:<39.1f}%║
║  Total Runtime:    {elapsed/60:<39.1f}m║
╚══════════════════════════════════════════════════════════════╝
"""
    print(banner)
    logging.info(banner)


if __name__ == "__main__":
    main()
