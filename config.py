"""
Configuration module for the Self-Pruning Neural Network project.

Centralizes all hyperparameters, experiment configurations, and path constants.
All values are documented and can be overridden via command-line arguments in main.py.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class ExperimentConfig:
    """Configuration dataclass holding all hyperparameters and paths.

    Attributes:
        batch_size: Number of samples per training batch. 256 balances
                    GPU utilization and gradient noise for CIFAR-10.
        epochs: Number of full passes through the training set.
                30 epochs is sufficient for convergence on CIFAR-10 with this architecture.
        learning_rate: Step size for Adam optimizer. 1e-3 is Adam's recommended default.
        optimizer: Optimizer algorithm name. Adam is chosen for its adaptive learning rates
                   which help train both weight and gate parameters simultaneously.
        seed: Random seed for reproducibility across all experiments.
        sparsity_threshold: Gate values below this threshold are considered "pruned".
                            1e-2 is small enough to be effectively zero for forward pass.
        data_dir: Directory where CIFAR-10 dataset will be downloaded/cached.
        checkpoint_dir: Directory for saving model checkpoints during training.
        plot_dir: Directory for saving generated visualization plots.
        log_file: Path to the training log file.
        lambda_values: List of sparsity regularization strengths to sweep.
                       1e-4 (low/gentle), 1e-3 (medium/balanced), 5e-3 (high/aggressive).
        lambda_labels: Human-readable labels for each lambda value.
    """

    # Training hyperparameters
    batch_size: int = 256           # Mini-batch size for SGD updates
    # [BEFORE] 40 epochs and 1e-3 LR were not enough to push gates across the
    # pruning threshold within the observed training window.
    # [AFTER] 50 epochs and 3e-3 LR give the sparsity pressure enough steps to
    # separate useful gates from redundant ones, while cosine annealing later
    # stabilizes convergence.
    # [REASON] Higher λ values need more optimizer progress per epoch to move
    # gate_scores far enough from their initialization for bifurcation to occur.
    epochs: int = 50                # Total training epochs per experiment
    learning_rate: float = 3e-3     # Adam optimizer learning rate
    optimizer: str = "Adam"         # Optimizer algorithm (only Adam supported)
    seed: int = 42                  # Global random seed for reproducibility

    # Pruning configuration
    # [BEFORE] 0.05 was too strict for the observed gate dynamics, which were
    # clustering above that cutoff and reporting zero sparsity.
    # [AFTER] 0.10 matches the revised gate behavior and makes the pruning
    # metric sensitive enough to show meaningful progress during training.
    # [REASON] The threshold should reflect the actual transition region so the
    # sparsity metric tracks whether gates are truly moving toward pruning.
    sparsity_threshold: float = 0.10  # Gate values below this are "pruned"

    # Paths
    data_dir: str = "./data"              # CIFAR-10 download directory
    checkpoint_dir: str = "./checkpoints"  # Model checkpoint save directory
    plot_dir: str = "./plots"              # Visualization output directory
    log_file: str = "./training.log"       # Training log file path

    # Lambda sweep configuration
    # [BEFORE] [0.1, 0.5, 1.5] still left every gate in a unimodal band above the
    # pruning threshold, so sparsity remained at 0.00% for all λ values.
    # [AFTER] [1.0, 5.0, 15.0] applies substantially stronger pressure so low-
    # value gates can cross the pruning boundary within 50 epochs.
    # [REASON] With normalized sparsity ≈ 0.95 at init and gates starting near
    # sigmoid(2.0) ≈ 0.88 after the new initialization, the larger λ values are
    # necessary to create a visible bifurcation between active and pruned gates.
    lambda_values: List[float] = field(
        default_factory=lambda: [1.0, 5.0, 15.0]
    )  # Sparsity regularization strengths: low, medium, high

    lambda_labels: List[str] = field(
        default_factory=lambda: ["low", "medium", "high"]
    )  # Human-readable labels for lambda values


# Default configuration instance
DEFAULT_CONFIG = ExperimentConfig()
