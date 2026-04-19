"""
Utility functions for the Self-Pruning Neural Network project.

Provides reproducibility (seed setting), device detection, checkpoint
management, and logging configuration used across all modules.
"""

import os
import random
import logging
from typing import Optional

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Set random seeds for complete reproducibility.

    Seeds Python's random module, NumPy, PyTorch CPU, and PyTorch CUDA.
    Also forces deterministic cuDNN behavior at the cost of some performance.

    Args:
        seed: Integer seed value to use across all random generators.

    Returns:
        None
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logging.info(f"Random seed set to {seed} (deterministic mode enabled)")


def get_device() -> torch.device:
    """Detect and return the best available compute device.

    Prefers CUDA GPU if available, otherwise falls back to CPU.

    Args:
        None

    Returns:
        torch.device: The selected compute device (cuda or cpu).
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        logging.info(f"Using device: CUDA ({gpu_name})")
    else:
        device = torch.device("cpu")
        logging.info("Using device: CPU")
    return device


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    lambda_val: float,
    path: str,
) -> None:
    """Save a training checkpoint to disk.

    Persists model weights, optimizer state, epoch number, and lambda value
    for resumable training and post-hoc evaluation.

    Args:
        model: The neural network model to save.
        optimizer: The optimizer whose state to persist.
        epoch: Current epoch number (1-indexed).
        lambda_val: The sparsity regularization strength used in this experiment.
        path: File path where the checkpoint will be saved.

    Returns:
        None
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "lambda_val": lambda_val,
    }
    torch.save(checkpoint, path)
    logging.info(f"Checkpoint saved: {path}")


def load_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> int:
    """Load a training checkpoint from disk.

    Restores model weights and optionally optimizer state. Returns the
    epoch number at which the checkpoint was saved.

    Args:
        path: File path to the saved checkpoint.
        model: The model into which weights will be loaded.
        optimizer: Optional optimizer to restore state into.

    Returns:
        int: The epoch number stored in the checkpoint.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    epoch = checkpoint["epoch"]
    logging.info(f"Checkpoint loaded from {path} (epoch {epoch})")
    return epoch


def setup_logging(log_file: str) -> None:
    """Configure Python logging to write to both console and a file.

    Sets up a root logger with INFO level, formatting timestamps and
    log levels for easy debugging and experiment tracking.

    Args:
        log_file: Path to the log file. Parent directories are created if needed.

    Returns:
        None
    """
    os.makedirs(os.path.dirname(log_file) if os.path.dirname(log_file) else ".", exist_ok=True)

    # Clear any existing handlers to avoid duplicate output
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # File handler
    file_handler = logging.FileHandler(log_file, mode="w")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    logging.info(f"Logging initialized → console + {log_file}")
