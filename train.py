"""
Training module for the Self-Pruning Neural Network.

Handles CIFAR-10 data loading with standard augmentations, the training loop
with combined classification + sparsity loss, and experiment orchestration
across multiple λ values for the sparsity sweep.
"""

import os
import logging
from typing import Tuple, Dict, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

from model import SelfPruningNet, PrunableLinear
from config import ExperimentConfig
from utils import set_seed, get_device, save_checkpoint


def get_cifar10_loaders(
    batch_size: int, data_dir: str
) -> Tuple[DataLoader, DataLoader]:
    """Create CIFAR-10 train and test data loaders with standard augmentations.

    Training transforms: RandomHorizontalFlip, RandomCrop(32, padding=4),
    ToTensor, Normalize. Test transforms: ToTensor, Normalize only.

    Args:
        batch_size: Number of samples per batch.
        data_dir: Directory to download/cache CIFAR-10 data.

    Returns:
        Tuple of (train_loader, test_loader).
    """
    # CIFAR-10 channel-wise mean and std (precomputed from the training set)
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)

    # Training transforms: augmentation + normalization
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    # Test transforms: normalization only (no augmentation)
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=train_transform
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=test_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    logging.info(
        f"CIFAR-10 loaded: {len(train_dataset)} train, {len(test_dataset)} test "
        f"(batch_size={batch_size})"
    )
    return train_loader, test_loader


def train_one_epoch(
    model: SelfPruningNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    lambda_sparse: float,
    device: torch.device,
) -> Dict[str, float]:
    """Train the model for one epoch with combined classification + sparsity loss.

    Total loss = CrossEntropy(logits, labels) + λ · Σ σ(g_ij)

    The classification loss drives accuracy, while the sparsity loss pushes
    gate values toward zero. The balance between them is controlled by λ.

    Args:
        model: The SelfPruningNet model to train.
        loader: Training data loader.
        optimizer: The optimizer (e.g., Adam) for weight and gate updates.
        lambda_sparse: Sparsity regularization strength (λ).
        device: Compute device (CPU or CUDA).

    Returns:
        dict with keys: 'train_loss', 'cls_loss', 'sparsity_loss', 'train_acc'.
    """
    model.train()
    criterion = nn.CrossEntropyLoss()

    running_total_loss = 0.0
    running_cls_loss = 0.0
    running_sparse_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)

        # Forward pass: compute class logits
        logits = model(images)

        # Classification loss (cross-entropy)
        cls_loss = criterion(logits, labels)

        # Sparsity loss: L1 norm of sigmoid(gate_scores) across all layers
        sparsity_loss = model.total_sparsity_loss()

        # Combined loss: task objective + sparsity regularization
        total_loss = cls_loss + lambda_sparse * sparsity_loss

        # Backward pass and parameter update
        optimizer.zero_grad()
        total_loss.backward()  # Gradients flow to both weights and gate_scores
        optimizer.step()

        # Track metrics
        running_total_loss += total_loss.item() * images.size(0)
        running_cls_loss += cls_loss.item() * images.size(0)
        running_sparse_loss += sparsity_loss.item() * images.size(0)
        _, predicted = logits.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    n = total
    return {
        "train_loss": running_total_loss / n,
        "cls_loss": running_cls_loss / n,
        "sparsity_loss": running_sparse_loss / n,
        "train_acc": 100.0 * correct / n,
    }


def log_gate_diagnostics(model: SelfPruningNet, epoch: int, logger: logging.Logger) -> None:
    """Log gate movement diagnostics after each epoch.

    Args:
        model: The trained model whose gates should be inspected.
        epoch: Current epoch number for logging context.
        logger: Logger used for training output.

    Returns:
        None.
    """
    all_gates = []
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores).detach().cpu()
            all_gates.append(gates.flatten())
    if not all_gates:
        logger.info("  Gate diagnostics — no prunable layers found")
        return

    all_gates = torch.cat(all_gates)
    logger.info(
        f"  Gate diagnostics — min: {all_gates.min():.4f} | "
        f"below_0.5: {(all_gates < 0.5).float().mean()*100:.2f}% | "
        f"above_0.9: {(all_gates > 0.9).float().mean()*100:.2f}%"
    )


def run_experiment(lambda_sparse: float, config: ExperimentConfig) -> Dict:
    """Run a complete training experiment for a single λ value.

    Creates a fresh model, trains it for config.epochs, saves checkpoints, and
    returns the complete training history and final metrics.

    Args:
        lambda_sparse: Sparsity regularization strength (λ) for this run.
        config: Experiment configuration dataclass.

    Returns:
        dict with keys:
            - 'lambda': The λ value used.
            - 'test_acc': Final test accuracy (%).
            - 'sparsity_level': Final sparsity level (fraction of pruned gates).
            - 'history': List of per-epoch metric dicts.
            - 'model': The trained model (on CPU for later evaluation).
    """
    # Set all seeds for reproducibility (same seed across all λ values)
    set_seed(config.seed)

    device = get_device()

    logging.info("=" * 70)
    logging.info(f"EXPERIMENT: λ = {lambda_sparse}")
    logging.info("=" * 70)

    # Create fresh model and optimizer
    model = SelfPruningNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    # [BEFORE] Constant learning rate updates made gate movement too slow at high λ.
    # [AFTER] Cosine annealing starts with a stronger step size and gradually
    # settles the optimizer once gate populations separate.
    # [REASON] The extra early progress is needed to move gates across the pruning
    # threshold within the shorter 50-epoch window.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.epochs,
        eta_min=1e-4,
    )

    # Log parameter counts
    param_info = model.count_parameters()
    logging.info(
        f"Parameters — total: {param_info['total']:,}, "
        f"weights: {param_info['weight_params']:,}, "
        f"gates: {param_info['gate_params']:,}"
    )

    # Load data
    train_loader, test_loader = get_cifar10_loaders(
        config.batch_size, config.data_dir
    )

    # Checkpoint directory for this λ
    ckpt_dir = os.path.join(config.checkpoint_dir, f"lambda_{lambda_sparse}")
    os.makedirs(ckpt_dir, exist_ok=True)

    history: List[Dict] = []

    for epoch in range(1, config.epochs + 1):
        # Train one epoch
        epoch_metrics = train_one_epoch(
            model, train_loader, optimizer, lambda_sparse, device
        )

        scheduler.step()

        # Compute current sparsity level
        sparsity = model.get_sparsity_level(config.sparsity_threshold)
        epoch_metrics["sparsity_level"] = sparsity
        epoch_metrics["epoch"] = epoch
        history.append(epoch_metrics)

        # Log progress
        logging.info(
            f"Epoch {epoch:3d}/{config.epochs} | "
            f"Loss: {epoch_metrics['train_loss']:.4f} "
            f"(cls: {epoch_metrics['cls_loss']:.4f}, "
            f"sparse: {epoch_metrics['sparsity_loss']:.1f}) | "
            f"Acc: {epoch_metrics['train_acc']:.2f}% | "
            f"Sparsity: {sparsity:.4f}"
        )
        log_gate_diagnostics(model, epoch, logging)

        # Save checkpoint every 10 epochs and at the final epoch
        if epoch % 10 == 0 or epoch == config.epochs:
            ckpt_path = os.path.join(ckpt_dir, f"epoch_{epoch}.pt")
            save_checkpoint(model, optimizer, epoch, lambda_sparse, ckpt_path)

    # Final evaluation on test set
    from evaluate import evaluate
    model.eval()
    test_metrics = evaluate(model, test_loader, device)
    final_sparsity = model.get_sparsity_level(config.sparsity_threshold)

    logging.info(
        f"FINAL (λ={lambda_sparse}): Test Acc = {test_metrics['test_acc']:.2f}%, "
        f"Sparsity = {final_sparsity:.4f}"
    )

    # Move model to CPU for storage
    model = model.cpu()

    return {
        "lambda": lambda_sparse,
        "test_acc": test_metrics["test_acc"],
        "test_loss": test_metrics["test_loss"],
        "sparsity_level": final_sparsity,
        "history": history,
        "model": model,
    }
