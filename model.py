"""
Model definitions for the Self-Pruning Neural Network.

This module implements the core innovation: learnable gate parameters that allow
the network to prune itself DURING training rather than after. Each weight has an
associated gate score that passes through a sigmoid to produce a gate in (0, 1).
The gate multiplies the weight element-wise, effectively scaling each connection.

═══════════════════════════════════════════════════════════════════════════════
MATHEMATICAL FORMULATION — GATED FORWARD PASS
═══════════════════════════════════════════════════════════════════════════════

Standard linear layer:   y = Wx + b
Gated linear layer:      y = (W ⊙ σ(G)) x + b

where:
  W ∈ ℝ^{out × in}    — learnable weight matrix (initialized via Kaiming)
    G ∈ ℝ^{out × in}    — learnable gate score matrix (initialized with noise)
  σ(·)                 — element-wise sigmoid function, σ(g) = 1/(1+e^{-g})
  ⊙                    — Hadamard (element-wise) product
  b ∈ ℝ^{out}         — bias vector

The effective weight for connection (i,j) is:  w_eff_ij = w_ij · σ(g_ij)

═══════════════════════════════════════════════════════════════════════════════
WHY L1 ON SIGMOID GATES PROMOTES EXACT ZEROS (SPARSITY)
═══════════════════════════════════════════════════════════════════════════════

The sparsity regularization term is:  L_sparse = Σ_{i,j} σ(g_ij)

This is an L1 penalty on the gate activations (not the raw scores).

Why L1, not L2?
  - L1 gradient: ∂/∂σ(g) |σ(g)| = sign(σ(g)) = +1  (since σ(g) > 0 always)
    → Constant pressure toward zero, regardless of how small the gate already is.
  - L2 gradient: ∂/∂σ(g) σ(g)² = 2·σ(g)
    → Gradient vanishes as σ(g) → 0, so values stall near (but not at) zero.

The L1 penalty provides uniform, non-diminishing gradient pressure that drives
gates all the way to near-zero, producing *effective* exact zeros in the weights.

The sigmoid ensures gates live in (0,1), making the penalty interpretable as
the "activation level" of each connection. A gate near 0 means the connection
is pruned; near 1 means it is fully active.

═══════════════════════════════════════════════════════════════════════════════
GRADIENT FLOW THROUGH GATE SCORES DURING BACKPROPAGATION
═══════════════════════════════════════════════════════════════════════════════

Total loss:  L_total = L_cls(ŷ, y) + λ · Σ σ(g_ij)

Gradient of L_total w.r.t. gate_score g_ij:

  ∂L_total / ∂g_ij = (∂L_cls / ∂g_ij) + λ · σ(g_ij) · (1 - σ(g_ij))

The first term (task gradient) tries to keep useful gates open.
The second term (sparsity gradient) constantly pushes all gates toward -∞
(which maps to σ → 0). The balance between these two forces determines
which connections survive: important connections resist the sparsity pressure
while unimportant ones are driven to zero.

Note: σ'(g) = σ(g)·(1 - σ(g)), which is the sigmoid derivative. This means
the sparsity gradient is strongest when g ≈ 0 (sigmoid at 0.5) and weakest
when g is very positive or very negative. This creates a natural "decision
boundary" effect.

═══════════════════════════════════════════════════════════════════════════════
TRADE-OFF MECHANICS OF λ
═══════════════════════════════════════════════════════════════════════════════

  λ = 0     → No sparsity pressure. Network trains like a standard MLP.
  λ small   → Gentle pressure. Only truly redundant connections are pruned.
              High accuracy, low sparsity.
  λ large   → Aggressive pressure. Even moderately useful connections are
              pruned, degrading accuracy but yielding very sparse networks.
  λ → ∞    → All gates forced to zero. Model collapses to bias-only. ~10% acc.

The optimal λ depends on the redundancy in the architecture. Overparameterized
networks can tolerate higher λ before accuracy degrades.

═══════════════════════════════════════════════════════════════════════════════
ARCHITECTURE CHOICES
═══════════════════════════════════════════════════════════════════════════════

Architecture: [3072 → 1024 → 512 → 256 → 10]

  - Input:  3072 (CIFAR-10 images: 32 × 32 × 3, flattened)
  - Hidden: 1024 → 512 → 256 (progressively narrowing)
    - Wide first layer (1024) captures diverse low-level patterns from raw pixels.
    - Tapering prevents information bottleneck while reducing parameters gradually.
  - Output: 10 (CIFAR-10 class logits)

  Activations: ReLU — standard, effective, and well-studied with Kaiming init.
  Normalization: BatchNorm1d after each hidden layer — stabilizes training,
                 especially important here because gate dynamics change the
                 effective weight magnitudes during training.
  No dropout — would confound the sparsity analysis by adding another source
               of effective weight zeroing.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PrunableLinear(nn.Module):
    """A linear layer with learnable per-weight gate parameters for self-pruning.

    Each weight w_ij has an associated gate score g_ij. During the forward pass,
    the effective weight is w_ij * sigmoid(g_ij). The sigmoid maps gate scores
    to (0, 1), allowing smooth interpolation between pruned (0) and active (1).

    Gate scores are initialized from a small normal distribution around +2.0,
    so initial gates start near-active but with enough variance to let some
    connections cross the pruning boundary earlier than others.

    Args:
        in_features: Number of input features.
        out_features: Number of output features.
    """

    def __init__(self, in_features: int, out_features: int) -> None:
        """Initialize PrunableLinear with weight, bias, and gate parameters.

        Args:
            in_features: Size of each input sample.
            out_features: Size of each output sample.

        Returns:
            None
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Weight parameter — same initialization as nn.Linear (Kaiming uniform)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)

        # Bias parameter — same initialization as nn.Linear (uniform)
        self.bias = nn.Parameter(torch.empty(out_features))
        fan_in = in_features
        bound = 1.0 / (fan_in**0.5)
        nn.init.uniform_(self.bias, -bound, bound)

        # [BEFORE] A uniform +3.0 initialization made every gate receive nearly
        # identical sparsity pressure, so they moved in lockstep and never split.
        # [AFTER] A normal distribution around 2.0 with moderate variance gives
        # some gates a head start toward pruning while others remain easier to
        # rescue via classification gradients.
        # [REASON] This variance is what allows the gate population to bifurcate
        # into clearly active and inactive groups under strong λ pressure.
        self.gate_scores = nn.Parameter(
            torch.empty(out_features, in_features).normal_(mean=2.0, std=0.5)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with gated weights.

        Args:
            x: Input tensor of shape (batch_size, in_features).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_features).
        """
        # Step 1: Compute gates by squashing gate_scores through sigmoid.
        # Gradient flows back to gate_scores via sigmoid's derivative:
        # ∂gates/∂gate_scores = gates * (1 - gates)
        gates = torch.sigmoid(self.gate_scores)

        # Step 2: Element-wise multiplication of weights and gates.
        # Gradient flows to BOTH weight and gates via the product rule:
        # ∂(w*g)/∂w = g   and   ∂(w*g)/∂g = w
        # This means the optimizer can update both parameters simultaneously.
        pruned_weights = self.weight * gates

        # Step 3: Standard linear transformation using the pruned weights.
        # Using F.linear directly (NOT nn.Linear) to maintain explicit control
        # over the weight matrix and ensure gradient flow is transparent.
        return F.linear(x, pruned_weights, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Return gate values detached from the computation graph (for analysis).

        Args:
            None

        Returns:
            torch.Tensor: Gate values in (0, 1) of shape (out_features, in_features),
                          detached from the computation graph.
        """
        return torch.sigmoid(self.gate_scores).detach()

    def sparsity_loss(self) -> torch.Tensor:
        """Compute the L1 sparsity loss over gate activations.

        Returns the sum of all sigmoid-activated gate values. This MUST remain
        attached to the computation graph so that gradients propagate back to
        gate_scores during backpropagation.

        L_sparse = Σ_{i,j} σ(g_ij)

        Args:
            None

        Returns:
            torch.Tensor: Scalar L1 norm of gate activations (NOT detached).
        """
        # No detach — this tensor must participate in backpropagation
        # so that ∂L_sparse/∂g_ij = λ · σ(g_ij) · (1 - σ(g_ij)) is computed.
        return torch.sigmoid(self.gate_scores).sum()

    def __repr__(self) -> str:
        """String representation showing layer dimensions."""
        return (
            f"PrunableLinear(in_features={self.in_features}, "
            f"out_features={self.out_features})"
        )


class SelfPruningNet(nn.Module):
    """Feed-forward neural network with self-pruning capability for CIFAR-10.

    Architecture: [3072 → 1024 → 512 → 256 → 10]
    All linear layers are PrunableLinear with learnable gate parameters.
    Uses ReLU activations and BatchNorm1d between hidden layers.
    No dropout (would confound sparsity analysis).

    Args:
        None (architecture is fixed for CIFAR-10).
    """

    def __init__(self) -> None:
        """Initialize the self-pruning network.

        Args:
            None

        Returns:
            None
        """
        super().__init__()

        # Hidden layer 1: 3072 → 1024
        # Wide first layer captures diverse patterns from raw pixel input
        self.fc1 = PrunableLinear(3072, 1024)
        self.bn1 = nn.BatchNorm1d(1024)

        # Hidden layer 2: 1024 → 512
        # Begins progressive dimensionality reduction
        self.fc2 = PrunableLinear(1024, 512)
        self.bn2 = nn.BatchNorm1d(512)

        # Hidden layer 3: 512 → 256
        # Further compression before classification
        self.fc3 = PrunableLinear(512, 256)
        self.bn3 = nn.BatchNorm1d(256)

        # Output layer: 256 → 10
        # No BatchNorm or activation — produces raw logits for cross-entropy
        self.fc4 = PrunableLinear(256, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the self-pruning network.

        Args:
            x: Input tensor of shape (batch_size, 3, 32, 32) — CIFAR-10 images.

        Returns:
            torch.Tensor: Logits of shape (batch_size, 10) for 10 CIFAR-10 classes.
        """
        # Flatten input images: (batch, 3, 32, 32) → (batch, 3072)
        x = x.view(x.size(0), -1)

        # Hidden layer 1: PrunableLinear → BatchNorm → ReLU
        x = F.relu(self.bn1(self.fc1(x)))

        # Hidden layer 2: PrunableLinear → BatchNorm → ReLU
        x = F.relu(self.bn2(self.fc2(x)))

        # Hidden layer 3: PrunableLinear → BatchNorm → ReLU
        x = F.relu(self.bn3(self.fc3(x)))

        # Output layer: PrunableLinear → raw logits (no activation)
        x = self.fc4(x)
        return x

    def total_sparsity_loss(self) -> torch.Tensor:
        """Compute the combined sparsity loss across all PrunableLinear layers,
        normalized by the total number of gate parameters.

        [FIX E] BEFORE: returned raw sum of all gate activations (≈ 1,810,000
                at init with zeros, or ≈ 1,710,000 at init with 3.0).
                This is ~1,000,000× larger than the cross-entropy loss (~1.76),
                making λ values like 1e-4 to 5e-3 meaninglessly small and
                causing the sparsity term to catastrophically dominate the loss.
        [FIX E] AFTER:  divides by total gate count → normalized value ≈ 0.95
                at initialization (sigmoid(3.0) ≈ 0.95, mean of all gates).
                Now sparsity loss is in [0, 1], on the same order of magnitude
                as cross-entropy (~1.76), making λ directly interpretable.
        [REASON] Without normalization, even λ=5e-3 produces a sparsity term
                 of ~9,000 vs cls ~1.76, so the gradient is entirely dominated
                 by sparsity with no meaningful task signal to create bifurcation.

        Args:
            None

        Returns:
            torch.Tensor: Scalar mean gate activation across all prunable layers,
                          normalized to [0, 1]. Value ≈ 0.95 at initialization.
        """
        total = torch.tensor(0.0, device=next(self.parameters()).device)
        n_gates = 0
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                total = total + module.sparsity_loss()
                n_gates += module.gate_scores.numel()
        return total / n_gates  # normalized: ≈ 0.95 at init, in [0, 1]

    def get_sparsity_level(self, threshold: float = 0.10) -> float:
        """Compute the fraction of gate values below the pruning threshold.

        A gate value near zero means the corresponding weight connection is
        effectively pruned. This metric quantifies how sparse the network is.

        Args:
            threshold: Gate values below this are considered pruned.
                       Default is 0.10 to match the experiment config.

        Returns:
            float: Fraction of all gates that are below `threshold`, in [0, 1].
        """
        total_gates = 0
        pruned_gates = 0
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates = module.get_gates()
                total_gates += gates.numel()
                pruned_gates += (gates < threshold).sum().item()
        return pruned_gates / total_gates if total_gates > 0 else 0.0

    def count_parameters(self) -> dict:
        """Count total, weight, and gate parameters in the network.

        Args:
            None

        Returns:
            dict: Dictionary with keys:
                - 'total': Total number of trainable parameters.
                - 'weight_params': Number of weight + bias parameters.
                - 'gate_params': Number of gate score parameters.
        """
        total = sum(p.numel() for p in self.parameters())
        weight_params = 0
        gate_params = 0
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                weight_params += module.weight.numel() + module.bias.numel()
                gate_params += module.gate_scores.numel()
        # BatchNorm parameters are included in total but not in weight/gate
        bn_params = total - weight_params - gate_params
        return {
            "total": total,
            "weight_params": weight_params,
            "gate_params": gate_params,
            "bn_params": bn_params,
        }
