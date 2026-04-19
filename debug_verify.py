"""
Phase 5 Verification Script — Self-Pruning Neural Network Bug Fix Validation.

This script verifies that all applied fixes (D and E) are working correctly
BEFORE running the full training suite. It checks:

  1. gate_scores.grad is NOT None after backward (gradient flows)
  2. gate_scores.grad.norm() > 0 (non-trivial gradient)
  3. weight.grad.norm() > 0 (weight gradients also flow)
  4. Initial mean gate value ≈ 0.95 (Fix D: init to 3.0, sigmoid(3.0) ≈ 0.95)
  5. cls_loss ≈ 2.30 (random 10-class cross-entropy)
  6. sparse_loss ≈ 0.95 (Fix E: normalized, sigmoid(3.0) ≈ 0.95)
  7. total_loss ≈ 2.30 + 0.5 * 0.95 ≈ 2.775
  8. Gate mean DECREASES over 5 gradient steps (sparsity pressure working)

Run from the self_pruning_nn/ directory:
  python debug_verify.py
"""

import sys
import os

# Ensure we can import from the project directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
from model import SelfPruningNet, PrunableLinear

LAMBDA_VAL = 0.5  # Use medium λ for verification

print("=" * 60)
print("SELF-PRUNING NN — FIX VERIFICATION (debug_verify.py)")
print("=" * 60)

# ── Step 1: Instantiate model ────────────────────────────────
print("\n[Step 1] Instantiating model...")
torch.manual_seed(42)
model = SelfPruningNet()
criterion = nn.CrossEntropyLoss()
print("  Model created successfully.")

# ── Step 2: Create dummy input ───────────────────────────────
print("\n[Step 2] Creating dummy input batch...")
x = torch.randn(4, 3, 32, 32)
y = torch.zeros(4, dtype=torch.long)
print(f"  x.shape = {x.shape}, y = {y.tolist()}")

# ── Step 3: Forward pass ─────────────────────────────────────
print("\n[Step 3] Forward pass...")
logits = model(x)
print(f"  logits.shape = {logits.shape}")

# ── Step 4: Compute losses ───────────────────────────────────
print("\n[Step 4] Computing losses...")
cls_loss    = criterion(logits, y)
sparse_loss = model.total_sparsity_loss()
total_loss  = cls_loss + LAMBDA_VAL * sparse_loss

print(f"  cls_loss    = {cls_loss.item():.4f}  (expected ≈ 2.30)")
print(f"  sparse_loss = {sparse_loss.item():.4f}  (expected ≈ 0.95 after Fix E)")
print(f"  total_loss  = {total_loss.item():.4f}  (expected ≈ {2.30 + LAMBDA_VAL * 0.95:.3f})")

# ── Step 5: Backward pass ────────────────────────────────────
print("\n[Step 5] Calling total_loss.backward()...")
total_loss.backward()
print("  backward() completed.")

# ── Step 6: Check gradient flow ──────────────────────────────
print("\n[Step 6] Checking gradient flow to gate_scores...")
first_prunable = None
first_name = None
for name, module in model.named_modules():
    if isinstance(module, PrunableLinear):
        first_prunable = module
        first_name = name
        break

gs_grad = first_prunable.gate_scores.grad
w_grad  = first_prunable.weight.grad
gate_mean_init = torch.sigmoid(first_prunable.gate_scores).mean().item()

print(f"  Layer: {first_name}")
print(f"  gate_scores.grad is None : {gs_grad is None}")
if gs_grad is not None:
    print(f"  gate_scores.grad.norm()  : {gs_grad.norm().item():.6f}")
    print(f"  gate_scores.grad.max()   : {gs_grad.abs().max().item():.6f}")
print(f"  weight.grad is None      : {w_grad is None}")
if w_grad is not None:
    print(f"  weight.grad.norm()       : {w_grad.norm().item():.6f}")
print(f"  Initial mean gate value  : {gate_mean_init:.4f}  (expected ≈ 0.95 after Fix D)")

# ── Step 7: Run 5 gradient steps, observe gate mean ─────────
print("\n[Step 7] Running 5 gradient steps with Adam(lr=1e-3)...")
model2 = SelfPruningNet()
torch.manual_seed(42)
optimizer = torch.optim.Adam(model2.parameters(), lr=1e-3)

gate_means = []
for step in range(5):
    optimizer.zero_grad()
    logits2     = model2(x)
    cls2        = criterion(logits2, y)
    sparse2     = model2.total_sparsity_loss()
    total2      = cls2 + LAMBDA_VAL * sparse2
    total2.backward()
    optimizer.step()

    # Compute mean gate across ALL prunable layers
    all_gates = []
    for module in model2.modules():
        if isinstance(module, PrunableLinear):
            all_gates.append(module.get_gates().flatten())
    mean_gate = torch.cat(all_gates).mean().item()
    gate_means.append(mean_gate)
    print(f"  Step {step+1}: mean gate = {mean_gate:.6f}")

gate_decreasing = gate_means[-1] < gate_means[0]
print(f"\n  Gate mean after step 1 : {gate_means[0]:.6f}")
print(f"  Gate mean after step 5 : {gate_means[-1]:.6f}")
print(f"  Gate mean is DECREASING: {gate_decreasing}")

# ── Step 8: PASS / FAIL report ───────────────────────────────
print("\n" + "=" * 60)
print("VERIFICATION RESULTS")
print("=" * 60)

checks = []

# Check 1: gate_scores.grad is not None
c1 = gs_grad is not None
checks.append(("gate_scores.grad is NOT None", c1,
               "gradient flows to gate_scores" if c1 else
               "FAIL — gradient does NOT flow to gate_scores (Fix A/B needed)"))

# Check 2: gate_scores.grad norm > 0
c2 = (gs_grad is not None) and (gs_grad.norm().item() > 1e-8)
checks.append(("gate_scores.grad.norm() > 0", c2,
               f"norm = {gs_grad.norm().item():.6f}" if gs_grad is not None else
               "FAIL — grad is None"))

# Check 3: weight.grad norm > 0
c3 = (w_grad is not None) and (w_grad.norm().item() > 1e-8)
checks.append(("weight.grad.norm() > 0", c3,
               f"norm = {w_grad.norm().item():.6f}" if w_grad is not None else
               "FAIL — weight grad is None"))

# Check 4: Initial mean gate ≈ 0.95 (Fix D)
c4 = abs(gate_mean_init - 0.95) < 0.05
checks.append(("Initial mean gate ≈ 0.95 (Fix D)", c4,
               f"actual = {gate_mean_init:.4f}" +
               (" ✓" if c4 else " — expected ~0.95, got far from it (Fix D not applied?)")))

# Check 5: cls_loss ≈ 2.30
c5 = abs(cls_loss.item() - 2.30) < 0.30
checks.append(("cls_loss ≈ 2.30 (random 10-class)", c5,
               f"actual = {cls_loss.item():.4f}"))

# Check 6: sparse_loss ≈ 0.95 (Fix E)
c6 = abs(sparse_loss.item() - 0.95) < 0.10
checks.append(("sparse_loss ≈ 0.95 (Fix E normalized)", c6,
               f"actual = {sparse_loss.item():.4f}" +
               (" ✓" if c6 else " — expected ~0.95, got far from it (Fix E not applied?)")))

# Check 7: total_loss ≈ cls + λ * sparse
expected_total = cls_loss.item() + LAMBDA_VAL * sparse_loss.item()
c7 = abs(total_loss.item() - expected_total) < 1e-4
checks.append(("total_loss = cls + λ*sparse (correct composition)", c7,
               f"actual = {total_loss.item():.4f}, expected = {expected_total:.4f}"))

# Check 8: Gate mean decreasing over 5 steps
c8 = gate_decreasing
checks.append(("Gate mean DECREASING over 5 steps (sparsity pressure active)", c8,
               f"{gate_means[0]:.6f} → {gate_means[-1]:.6f}" +
               (" ✓" if c8 else " — NOT decreasing! Fix B or C may be missing.")))

all_pass = True
for label, passed, detail in checks:
    status = "PASS" if passed else "FAIL"
    if not passed:
        all_pass = False
    print(f"  [{status}] {label}")
    print(f"         {detail}")

print("\n" + "=" * 60)
if all_pass:
    print("ALL CHECKS PASSED — Safe to run full training (python main.py)")
else:
    print("SOME CHECKS FAILED — Review the failures above before running main.py")
print("=" * 60)

sys.exit(0 if all_pass else 1)
