# Self-Pruning Neural Network — Technical Report

## 1. Approach

Each weight has a learnable scalar **gate score** `g`. The forward pass uses **effective weights** `w_eff = w · σ(g)`, so every connection can be continuously scaled down instead of removed by hand. Training minimizes

`L = CrossEntropy(ŷ, y) + λ · (1/N) · Σᵢ σ(gᵢ)`,

where **N** is the number of gates and **σ** is the sigmoid. Dividing by **N** keeps the sparsity term on the same order as cross-entropy as width changes, so **λ** stays interpretable across architectures.

Unlike post-training pruning, gates and weights are updated **together**: useful paths stay open while redundant ones can be driven toward zero within the same optimization run.

---

## 2. Why L1-style pressure on σ(g) induces sparsity

**L1-like magnitude penalty.** The sparsity term applies to **bounded** activations `σ(g) ∈ (0,1)`, but its derivative with respect to `g` does **not** shrink to zero as `σ(g)` moves toward 0 the way an L2 penalty on weights would at small magnitudes. Through the chain rule, the optimizer keeps receiving pressure to reduce `σ(g)` unless another term pulls back.

**Sigmoid as a stable switch.** Unconstrained `g` maps to a finite multiplier; pushing `g → −∞` sends `σ(g) → 0` without clipping artifacts. Gradients through `σ'(g)` gate how fast each connection can move—near saturation the gate changes slowly, which avoids violent oscillations when the classification loss already likes the current mask.

**Gradient competition (classification vs sparsity).** Classification gradients reach `g` via `∂L_cls/∂g ∝ ∂L_cls/∂(w·σ(g)) · w · σ'(g)`. Connections whose weights participate in predictions the loss cares about receive **task gradients that oppose** shutting the gate off. Connections that do not contribute much receive **weak task gradients**, so the sparsity term dominates and pushes `σ(g)` toward zero. This is the central trade-off: **same optimizer, two objectives**—fit labels and shrink multipliers—resolved per connection by relative gradient magnitude.

---

## 3. Results

| Lambda (λ) | Label  | Test Accuracy (%) | Sparsity Level (%) | Mean Gate Value |
|------------|--------|-------------------|--------------------|-----------------|
| 1.0        | Low    | 63.56             | 21.87              | 0.4416          |
| 5.0        | Medium | 63.89             | 65.44              | 0.1565          |
| 15.0       | High   | 64.33             | 85.62              | 0.0617          |

---

## 4. Interpreting the λ sweep

**Sparsity tracks λ monotonically** (21.87% → 65.44% → 85.62%), which confirms the penalty is behaving as a control knob.

**Accuracy does not fall when sparsity rises; it rises slightly** (63.56% → 63.89% → 64.33%). That pattern is unlikely to hold for every architecture or dataset, but here it is plausible for three related reasons:

1. **Implicit regularization:** penalizing many active gates favors simpler effective matrices and can suppress harmful co-adaptations—similar in spirit to dropout or weight decay, though the interaction with gates is **not** identical.

2. **Massive slack capacity:** the fully connected baseline has on the order of **3.8M** parameters for CIFAR-10; pruning **85.62%** of gated weights still leaves a large effective pathway count if remaining gates carry most of the signal.

3. **Noise in small improvements:** the accuracy spread across λ is **< 0.8** percentage points—strong qualitative conclusions should be paired with a **no-sparsity** baseline and repeated seeds to separate signal from run variance.

**Extrapolation beyond λ = 15.0:** mean gate value drops from **0.4416** → **0.1565** → **0.0617** as λ increases. Pushing λ higher would likely drive most mass below functional thresholds; eventually capacity should tighten and accuracy would be expected to degrade—**not observed** within the tested grid.

**Training dynamics:** total loss at initialization is much larger for high λ (e.g. **~14.5** vs **~2.7** at lower λ) because the initial sparsity penalty is large when gates start near **σ(2) ≈ 0.88**. By epoch **50**, classification losses converge to similar ranges across runs; validation accuracy traces overlap heavily after the first **~10** epochs, so classification learning remains stable even under strong shrinkage of gates.

**Practical trade-off:** λ = **5.0** keeps accuracy essentially tied to λ = 1.0 while lifting sparsity to **65.44%**, useful when compression matters and λ = 15.0–style aggressiveness is unnecessary.

---

## 5. Gate distributions and learning dynamics

The histograms are not decorative—they show **where the optimizer settled** in the competition between task loss and sparsity.

**λ = 1.0:** The distribution is spread across **[0, 1]** with modest pile-up near zero. Mild λ leaves many gates in mid-range values—**partial pruning**, little forced commitment.

**λ = 5.0:** Mass shifts toward **low σ(g)** with a **long tail** toward higher gates—classic **right-skewed** shape on **[0, 1]**: most connections heavily down-weighted, a minority remains comparatively active to preserve accuracy.

**λ = 15.0:** The histogram becomes a **sharp spike** near **0** (on the order of **1.5M+** gates in the first bins of the saved figure). Gates strictly below **0.10** register at **39.0%** in the conservative plot annotation, compared to **85.62%** sparsity using the experimental threshold—**no comparable cluster near 1.0**.

**Why not classically bimodal (near 0 and near 1)?** With **high λ**, even connections that matter for accuracy feel downward pressure; task gradients **limit damage** but need not pull gates to **~1** if intermediate effective weights still suffice. A pronounced “on” bump often appears when pruning pressure is **moderate** or **scheduled** so important gates can saturate before aggressive shrinking—a finding about **this** schedule and λ grid, not a claim that the mechanism failed.

`gate_distribution_best.png` shows **near-zero concentration with exponential decay** toward higher gate values: most connections are effectively off; the surviving tail is thin—consistent with **85.62%** sparsity and mean gate **0.0617**.

---

## 6. Implementation notes (debugging)

These issues were real failures observed during development; fixes are part of the reproduced behavior above.

1. **Broken gradient path to gates:** `F.linear` used raw `weight` instead of `w · σ(g)`, so classification loss did not backprop to gate scores. **Fix:** forward pass must use the masked weights.

2. **Detached gates in the sparsity term:** `sparsity_loss` applied `.detach()` to gate tensors, so the L1 term never differentiated through `g`. **Fix:** compute the penalty on tensors that remain in the graph.

3. **Degenerate initialization:** `g = 0` gives **σ(0) = 0.5** for every gate—identical initial multipliers and correlated updates, hindering specialization. **Fix:** initialize gate scores (e.g. **Normal(2.0, 0.5)**) so σ(g) starts near **~0.88** with variance.

4. **Unnormalized sparsity sum:** summing **σ(g)** over **~3.8M** gates produced terms on the order of **~1.8×10⁶** vs cross-entropy **~1.7**, so reasonable λ ranges were numerically meaningless. **Fix:** divide the sparsity penalty by **N**.

5. **Stale sparsity threshold:** `get_sparsity_level` defaulted to **0.01** while config used **0.10**, which could report **0.0%** sparsity despite many gates below the intended cutoff. **Fix:** align defaults and config.

---

## 7. Limitations and future work

**Limitations**

- **FC-on-pixels baseline:** unstructured sparse weights do not automatically yield wall-clock speedups without sparse kernels; channel-wise structured pruning in conv nets aligns better with throughput gains.

- **No dedicated no-sparsity baseline** in this write-up: claims about regularization are **hypotheses**, not ablations.

- **Skewed λ grid:** the sharp gate histograms at high λ may reflect schedule as much as “intrinsic” gate geometry.

**Future work**

- **λ scheduling:** warm up task loss with small or zero λ, then increase—often helps preserve accuracy at a target sparsity.

- **Structured sparsity:** group gates per neuron or channel so pruning reduces width and maps to measurable FLOPs savings.

- **Smaller deterministic baselines:** a tighter architecture (e.g. **[3072 → 256 → 128 → 10]**) would stress-test where the accuracy–sparsity curve actually bends.
