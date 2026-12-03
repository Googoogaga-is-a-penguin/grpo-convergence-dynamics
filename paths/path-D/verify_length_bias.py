#!/usr/bin/env python3
"""
Path D, Section 5: Length normalization bias.
Construct explicit examples where per-response 1/T normalization
changes the optimal policy compared to unweighted reward.
Reference: Ding et al. (arXiv:2607.23364) impossibility result.
"""
import numpy as np

np.random.seed(42)

print("=" * 70)
print("Section 5: Length Normalization Bias")
print("=" * 70)

# ---- Example 1: Two trajectories, same outcome reward, different lengths ----
print("\nExample 1: Same outcome reward, different lengths")
print("-" * 50)

print("""
Setup: One state, two possible trajectories (actions).
  τ₁: length T₁=10, outcome reward R₁=1.0
  τ₂: length T₂=100, outcome reward R₂=1.0

With per-response length normalization (GRPO style):
  f(τ) = R(τ) / T(τ)
  f(τ₁) = 1/10 = 0.1
  f(τ₂) = 1/100 = 0.01

Without length normalization (Dr. GRPO style):
  f(τ) = R(τ)
  f(τ₁) = 1.0
  f(τ₂) = 1.0

With token-level averaging:
  f(τ) = R(τ) (same total, but gradient scales differently)
""")

# Compare optimal policies under different objectives
T1, T2 = 10, 100
R1, R2 = 1.0, 1.0

# Policy: π = (p, 1-p) for (τ₁, τ₂)
# GRPO objective: J_GRPO(p) = p * R1/T1 + (1-p) * R2/T2
# Dr. GRPO objective: J_DrGRPO(p) = p * R1 + (1-p) * R2
# Token-avg objective: J_token(p) = [p*T1*(R1/T1) + (1-p)*T2*(R2/T2)]/(p*T1+(1-p)*T2)
#   = [p*R1 + (1-p)*R2]/(p*T1+(1-p)*T2)  — hmm, this is different

# Actually, let's be more precise.
# In GRPO, the score for τ is S(τ) = Σ_t ∇ log π(a_t|s_t)
# The estimate is g = (1/G) Σ_i A_hat_i S(τ_i)
# Since A_hat_i uses f(τ_i) = R(τ_i)/T(τ_i), and S(τ_i) = T_i * ∇ log π(action)
# So the contribution from τ_i is proportional to T_i * (R_i/T_i) = R_i
# Wait, no:
# E[(R_i/T_i - ...) * Σ_t ∇ log π(a_t|s_t)] 
# The score S(τ) = Σ ∇ log π, which is sum over T tokens.
# For a fixed policy π, E[S(τ)] = 0, but the term in the gradient is:
# E[(R/T) * S] = Σ_{a,t} ∇π * (R/T)?

print("\nKey insight (Ding et al., 2607.23364, Theorem 1):")
print("  No length-based weighting w(T) can simultaneously achieve:")
print("    (P1) Unbiased: E[g] = ∇J_true")
print("    (P2) Length-invariant: contribution per trajectory independent of T")
print()

print("--- Explicit computation for 2-trajectory bandit ---")
print()

# For a simple bandit with 2 choices (each corresponding to a full trajectory):
# π = (p, 1-p), τ₁ gives reward R₁ with length T₁, τ₂ gives R₂ with T₂
# Regular (no length norm) objective: J_unweighted = p·R₁ + (1-p)·R₂
# GRPO objective (reward/T): J_GRPO = p·R₁/T₁ + (1-p)·R₂/T₂
# Dr. GRPO objective: same as unweighted

J_unweighted = lambda p: p * R1 + (1-p) * R2
J_GRPO = lambda p: p * R1/T1 + (1-p) * R2/T2

print(f"  R₁={R1}, T₁={T1}, R₂={R2}, T₂={T2}")
print()
print(f"  Unweighted J(p) = {R1}p + {R2}(1-p) = constant ({J_unweighted(0.5):.1f} for all p)")
print(f"  GRPO J(p)      = {R1/T1}p + {R2/T2}(1-p) = {R1/T1}p + {R2/T2}(1-p)")
print()
print("  Unweighted: optimal policy is ANY p (all same) or p=1 (indifferent)")
print("  GRPO:        optimal policy is p=1 (τ₁, shorter traj. preferred)")
print()

# ---- Example 2: Different rewards, length creates tradeoff ----
print("Example 2: Reward-length tradeoff changes optimum")
print("-" * 50)

# τ₁: T₁=50, R₁=1.0 (long, correct)
# τ₂: T₂=10, R₂=0.5 (short, partially correct)
T1, T2 = 50, 10
R1, R2 = 1.0, 0.5

print(f"""
  τ₁: T₁={T1}, R₁={R1:.1f} (long, correct)
  τ₂: T₂={T2}, R₂={R2:.1f} (short, moderate)

  Unweighted: J(p) = {R1}p + {R2}(1-p)
    dJ/dp = {R1 - R2:.1f} > 0 → optimal p*=1 (always chooses τ₁)

  GRPO: J(p) = {R1/T1}p + {R2/T2}(1-p) = {R1/T1:.3f}p + {R2/T2:.3f}(1-p)
    dJ/dp = {R1/T1 - R2/T2:.3f} → optimal p*={"1" if R1/T1 > R2/T2 else "0"} (chooses {'τ₁' if R1/T1 > R2/T2 else 'τ₂'})
""")

# More interesting: find parameters where optimum flips
print("Example 3: Optimum flips between unweighted and length-normalized")
print("-" * 50)

cases = [
    # (R1, T1, R2, T2)
    (1.0, 100, 0.8, 20),   # τ₁: better raw reward but very long vs τ₂: good+short
    (1.0, 50, 0.3, 5),     # τ₁: best but long vs τ₂: bad but very short
    (0.9, 200, 0.5, 10),   # τ₁: great but very long vs τ₂: ok and short
]

for R1, T1, R2, T2 in cases:
    unweighted_diff = R1 - R2
    grpo_diff = R1/T1 - R2/T2

    unweighted_opt = "τ₁ (p*=1)" if unweighted_diff > 0 else ("τ₂ (p*=0)" if unweighted_diff < 0 else "any p")
    grpo_opt = "τ₁ (p*=1)" if grpo_diff > 0 else ("τ₂ (p*=0)" if grpo_diff < 0 else "any p")

    print(f"  R₁={R1:.1f}, T₁={T1}, R₂={R2:.1f}, T₂={T2}")
    print(f"    Unweighted: dJ/dp = {unweighted_diff:+.3f} → optimal: {unweighted_opt}")
    print(f"    GRPO:       dJ/dp = {grpo_diff:+.3f} → optimal: {grpo_opt}")
    if unweighted_opt != grpo_opt:
        print(f"    *** OPTIMUM FLIPS! ***")
    print()

# ---- Example 4: Explicit construction of policy reversal ----
print("Example 4: Explicit construction where length norm changes ranking")
print("-" * 50)

print("""
Consider 3 trajectories with different (reward, length) pairs:

  τ₁: R=1.0, T=10   → f_GRPO=0.100, f_unweighted=1.0
  τ₂: R=0.9, T=5    → f_GRPO=0.180, f_unweighted=0.9
  τ₃: R=0.0, T=1    → f_GRPO=0.000, f_unweighted=0.0

Unweighted ranking: τ₁(1.0) > τ₂(0.9) > τ₃(0.0)
GRPO ranking:       τ₂(0.180) > τ₁(0.100) > τ₃(0.0)

The optimal policy under unweighted J is τ₁ (p₁=1).
The optimal policy under GRPO J is τ₂ (p₂=1).
These are DIFFERENT policies!
""")

# Verify with a 3-action bandit
R = np.array([1.0, 0.9, 0.0])
T = np.array([10, 5, 1])

J_unweighted = np.array([R[0], R[1], R[2]])
J_grpo = R / T

print(f"  Unweighted values: {J_unweighted}")
print(f"  GRPO values:       {np.round(J_grpo, 4)}")
print(f"  Unweighted argmax: τ{np.argmax(J_unweighted)+1}")
print(f"  GRPO argmax:       τ{np.argmax(J_grpo)+1}")
print(f"  Optima DIFFER: {np.argmax(J_unweighted) != np.argmax(J_grpo)}")
print()

# ---- Connection to impossibility result ----
print("--- Connection to Ding et al. (arXiv:2607.23364) ---")
print()
print("Theorem (informal, Ding et al. 2026):")
print("  Under outcome reward + GRPO setting, no length-based weighting w(T)")
print("  can simultaneously achieve:")
print("    (P1) gradient unbiasedness: E[g] = ∇J_true")
print("    (P2) length invariance: contribution ∝ 1 (not ∝ T)")
print()
print("Our examples confirm this concretely:")
print("  - GRPO (α=0):  f = R/T, approximately satisfies P2")
print("    (gradient scales ~1 per trajectory) but violates P1")
print("    (optimal policy changes, as shown above).")
print()
print("  - Dr. GRPO (α=1): f = R, satisfies P1 (unbiased gradient)")
print("    but violates P2 (long trajectories dominate gradient by factor T).")
print()
print("  - General parametric family f_α(L) = L^{α-1}·R:")
print("    α=0 → GRPO, α=1 → Dr. GRPO")
print("    For any α, EITHER bias OR length-dependence remains non-zero.")
print()

# Demonstrate the length dependence
print("--- Explicit gradient scaling with Dr. GRPO (α=1) ---")
print()
print("Consider two trajectories in a group of G:")
print("  τ_long:  T=500, R=0.5 (long, mediocre)")
print("  τ_short: T=10,  R=1.0 (short, perfect)")
print()
T_long, T_short = 500, 10
R_long, R_short = 0.5, 1.0
print(f"  Dr. GRPO contribution ratio (long/short):")
print(f"    f_long/f_short = {R_long/R_short:.1f}")
print(f"    BUT score ratio = T_long/T_short = {T_long/T_short:.1f}")
print(f"    Total gradient contribution ratio = (f·T)_long/(f·T)_short")
print(f"      = ({R_long}·{T_long}) / ({R_short}·{T_short}) = {R_long*T_long/(R_short*T_short):.1f}")
print(f"  The mediocre long trajectory contributes {R_long*T_long/(R_short*T_short):.0f}x more")
print(f"  to the gradient than the perfect short one!")
print()

# ---- Section 5 conclusion ----
print("=" * 70)
print("Section 5 Conclusion:")
print("=" * 70)
print("""
1. Per-response 1/T normalization changes the effective objective from
   E[R(τ)] to E[R(τ)/T(τ)], which generally has DIFFERENT optima.

2. The impossibility result (Ding et al., 2607.23364) shows this is
   fundamental: no linear weighting scheme can be both unbiased and
   length-invariant.

3. Practical implication: GRPO with length normalization optimizes
   for a DIFFERENT objective than the intended outcome reward.
   This is NOT a harmless estimator property — it changes what is
   being optimized.

4. Any convergence theorem for GRPO must state clearly WHICH objective
   is being optimized: the length-normalized one, not the raw reward.
""")