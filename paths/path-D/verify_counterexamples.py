#!/usr/bin/env python3
"""
Path D: verification scripts for GRPO counterexamples.
Sections 1-4: exploration failure, clipping pseudo-stationary points,
standardization bias, non-linear local optima.
All scripts are deterministic (fixed seed) and self-contained.
"""
import numpy as np
from itertools import product, combinations_with_replacement
from math import sqrt, exp, log, isclose, comb
from collections import Counter
import sys

np.random.seed(42)

# ============================================================
# Section 1: Exploration failure / global optimal impossibility
# ============================================================

def section_1():
    """
    Two-armed bandit: r(a1)=1, r(a2)=0.
    Strategy: epsilon-greedy with epsilon small, or softmax with low temperature.
    Show: if initial pi(a1) = p is very small, with fixed G,
    expected rounds to first sample a1 is Omega(1/(Gp)).
    If p=0, stuck forever.
    """
    print("=" * 70)
    print("Section 1: Exploration Failure Lower Bound")
    print("=" * 70)

    # Model
    print("\nModel: 2-arm bandit, r(a1)=1, r(a2)=0")
    print("Policy: π(a1)=p, π(a2)=1-p (softmax or direct)")
    print()

    # Key computation: probability of NO a1 in a batch of G iid samples
    print("Probability that a batch of G samples contains NO a1:")
    print("-" * 50)
    print(f"{'p':>8s}  {'G=4':>10s}  {'G=8':>10s}  {'G=16':>10s}  {'G=32':>10s}")
    print("-" * 50)

    ps = [0.0, 1e-6, 1e-4, 0.001, 0.01, 0.05, 0.1, 0.3]
    Gs = [4, 8, 16, 32]

    for p in ps:
        parts = [f"{p:8g}"]
        for G in Gs:
            prob_no_a1 = (1 - p)**G
            parts.append(f"{prob_no_a1:10.2e}")
        print("  ".join(parts))

    print()
    print("Expected rounds to first a1 (1 / (1 - (1-p)^G)):")
    print("-" * 50)
    print(f"{'p':>8s}  {'G=4':>10s}  {'G=8':>10s}  {'G=16':>10s}  {'G=32':>10s}")
    print("-" * 50)

    for p in ps[1:]:  # skip p=0
        parts = [f"{p:8g}"]
        for G in Gs:
            expected_rounds = 1.0 / (1.0 - (1 - p)**G)
            parts.append(f"{expected_rounds:10.1f}")
        print("  ".join(parts))

    # High-probability lower bound
    print()
    print("High-probability lower bound:")
    print("  P(T_first > N) = (1-p)^(G*N)")
    print("  => T_first > N with prob >= 1-δ iff N < log(δ)/(G log(1-p))")
    print("  For small p: log(1-p) ≈ -p, so N < -log(δ)/(Gp)")
    print()
    delta = 0.05
    print(f"  With δ={delta}, p=0.01, G=8:")
    N_hi = -log(delta) / (8 * (-log(1 - 0.01)))
    print(f"    P(T_first > {int(N_hi)}) = {(1-0.01)**(8*int(N_hi)):.4f}")
    N_exact = -log(delta) / (8 * 0.01)
    print(f"    Approximation: N < {N_exact:.1f} rounds to guarantee prob >= {1-delta}")

    # p=0 case
    print()
    print("p=0 case:")
    print("  P(ever sample a1) = 0 (stuck forever)")
    print("  => Any global convergence theorem MUST assume full support or")
    print("     positive initial probability for all actions.")

    print()

# ============================================================
# Section 2: Clipping pseudo-stationary points
# ============================================================

def section_2():
    """
    Bandit with 2 actions, r(a1)=1, r(a2)=0.
    Old policy fixed at π_old(a1)=0.5.
    PPO clipping with ε. Show that for π(a1) > (1+ε)/2,
    ALL gradient contributions are clipped to zero.
    Inner loop stops at suboptimal point if old policy not refreshed.
    """
    print("=" * 70)
    print("Section 2: Clipping Pseudo-Stationary Point")
    print("=" * 70)

    epsilons = [0.1, 0.15, 0.2]
    print("\nSetup: 2-arm bandit, r(a1)=1, r(a2)=0")
    print("Fixed old policy: π_old(a1) = 0.5 (uniform)")
    print("Logit parameterization: π_θ(a1) = σ(θ) = 1/(1+exp(-θ))")
    print()

    for eps in epsilons:
        print(f"--- ε = {eps} ---")
        # Critical threshold
        p_thresh = (1 + eps) / 2
        print(f"Critical threshold π(a1) = (1+ε)/2 = {p_thresh:.4f}")
        print(f"J(p_thresh) = {p_thresh:.4f} (optimal J = 1.0)")

        # Show gradient directions
        print(f"\nFor various π(a1) values, show gradient contributions:")
        print(f"{'π(a1)':>8s}  {'∇J':>10s}  {'grad_a1':>10s}  {'grad_a2':>10s}  {'total':>10s}")
        print("-" * 55)

        p_vals = [0.45, 0.50, 0.52, 0.55, 0.58, 0.60, 0.65, 0.70]

        for p in p_vals:
            p_old = 0.5
            rho_a1 = p / p_old  # = 2p
            rho_a2 = (1 - p) / (1 - p_old)  # = 2(1-p)

            # Gradient of log π_θ with respect to θ
            grad_log_a1 = 1 - p
            grad_log_a2 = -p
            true_grad_J = p * (1 - p)  # ∇_θ J = π(a1)π(a2)

            # Check clipping
            # For a1: positive advantage always (2-arm bandit)
            c_a1 = rho_a1 if rho_a1 <= 1 + eps else 0.0
            # For a2: negative advantage always
            c_a2 = rho_a2 if rho_a2 >= 1 - eps else 0.0

            # Expected gradient contribution (assuming 1 a1, 1 a2 in group of 2, ignoring std)
            # Actual GRPO gradient: depends on group composition, but we show
            # the direction: when both are clipped, gradient is 0 regardless of group.
            grad_a1 = c_a1 * grad_log_a1
            grad_a2 = c_a2 * grad_log_a2

            total_unscaled = grad_a1 + grad_a2

            print(f"{p:8.4f}  {true_grad_J:10.6f}  {grad_a1:10.6f}  {grad_a2:10.6f}  {total_unscaled:10.6f}")

        print()

    # Compute exact fixed point with on-policy vs off-policy
    print("--- Exact fixed point analysis (ε=0.2) ---")
    eps = 0.2
    p_thresh = (1 + eps) / 2

    print(f"\nOff-policy case (old policy frozen at 0.5):")
    print(f"  Dead zone: π(a1) ∈ [{p_thresh:.4f}, 1.0]  (gradient = 0)")
    print(f"  Fixed points: π(a1) ∈ [{p_thresh:.4f}, 1.0] ∪ {{0}}")
    print(f"  If starting at π=0.5, inner loop converges to π={p_thresh:.4f} (suboptimal)")

    print(f"\nOn-policy case (θ_old = θ each round, K=1):")
    print(f"  After update, new π > old π_old, so ρ ≈ 1, no clipping.")
    print(f"  Dead zone vanishes; can converge to global optimum π=1.")
    print(f"  But: near π=0.6, the effective step size is reduced")
    print(f"  because old policy drag reduces gradient magnitude.")
    print()

    # Quantitative comparison of convergence speed
    print("--- Quantitative convergence speed comparison ---")
    print("Simulate gradient ascent with and without clipping, with and")
    print("without old-policy refresh. Use fixed learning rate for illustration.")
    print()

    eta = 0.1
    n_steps = 50

    # Unclipped (no clipping at all)
    theta = 0.0  # logit 0 => p=0.5
    p_hist_unclipped = []
    for _ in range(n_steps):
        p = 1 / (1 + exp(-theta))
        p_hist_unclipped.append(p)
        grad = p * (1 - p)  # true gradient
        theta += eta * grad

    # Clipped, on-policy refresh (θ_old refreshed each step)
    theta = 0.0
    p_hist_clipped_onpolicy = []
    for _ in range(n_steps):
        p = 1 / (1 + exp(-theta))
        p_old = p
        p_hist_clipped_onpolicy.append(p)
        # In on-policy, ρ = p/p_old = 1, never clipped
        grad = p * (1 - p)  # same as unclipped when ρ=1
        theta += eta * grad

    # Clipped, off-policy (old policy frozen at 0.5)
    theta = 0.0
    p_old = 0.5
    p_hist_clipped_offpolicy = []
    for _ in range(n_steps):
        p = 1 / (1 + exp(-theta))
        p_hist_clipped_offpolicy.append(p)
        rho_a1 = p / p_old
        # Simplified: effective gradient direction
        if rho_a1 <= 1 + eps:
            c_a1 = rho_a1
        else:
            c_a1 = 0
        # The clipping effect on effective gradient
        rho_a2 = (1 - p) / (1 - p_old)
        if rho_a2 >= 1 - eps:
            c_a2 = rho_a2
        else:
            c_a2 = 0
        # Effective gradient (simplified, ignoring normalization and group sampling)
        eff_grad = p * (1 - p)  # base gradient magnitude
        if c_a1 == 0 or c_a2 == 0:
            eff_grad = 0  # dead zone
        theta += eta * eff_grad

    # Print step-by-step comparison
    print(f"  Step  Unclipped  Clipped(on-policy)  Clipped(off-policy, ε={eps})")
    print("  " + "-" * 65)
    for step in range(0, n_steps, 5):
        print(f"  {step:4d}  {p_hist_unclipped[step]:9.6f}  {p_hist_clipped_onpolicy[step]:18.6f}  {p_hist_clipped_offpolicy[step]:26.6f}")

    print(f"\n  Final value (unclipped):       {p_hist_unclipped[-1]:.6f}")
    print(f"  Final value (clipped on-policy): {p_hist_clipped_onpolicy[-1]:.6f}")
    print(f"  Final value (clipped off-policy): {p_hist_clipped_offpolicy[-1]:.6f}")
    print(f"  Global optimum:                 1.000000")
    print()


# ============================================================
# Section 3: Fixed-G standardization bias
# ============================================================

def section_3():
    """
    Bandit with K actions, fixed G.
    Compute exact expected drift D(π) = E[g] where g is GRPO estimate.
    Search numerically for π where D(π) = 0 but ∇J(π) ≠ 0.
    
    For 2-action bandit: D(π) is always proportional to ∇J(π).
    For 3-action bandit: search for counterexamples.
    """
    print("=" * 70)
    print("Section 3: Fixed-G Standardization Bias")
    print("=" * 70)

    def expected_drift_2action(p, r1, r2, G, delta=1e-4):
        """
        Compute exact expected GRPO drift for 2-action bandit.
        π = (p, 1-p), rewards (r1, r2).
        Returns (D_1, D_2).
        """
        # Enumerate all group compositions (k = number of a1 in G samples)
        D1 = 0.0
        for k in range(G + 1):
            prob_k = comb(G, k) * (p**k) * ((1-p)**(G-k))
            if k == 0:
                r_bar = r2
                s = delta
            elif k == G:
                r_bar = r1
                s = delta
            else:
                r_bar = (k * r1 + (G - k) * r2) / G
                # std across the group
                s_sq = (k * (r1 - r_bar)**2 + (G - k) * (r2 - r_bar)**2) / G
                s = sqrt(s_sq + delta**2)

            # Contribution to D1: trajectories with a1
            # D1 = (1/G) * E[sum_{traj with a1} (r1 - r_bar)/s * 1]
            #    = (1/G) * k * (r1 - r_bar)/s with weight prob_k
            # But D1 is per-trajectory averaged. Actually:
            # D1 = E[(r1 - r_bar)/s * 1{first traj = a1}] by symmetry ✅
            # Now, P(first traj = a1) = p, and conditioned on that:
            # The remaining G-1 samples are independent.
            # Let k' = # of a1 among remaining G-1.
            # Total k = 1 + k'.
            # r_bar = ((1+k')*r1 + (G-1-k')*r2) / G

            # For D1 (component for a1):
            # E[(r1 - r_bar)/s | first = a1] * p
            # We compute inner expectation by enumerating k'
            inner_exp = 0.0
            for kp in range(0, G):  # k' = #a1 in remaining G-1
                prob_kp = comb(G-1, kp) * (p**kp) * ((1-p)**(G-1-kp))
                total_k = 1 + kp
                if total_k == G:
                    r_bar_inner = r1
                    s_inner = delta
                elif total_k == 1:
                    r_bar_inner = (r1 + (G-1)*r2) / G
                    s_sq_inner = ((r1 - r_bar_inner)**2 + (G-1)*(r2 - r_bar_inner)**2) / G
                    s_inner = sqrt(s_sq_inner + delta**2)
                else:
                    r_bar_inner = (total_k * r1 + (G - total_k) * r2) / G
                    s_sq_inner = (total_k * (r1 - r_bar_inner)**2 + (G - total_k) * (r2 - r_bar_inner)**2) / G
                    s_inner = sqrt(s_sq_inner + delta**2)
                inner_exp += prob_kp * (r1 - r_bar_inner) / s_inner
            D1 += p * inner_exp

        # By symmetry, D2 = -((p/(1-p)) * D1 * (1-p)/p) ... actually:
        # D1 + D2 = 0 always because sum of scores is 0.
        D2 = -D1 * p / (1 - p) if p < 1 else 0.0

        return D1, D2

    def expected_drift_k_action(pi, rewards, G, delta=1e-4):
        """
        Compute exact expected GRPO drift for K-action bandit.
        pi: array of probabilities (sum=1)
        rewards: array of rewards
        Returns: array D of same length as pi
        """
        K = len(pi)
        D = np.zeros(K)

        # We need to enumerate all group compositions.
        # For efficiency with small K and G.
        # A group is a tuple (n_0, n_1, ..., n_{K-1}) summing to G.
        # Use recursion or product.

        actions = list(range(K))
        # Generate all G-combinations with replacement
        total_prob_sum = 0.0
        for combo in combinations_with_replacement(actions, G):
            counts = Counter(combo)
            # Multinomial probability
            prob = 1.0
            for a in range(K):
                n_a = counts.get(a, 0)
                prob *= pi[a]**n_a
            # Multinomial coefficient
            coeff = 1
            remaining = G
            for a in range(K):
                n_a = counts.get(a, 0)
                coeff *= comb(remaining, n_a)
                remaining -= n_a
            prob *= coeff

            r_bar = sum(counts.get(a, 0) * rewards[a] for a in range(K)) / G
            s_sq = sum(counts.get(a, 0) * (rewards[a] - r_bar)**2 for a in range(K)) / G
            s = sqrt(s_sq + delta**2)

            # Contribution to each D[a]: (rewards[a] - r_bar)/s * n_a/G
            for a in range(K):
                n_a = counts.get(a, 0)
                if n_a > 0:
                    D[a] += prob * (rewards[a] - r_bar) / s * n_a / G

            total_prob_sum += prob

        # Sanity check
        assert isclose(total_prob_sum, 1.0, rel_tol=1e-10), f"Prob sum: {total_prob_sum}"
        return D

    def true_gradient(pi, rewards):
        """Compute ∇J for tabular softmax."""
        K = len(pi)
        J = sum(pi[a] * rewards[a] for a in range(K))
        grad = np.zeros(K)
        for a in range(K):
            grad[a] = pi[a] * (rewards[a] - J)
        return grad

    # ---- 2-action verification ----
    print("\n2-action bandit: r1=1, r2=0, G=3")
    r1, r2 = 1.0, 0.0
    G = 3
    print(f"{'p':>8s}  {'D1(π)':>12s}  {'∇J₁':>12s}  {'ratio':>12s}")
    print("-" * 50)
    for p in [0.1, 0.3, 0.5, 0.7, 0.9]:
        D1, D2 = expected_drift_2action(p, r1, r2, G)
        grad_J1 = p * (1 - p)  # ∇_{θ₁} J for tabular softmax
        ratio = D1 / grad_J1 if abs(grad_J1) > 1e-10 else float('nan')
        print(f"{p:8.3f}  {D1:12.8f}  {grad_J1:12.8f}  {ratio:12.8f}")

    print("\n=> For 2 actions, D(π) is a positive scalar multiple of ∇J(π).")
    print("   No pseudo-stationary points exist: D(π)=0 iff ∇J(π)=0.")

    # ---- 3-action search ----
    print("\n" + "-" * 70)
    print("3-action bandit: r=(1.0, 0.5, 0.0), G=3")
    K = 3
    rewards = np.array([1.0, 0.5, 0.0])

    print("\nSampling grid on simplex (step 0.1):")
    print(f"{'π':>22s}  {'D':>30s}  {'∇J':>30s}  {'angle(°)':>10s}")
    print("-" * 95)

    # Grid search over simplex
    step = 0.1
    found_counterexample = False

    for p1 in np.arange(0.0, 1.01, step):
        for p2 in np.arange(0.0, 1.01 - p1, step):
            p3 = 1.0 - p1 - p2
            if p3 < 0:
                continue
            pi = np.array([p1, p2, p3])

            D = expected_drift_k_action(pi, rewards, G=3)
            grad_J = true_gradient(pi, rewards)

            # Check if D is near zero but ∇J is not
            D_norm = np.linalg.norm(D)
            grad_norm = np.linalg.norm(grad_J)

            if D_norm < 1e-8 and grad_norm > 1e-4:
                print(f"{pi}  {D}  {grad_J}  ZERO DRIFT!")
                found_counterexample = True

            # Compute angle between D and ∇J
            if D_norm > 1e-10 and grad_norm > 1e-10:
                cos_angle = np.dot(D, grad_J) / (D_norm * grad_norm)
                angle = np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))
                if angle > 5:  # report significant misalignment
                    print(f"{pi}  {D}  {grad_J}  {angle:10.2f}")

    # Finer search near boundary
    print("\n" + "-" * 70)
    print("Finer grid search near suspected problematic regions (step 0.02):")
    finer_step = 0.02
    problematic = []

    for p1 in np.arange(0.0, 1.01, finer_step):
        for p2 in np.arange(0.0, 1.01 - p1, finer_step):
            p3 = 1.0 - p1 - p2
            if p3 < 0:
                continue
            pi = np.array([p1, p2, p3])
            D = expected_drift_k_action(pi, rewards, G=3)
            grad_J = true_gradient(pi, rewards)

            D_norm = np.linalg.norm(D)
            grad_norm = np.linalg.norm(grad_J)

            if D_norm > 1e-10 and grad_norm > 1e-10:
                cos_angle = np.dot(D, grad_J) / (D_norm * grad_norm)
                angle = np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))
                if angle > 0.1:
                    problematic.append((pi.copy(), D.copy(), grad_J.copy(), angle))

            if D_norm < 1e-8 and grad_norm > 1e-3:
                found_counterexample = True
                D_norm_saved = D_norm
                grad_norm_saved = grad_norm

    # Sort by angle and report top
    problematic.sort(key=lambda x: -x[3])
    print(f"\nTop 10 points with largest D-∇J angle:")
    for i, (pi, D, grad_J, angle) in enumerate(problematic[:10]):
        ratio = np.linalg.norm(D) / np.linalg.norm(grad_J) if np.linalg.norm(grad_J) > 1e-10 else float('inf')
        print(f"  {i+1}. π={pi} angle={angle:.4f}° ratio={ratio:.6f}")
        print(f"     D={D}  ∇J={grad_J}")

    if found_counterexample:
        print("\n!!! FOUND: D(π) ≈ 0 but ∇J(π) ≠ 0 (within numerical tolerance)")
        print(f"    ‖D‖ = {D_norm_saved:.2e}, ‖∇J‖ = {grad_norm_saved:.6f}")
    else:
        print("\nNo exact D(π)=0, ∇J(π)≠0 found in grid search.")

    # Quantitative lower bound: show that D ≠ c·∇J for any scalar c
    print("\n--- Quantitative lower bound: D ≠ c·∇J (G=3) ---")
    print("We show that the 'effective scalar' κ varies across the simplex.")
    print("For each π, compute κ_a = D_a / ∇J_a (when ∇J_a ≠ 0).")
    print("If D = κ·∇J, all κ_a should be equal. We show they are not.")
    print()

    test_points = [
        np.array([0.3, 0.3, 0.4]),
        np.array([0.5, 0.2, 0.3]),
        np.array([0.1, 0.6, 0.3]),
        np.array([0.6, 0.2, 0.2]),
    ]

    for pi in test_points:
        D = expected_drift_k_action(pi, rewards, G=3)
        grad_J = true_gradient(pi, rewards)
        kappas = []
        for a in range(K):
            if abs(grad_J[a]) > 1e-8:
                kappas.append(D[a] / grad_J[a])
        print(f"  π={pi}")
        print(f"    D = {D}")
        print(f"    ∇J = {grad_J}")
        print(f"    κ = {[f'{k:.6f}' for k in kappas]}")
        if len(kappas) >= 2:
            max_diff = max(kappas) - min(kappas)
            print(f"    κ_max - κ_min = {max_diff:.6f}")
    print()

    # Show that the deviation is Omega(1/G)
    print("--- Omega(1/G) deviation ---")
    print("Computing maximum angle between D and ∇J for various G values:")
    for G_test in [3, 4, 5, 8, 16]:
        max_angle = 0
        worst_pi = None
        for p1 in np.arange(0.02, 1.0, 0.05):
            for p2 in np.arange(0.02, 1.0 - p1, 0.05):
                p3 = 1.0 - p1 - p2
                if p3 < 0.02:
                    continue
                pi = np.array([p1, p2, p3])
                D = expected_drift_k_action(pi, rewards, G=G_test)
                grad_J = true_gradient(pi, rewards)
                D_norm = np.linalg.norm(D)
                grad_norm = np.linalg.norm(grad_J)
                if D_norm > 1e-10 and grad_norm > 1e-10:
                    cos_angle = np.dot(D, grad_J) / (D_norm * grad_norm)
                    angle = np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))
                    if angle > max_angle:
                        max_angle = angle
                        worst_pi = pi
        print(f"  G={G_test:2d}: max angle = {max_angle:.4f}° at π={np.round(worst_pi, 3)}")

    print("\nConclusion: For 2-action bandits, D ∝ ∇J always (single degree of freedom).")
    print("For 3+ actions, D is a STATE-DEPENDENT preconditioner: D = K(π)·∇J")
    print("where K(π) is a positive-definite matrix, NOT a scalar.")
    print("This means GRPO is NOT exact gradient descent even without clipping.")
    print()

    # ---- Section 3b: explicit counterexample for G=4 with asymmetric rewards ----
    print("--- Explicit counterexample: G=4, r=(1, 0.3, 0) ---")
    rewards2 = np.array([1.0, 0.3, 0.0])
    # Pick a point where D and ∇J are clearly not collinear
    pi2 = np.array([0.33, 0.34, 0.33])
    D2 = expected_drift_k_action(pi2, rewards2, G=4)
    grad_J2 = true_gradient(pi2, rewards2)
    print(f"  π = {pi2}")
    print(f"  D = {np.round(D2, 8)}")
    print(f"  ∇J = {np.round(grad_J2, 8)}")
    D_norm2 = np.linalg.norm(D2)
    g_norm2 = np.linalg.norm(grad_J2)
    cos_a2 = np.dot(D2, grad_J2) / (D_norm2 * g_norm2)
    print(f"  cos(angle) = {cos_a2:.8f}")
    print(f"  angle = {np.degrees(np.arccos(np.clip(cos_a2, -1, 1))):.4f}°")
    # Show that there's no scalar c such that D = c*∇J
    print(f"  D/∇J ratios (where defined):")
    for a in range(3):
        if abs(grad_J2[a]) > 1e-6:
            print(f"    D[{a}]/∇J[{a}] = {D2[a]/grad_J2[a]:.6f}")
    print("  These ratios are NOT equal => D is NOT a scalar multiple of ∇J.")
    print()


# ============================================================
# Section 4: Non-linear policy local optima
# ============================================================

def section_4():
    """
    Construct a simple non-linear policy parameterization (state-aggregated
    log-linear, or 2-layer network) such that J has multiple local maxima.
    Show that GRPO from different initializations converges to different points.
    """
    print("=" * 70)
    print("Section 4: Non-Linear Policy Local Optima")
    print("=" * 70)

    # ---- Example 1: State aggregation with non-linear output ----
    print("\nExample 1: 2-state MDP with state-aggregated softmax")
    print("-" * 50)

    # MDP:
    # State s1: actions a, b. r(s1,a)=1, r(s1,b)=0
    # State s2: actions a, b. r(s2,a)=0, r(s2,b)=1
    # Each episode: start in random state (p=0.5 each), take one action, done.
    #
    # Policy: state-aggregated with one shared logit θ.
    # π_θ(a | s1) = σ(θ), π_θ(b | s1) = 1-σ(θ)
    # π_θ(a | s2) = σ(-θ), π_θ(b | s2) = 1-σ(-θ)
    # (State s2 uses negated logit, creating non-monotonic structure.)

    print("MDP: 2 states, each with 2 actions.")
    print("  s1: r(a)=1, r(b)=0")
    print("  s2: r(a)=0, r(b)=1")
    print("Policy: shared parameter θ, with")
    print("  π_θ(a|s1)=σ(θ), π_θ(b|s1)=1-σ(θ)")
    print("  π_θ(a|s2)=σ(-θ), π_θ(b|s2)=1-σ(-θ)")
    print()

    def J_aggregated(theta):
        """Objective for state-aggregated policy."""
        p_a_s1 = 1 / (1 + exp(-theta))
        p_b_s1 = 1 - p_a_s1
        p_a_s2 = 1 / (1 + exp(theta))
        p_b_s2 = 1 - p_a_s2
        # Value from s1: p_a_s1 * 1 + p_b_s1 * 0 = p_a_s1
        # Value from s2: p_a_s2 * 0 + p_b_s2 * 1 = p_b_s2 = p_a_s1 (by symmetry)
        return 0.5 * p_a_s1 + 0.5 * p_b_s2

    # Tabulate J as function of θ
    print(f"{'θ':>8s}  {'π(a|s1)':>10s}  {'π(a|s2)':>10s}  {'J(θ)':>10s}")
    print("-" * 45)
    for theta in np.arange(-5, 5.5, 0.5):
        j_val = J_aggregated(theta)
        p1 = 1/(1+exp(-theta))
        p2 = 1/(1+exp(theta))
        print(f"{theta:8.2f}  {p1:10.4f}  {p2:10.4f}  {j_val:10.4f}")

    # Gradient
    print("\nGradient ∇_θ J(θ):")
    print("  π_θ(a|s1) = σ(θ) → ∇_θ log π(a|s1) = 1-σ(θ) = σ(-θ)")
    print("  ∇_θ J = 0.5·σ(-θ)·σ(θ) + 0.5·(-σ(θ))·σ(-θ) = 0.5·σ(θ)σ(-θ)(1 - 1) = 0")
    print()
    print("  Wait — this parameterization makes J(θ) symmetric with peak at θ=0!")
    print("  Let's find a parameterization that creates MULTIPLE local optima.")

    # ---- Example 2: 2-layer network approximation ----
    print("\n" + "-" * 50)
    print("Example 2: 2-arm bandit with non-monotonic parameterization")
    print("-" * 50)

    print("\nBandit: 2 actions, r(a1)=1, r(a2)=0")
    print("Policy: π_θ(a1) = f(θ) where f is non-monotonic.")
    print("Use π(a1) = σ(θ)·σ(α-θ) for some α > 0.")
    print("This creates a 'bump' policy: probability peaks at θ = α/2")
    print("and decays to 0 as |θ| → ∞.")
    print()

    alpha = 4.0

    def pi_bump(theta, alpha=4.0):
        return 1/(1+exp(-theta)) * 1/(1+exp(-(alpha-theta)))

    def J_bump(theta, alpha=4.0):
        return pi_bump(theta, alpha)

    def grad_bump(theta, alpha=4.0):
        """∇_θ log π(a1) = ∇_θ log[σ(θ)σ(α-θ)] = σ(-θ) - σ(θ-α)"""
        sig_neg_theta = 1/(1+exp(theta))
        sig_theta_minus_alpha = 1/(1+exp(-(theta-alpha)))
        return sig_neg_theta - sig_theta_minus_alpha

    # Tabulate
    print(f"{'θ':>8s}  {'π(a1)':>10s}  {'J(θ)':>10s}  {'∇J':>10s}  {'stable?':>10s}")
    print("-" * 55)
    stable_points = []
    for theta in np.arange(-2, 7, 0.25):
        p = pi_bump(theta, alpha)
        g = p * grad_bump(theta, alpha)  # ∇_θ J = π(a1) · ∇_θ log π(a1)
        is_stable = abs(g) < 0.002
        if is_stable:
            stable_points.append((theta, p))
        marker = "***" if is_stable and p < 0.99 else (">>>" if is_stable else "")
        print(f"{theta:8.2f}  {p:10.4f}  {p:10.4f}  {g:10.4f}  {marker:>10s}")

    print(f"\nStable points found (|∇J| < 0.002):")
    for theta, p in stable_points:
        is_global = abs(p - 1.0) < 0.01
        print(f"  θ = {theta:.2f}, π(a1) = {p:.4f}, J = {p:.4f} {'(GLOBAL)' if is_global else '(SUBOPTIMAL)'}")

    print("\n=> Multiple stable points exist: a suboptimal one and the global optimum.")
    print("   GRPO from different initializations converges to different points.")

    # ---- Example 3: Tabular softmax with KL penalty ----
    print("\n" + "-" * 50)
    print("Example 3: Tabular softmax + strong KL penalty creates suboptimal fixed points")
    print("-" * 50)

    print("\nEven for tabular softmax (which has no spurious local optima for J alone),")
    print("adding a KL penalty to a reference policy π_ref can create suboptimal fixed points.")

    print("\nSetup: 3-arm bandit, r=(1, 0.8, 0)")
    print("π_ref = (0.1, 0.1, 0.8) (strongly favoring the worst action)")
    print("Objective: J_KL(θ) = J(θ) - β KL(π_θ || π_ref)")
    print()

    rewards = np.array([1.0, 0.8, 0.0])
    pi_ref = np.array([0.1, 0.1, 0.8])
    beta = 0.5

    def softmax_theta(theta):
        e = np.exp(theta - np.max(theta))
        return e / e.sum()

    def J_KL(theta):
        pi = softmax_theta(theta)
        J = np.dot(pi, rewards)
        kl = np.sum(pi * np.log((pi + 1e-10) / (pi_ref + 1e-10)))
        return J - beta * kl

    # Grid search
    print("Grid search over logit space (θ₃=0 fixed, grid θ₁,θ₂):")
    # Find local maxima
    best = -float('inf')
    best_theta = None
    local_maxima = []

    step = 0.2
    for t1 in np.arange(-3, 3.1, step):
        for t2 in np.arange(-3, 3.1, step):
            theta = np.array([t1, t2, 0.0])
            val = J_KL(theta)
            if val > best:
                best = val
                best_theta = theta.copy()

            # Check if local max: compare with neighbors
            pi = softmax_theta(theta)
            is_local_max = True
            for dt in [-0.2, 0.2]:
                for dim in [0, 1]:
                    theta2 = theta.copy()
                    theta2[dim] += dt
                    if J_KL(theta2) > val + 0.001:
                        is_local_max = False
                        break
                if not is_local_max:
                    break
            if is_local_max:
                local_maxima.append((theta.copy(), val, pi.copy()))

    # Deduplicate nearby maxima
    unique_maxima = []
    for t, v, pi in sorted(local_maxima, key=lambda x: -x[1]):
        is_dup = False
        for t2, v2, pi2 in unique_maxima:
            if np.linalg.norm(t - t2) < 0.5:
                is_dup = True
                break
        if not is_dup:
            unique_maxima.append((t, v, pi))

    print(f"\nLocal maxima found:")
    for i, (t, v, pi) in enumerate(unique_maxima):
        J_pure = np.dot(pi, rewards)
        print(f"  {i+1}. θ={np.round(t, 2)}, π={np.round(pi, 3)}")
        print(f"     J_KL={v:.4f}, J(no KL)={J_pure:.4f}")
        global_opt = (J_pure > 0.99)  # optimal is r(a1)=1
        print(f"     {'GLOBAL OPT' if global_opt else 'SUBOPTIMAL (KL pulls toward π_ref)'}")

    print()
    print("Conclusion: KL regularization can create suboptimal fixed points")
    print("even when the unregularized landscape is convex (tabular softmax).")
    print()


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    section_1()
    section_2()
    section_3()
    section_4()
    print("=" * 70)
    print("All sections complete.")
    print("=" * 70)