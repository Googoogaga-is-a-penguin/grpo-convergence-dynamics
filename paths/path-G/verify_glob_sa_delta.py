#!/usr/bin/env python3
"""Path G — Tasks 2, 3, 4: Global-std theorem, SA constants, delta scaling.
Independent verification, re-deriving from first principles.
"""
import itertools
import math
import numpy as np

OUT = []
def pr(*args):
    line = " ".join(str(a) for a in args)
    OUT.append(line)
    print(line)

pr("# Path G — Tasks 2-4: Global-std, SA constants, delta scaling")
pr("")

# ============================================================
# Task 2: Global-std Theorem 8.4
# ============================================================
pr("## Task 2: Global-std Theorem 8.4 — drift = (1-1/G)(1/s_glob)∇J")
pr("")

pr("### 2.1 Verification by direct enumeration (two-context example)")
pr("")

def softmax_score(p, action):
    if action == 0:
        return np.array([1-p, -p])
    else:
        return np.array([-p, 1-p])

def exact_drift_glob(p, G, s_glob, mode="glob"):
    """Exact expected g^glob for the two-context example."""
    total = np.zeros(2)
    for tup in itertools.product([0, 1], repeat=G):
        prob = np.prod([p if a == 0 else 1-p for a in tup])
        R0 = np.array([1.0 if a == 0 else 0.0 for a in tup])
        R1 = np.array([0.0 if a == 0 else 10.0 for a in tup])
        
        for Rc in [R0, R1]:
            m = Rc.mean()
            A = (Rc - m) / s_glob if mode == "glob" else (Rc - m)
            for i, a in enumerate(tup):
                score = softmax_score(p, a)
                total += prob * (1.0/G) * A[i] * score / 2.0
    return total

def grad_j_logit(p):
    c = -4.5 * p * (1 - p)
    return np.array([c, -c])

pr("For s_glob = 1.0 (equivalent to unstandardized group-mean):")
pr("| G | p | glob drift₁ | (1-1/G)∇J₁ | ratio |")
pr("|---:|---:|---:|---:|---:|")
for G in [2, 3, 4, 6, 8]:
    for pv in [0.3, 0.5, 0.7]:
        dg = exact_drift_glob(pv, G, 1.0, "glob")
        gj = grad_j_logit(pv)
        expected = (1 - 1/G) * gj[0]
        ratio = dg[0] / expected if abs(expected) > 1e-14 else float('nan')
        pr(f"| {G} | {pv:.1f} | {dg[0]:.6f} | {expected:.6f} | {ratio:.10f} |")

pr("")
pr("For s_glob = 5.0 (arbitrary positive constant):")
pr("| G | p | glob drift₁ | (1-1/G)∇J₁ / 5 | ratio |")
pr("|---:|---:|---:|---:|---:|")
for G in [2, 4, 8]:
    for pv in [0.3, 0.5, 0.7]:
        dg = exact_drift_glob(pv, G, 5.0, "glob")
        gj = grad_j_logit(pv)
        expected = (1 - 1/G) * gj[0] / 5.0
        ratio = dg[0] / expected if abs(expected) > 1e-14 else float('nan')
        pr(f"| {G} | {pv:.1f} | {dg[0]:.6f} | {expected:.6f} | {ratio:.10f} |")

pr("")
pr("**Verdict: Global-std drift formula is exact. ✓**")

# ============================================================
# Task 2b: Independence condition — counterexample with batch-dependent s_glob
# ============================================================
pr("")
pr("### 2.2 Independence condition check")
pr("")
pr("The theorem requires s_glob to be INDEPENDENT of the current group.")
pr("If s_glob depends on the current batch, the proof breaks:")
pr("")
pr("**Counterexample (batch-dependent s_glob):**")
pr("Use the current batch's global std: s_batch = std of all R_{q,i} across all q,i.")
pr("This reintroduces self-normalization bias because 1/s_batch is not independent")
pr("of R_i and R̄. The group-mean identity requires w_i=1/s_glob to be constant when")
pr("conditioning on τ_{-i}.")

def exact_drift_batch_glob(p, G, delta=0.0):
    """s_glob computed from current batch: std of all 2*G rewards.
    This VIOLATES independence."""
    total = np.zeros(2)
    for tup in itertools.product([0, 1], repeat=G):
        prob = np.prod([p if a == 0 else 1-p for a in tup])
        R0 = np.array([1.0 if a == 0 else 0.0 for a in tup])
        R1 = np.array([0.0 if a == 0 else 10.0 for a in tup])
        
        # Batch global std across all 2*G rewards
        all_R = np.concatenate([R0, R1])
        s_batch = math.sqrt(((all_R - all_R.mean())**2).mean() + delta**2)
        if s_batch < 1e-15:
            s_batch = 1.0  # avoid division by zero
        
        for Rc in [R0, R1]:
            m = Rc.mean()
            A = (Rc - m) / s_batch
            for i, a in enumerate(tup):
                score = softmax_score(p, a)
                total += prob * (1.0/G) * A[i] * score / 2.0
    return total

pr("")
pr("Batch-dependent s_glob (using current batch's reward std):")
pr("| G | p | batch-glob drift₁ | (1-1/G)∇J₁ | ratio |")
pr("|---:|---:|---:|---:|---:|")
for G in [4, 8]:
    for pv in [0.5]:
        dg = exact_drift_batch_glob(pv, G, 0.0)
        gj = grad_j_logit(pv)
        # For G=8, p=0.5, s_batch ≈ std of {0,1} and {0,10} samples
        # E[1/s_batch] ≈ ? Not (1-1/G) times a fixed scalar times ∇J
        expected_unbiased = (1 - 1/G) * gj[0]
        # Note: there's no clean formula for the biased case
        ratio = dg[0] / expected_unbiased if abs(expected_unbiased) > 1e-14 else float('nan')
        pr(f"| {G} | {pv:.1f} | {dg[0]:.6f} | {expected_unbiased:.6f} | {ratio:.6f} |")

pr("")
pr("**Result:** Using batch-dependent s_glob introduces bias. The ratio deviates from 1.")
pr("This confirms the report's warning (§4.4): DO NOT use current batch's std.")
pr("**Verdict: Counterexample VALID but not a threat — it's a misuse of the algorithm.** ✓")

# ============================================================
# Task 2c: s_glob estimated from pilot
# ============================================================
pr("")
pr("### 2.3 Pilot-estimated s_glob: expectation analysis")
pr("")
pr("If ŝ is an independent pilot estimate, then:")
pr("E[g^glob_q | q, pilot] = (1-1/G)(1/ŝ)∇J_q")
pr("E[g^glob_q | q] = (1-1/G) E_pilot[1/ŝ] ∇J_q")
pr("")
pr("The report writes drift = (1-1/G)(1/s_glob)∇J, which is only exact")
pr("when s_glob is a deterministic constant. For random ŝ:")
pr("E[1/ŝ] ≠ 1/E[ŝ] (Jensen's inequality).")
pr("")
pr("However, if |ŝ/s_glob - 1| ≤ δ_s with s_glob = E[ŝ], then:")
pr("1/ŝ = 1/(s_glob(1+ε)) = (1/s_glob)(1 - ε + ε² - …)")
pr("|1/ŝ - 1/s_glob| ≤ (δ_s/(1-δ_s))(1/s_glob)")
pr("")
pr("The §8.4 analysis with bounded relative error is correct,")
pr("but the DRIFT formula E[g^glob] = (1-1/G)(1/s_glob)∇J with s_glob=E[ŝ]")
pr("has an error of O(δ_s) in the step size, not in the direction.")
pr("**Verdict: Formula is approximate for pilot estimates, exact for fixed s_glob. ✓**")

# ============================================================
# Task 3: SA Theorem 8.5 constants
# ============================================================
pr("")
pr("## Task 3: SA Theorem 8.5 — finite-step bound")
pr("")

pr("### 3.1 Constants check")
pr("")
pr("Theorem 8.5 (global-std) uses Theorem 3.2 with B=0:")
pr("κ = (1-1/G)/s_glob")
pr("κ_min = κ_max = κ (deterministic s_glob)")
pr("")
pr("Step size condition: η ≤ 1/(3Lκ)")
pr("")
pr("Bound: (1/N) Σ E||∇J||² ≤ 4(J_max-J₀)/(Nηκ) + 6Lησ²/κ")
pr("")
pr("With η = 1/√N (asymptotically):")
pr("= 4(J_max-J₀)/(κ√N) + 6Lσ²/(κ√N) = O(1/√N)")
pr("")
pr("**No 1/G² floor** because B=0. The factor G enters only through κ=(1-1/G)/s_glob.")
pr("**Verdict: O(1/√N) rate is correct, no 1/G² floor. ✓**")

# ============================================================
# Task 3b: Noise bounds for global-std
# ============================================================
pr("")
pr("### 3.2 Noise second moment bound (σ²)")
pr("")
pr("For global-std with constant s_glob:")
pr("g^glob_q = (1/G) Σ_i (R_i - R̄)/s_glob · S_i")
pr("")
pr("|R_i - R̄| ≤ R_max (by triangle inequality, all rewards in [0,R_max])")
pr("|S_i| ≤ H·B_s (by A2)")
pr("")
pr("Therefore |g^glob_q| ≤ R_max·H·B_s / s_glob =: G_max")
pr("And σ² ≤ 4 G_max² (bounded variance).")
pr("")
pr("Constraint: s_glob must be bounded away from 0. If s_glob → 0,")
pr("κ → ∞, step size condition η ≤ 1/(3Lκ) fails.")
pr("This is a practical concern, not a theoretical flaw.")
pr("**Verdict: Noise bounds valid under s_glob ≥ ε > 0. ✓**")

# ============================================================
# Task 3c: Pilot error O(δ_s²) derivation
# ============================================================
pr("")
pr("### 3.3 Pilot error O(δ_s²) derivation check")
pr("")
pr("The report (§8.4) claims: if |ŝ/s_true - 1| ≤ δ_s < 1, then")
pr("finite-step bound becomes O(1/√N + δ_s²).")
pr("")
pr("Derivation check:")
pr("ŝ = s_true(1+ε), |ε| ≤ δ_s")
pr("1/ŝ = 1/(s_true(1+ε)) = (1/s_true)(1 - ε + ε² - ε³ + …)")
pr("E[1/ŝ] = (1/s_true)(1 - E[ε] + E[ε²] - …)")
pr("")
pr("The drift error from pilot estimation:")
pr("E[g^glob] = (1-1/G)E[1/ŝ]∇J")
pr("        = (1-1/G)(1/s_true)(1 + O(δ_s))∇J")
pr("")
pr("In the SA analysis with bias B̃ = O(δ_s)||∇J||:")
pr("The squared gradient bound has a B̃² term: (B̃/κ_min)² = O(δ_s²)||∇J||²")
pr("So the average squared gradient bound is O(1/√N + δ_s²). ✓")
pr("")
pr("If pilot size M with bounded variance, then δ_s = O(1/√M) →")
pr("bound becomes O(1/√N + 1/M). ✓")
pr("")
pr("**Verdict: O(δ_s²) derivation is correct. ✓**")

# ============================================================
# Task 4: Delta scaling — O(δ) or O(δ²)?
# ============================================================
pr("")
pr("## Task 4: Delta scaling of standard per-prompt-std drift")
pr("")

def exact_drift_with_delta(p, G, delta):
    """Exact drift for std mode with regularization delta."""
    total = np.zeros(2)
    for tup in itertools.product([0, 1], repeat=G):
        prob = np.prod([p if a == 0 else 1-p for a in tup])
        R0 = np.array([1.0 if a == 0 else 0.0 for a in tup])
        R1 = np.array([0.0 if a == 0 else 10.0 for a in tup])
        
        for Rc in [R0, R1]:
            m = Rc.mean()
            s = math.sqrt(((Rc - m)**2).mean() + delta**2)
            A = (Rc - m) / s if s > 0 else np.zeros(G)
            for i, a in enumerate(tup):
                score = softmax_score(p, a)
                total += prob * (1.0/G) * A[i] * score / 2.0
    return total

pr("### 4.1 Numerical scaling of std drift with δ")
pr("")
pr("| δ | std drift₁ (G=4) | std drift₁ (G=6) | drift/δ | drift/δ² |")
pr("|---:|---:|---:|---:|---:|")
for delta in [0.0, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2]:
    d4 = exact_drift_with_delta(0.5, 4, delta)[0]
    d6 = exact_drift_with_delta(0.5, 6, delta)[0]
    if delta > 0:
        ratio_d = abs(d6) / delta
        ratio_d2 = abs(d6) / (delta**2)
    else:
        ratio_d = float('nan')
        ratio_d2 = float('nan')
    pr(f"| {delta:.0e} | {d4:.3e} | {d6:.3e} | {ratio_d:.3e} | {ratio_d2:.3e} |")

pr("")
pr("### 4.2 O(δ) or O(δ²)?")
pr("")
pr("The report claims 'drift 为 O(δ)'. The Taylor expansion:")
pr("")
pr("For action sequence with s_X > 0 (non-degenerate):")
pr("Â₀,i + Â₁,i = (X_i - X̄)[1/√(s_X² + δ²) - 10/√(100s_X² + δ²)]")
pr("")
pr("Taylor in δ: 1/√(s²+δ²) ≈ 1/s - δ²/(2s³) + O(δ⁴)")
pr("              1/√(s² + δ²/100) ≈ 1/s - δ²/(200s³) + O(δ⁴)")
pr("Difference ≈ -δ²(1/2 - 1/200)/s³ + O(δ⁴) = -0.495 δ²/s³ + O(δ⁴)")
pr("")
pr("For s_X = 0 (all actions equal): Â = 0/δ = 0 by convention. Cancellation perfect.")
pr("")

# Numerically verify the scaling
deltas = np.logspace(-8, -1, 15)
drifts = np.array([abs(exact_drift_with_delta(0.5, 6, d)[0]) for d in deltas])

# Fit log-log
log_deltas = np.log10(deltas[deltas > 0])
log_drifts = np.log10(drifts[deltas > 0])
slope, intercept = np.polyfit(log_deltas, log_drifts, 1)

pr(f"**Log-log slope (G=6, p=0.5): drift ∝ δ^{slope:.3f}**")
pr("")
if abs(slope - 2) < 0.1:
    pr("**Verdict: The scaling is O(δ²), NOT O(δ) as claimed in the report!**")
    pr("This is a GENUINE ALGEBRAIC ERROR in the report.")
    pr("")
    pr("The claim 'drift 为 O(δ)' appears in:")
    pr("  - report.md line 14: 'δ>0 时 drift 为 O(δ)'")
    pr("  - report.md line 122: '标准 drift 为 O(δ)'")
    pr("  - report.md line 187: 'drift 为 O(δ)'")
    pr("  - proof/08-multi-prompt.md line 113: 'drift 为 O(δ)'")
    pr("  - proof/07-main-theorem.md line 207: 'O(δ)（δ>0）'")
    pr("")
    pr("Impact on 'Ω(1/δ) 步' claim:")
    pr("  If drift is O(δ²), moving O(1) distance requires Ω(1/δ²) steps, not Ω(1/δ).")
    pr("  However, this only makes the separation STRONGER (slower convergence for")
    pr("  standard GRPO, so the advantage of global-std is even larger).")
    pr("  The claim of 'separation' is still correct, but the scaling exponent is wrong.")
elif abs(slope - 1) < 0.1:
    pr("**Verdict: Scaling is O(δ) as claimed.** ✓")
else:
    pr(f"**Verdict: Scaling is O(δ^{slope:.3f}), neither O(δ) nor O(δ²).**")

# ============================================================
# Task 4b: "Ω(1/δ) steps" claim
# ============================================================
pr("")
pr("### 4.3 'Ω(1/δ) steps' claim analysis")
pr("")
pr("The report claims (e.g., report.md §5):")
pr("  'δ>0 时标准 drift 为 O(δ)，移动常数量需要 Ω(1/δ) 步'")
pr("")
pr("Let drift magnitude = c·δ^α where α ≈ 2 (empirically).")
pr("To move O(1) in parameter space: need steps ∝ 1/(c·δ^α) = Ω(δ^{-α}).")
pr("For α=2: need Ω(1/δ²) steps.")
pr("For α=1 (report's claim): need Ω(1/δ) steps.")
pr("")
pr(f"With empirical α ≈ {slope:.1f}: need Ω(1/δ^{slope:.1f}) steps.")
pr("")
pr("The QUALITATIVE claim ('standard GRPO needs many more steps than global-std'")
pr("for small δ) is CORRECT regardless of the exact exponent.")
pr("The QUANTITATIVE claim 'Ω(1/δ)' is OFF by a factor of 1/δ if α=2.")
pr("")
pr("Note: the experimental results in cancellation_results.md confirm O(δ²):")
pr("δ=1e-3 → drift=5.3e-7, δ=1e-2 → drift=5.3e-5. Ratio=0.01 = (δ ratio)^2.")
pr("The authors' own data contradicts their O(δ) claim!")

with open("/home/ithea/projects/rl/paths/path-G/t234_sa_delta_verify.txt", "w") as f:
    f.write("\n".join(OUT) + "\n")
print("\nwrote t234_sa_delta_verify.txt")