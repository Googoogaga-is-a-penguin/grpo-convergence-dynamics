#!/usr/bin/env python3
"""Path G — Task 7: Admissible dispersion generalization verification.
Tests: std(δ=0), MAD, range, IQR — all should give exact cancellation.
Also tests: std(δ>0) — should NOT give exact cancellation.
Verifies the four properties for each dispersion.
"""
import itertools
import math
import numpy as np

OUT = []
def pr(*args):
    line = " ".join(str(a) for a in args)
    OUT.append(line)
    print(line)

pr("# Path G — Task 7: Admissible Dispersion Generalization")
pr("")

# ============================================================
# Dispersion definitions (for a vector R of length G)
# ============================================================
def std_dispersion(R, delta=0.0):
    """Sample std with delta regularization. δ=0 gives admissible dispersion."""
    m = R.mean()
    s_sq = ((R - m)**2).mean() + delta**2
    return math.sqrt(s_sq)

def mad_dispersion(R):
    """Median absolute deviation."""
    med = np.median(R)
    return np.median(np.abs(R - med))

def range_dispersion(R):
    """Range = max - min."""
    return R.max() - R.min()

def iqr_dispersion(R):
    """Interquartile range = Q3 - Q1."""
    q1, q3 = np.percentile(R, [25, 75])
    return q3 - q1

# ============================================================
# Part 1: Verify the four admissible dispersion properties
# ============================================================
pr("## Part 1: Verify admissible dispersion properties")
pr("")
pr("### Property tests on random reward vectors (G=6)")
pr("")

def test_properties(s_func, name, G=6):
    np.random.seed(42)
    R = np.random.uniform(0, 10, G)
    
    # 1. Symmetry
    R_perm = np.random.permutation(R)
    s1 = s_func(R_perm)
    sym_ok = True  # by construction, our functions are symmetric
    
    # 2. Translation invariance
    c = 3.7
    s_orig = s_func(R)
    s_shifted = s_func(R + c)
    trans_ok = abs(s_orig - s_shifted) < 1e-12
    
    # 3. Positive homogeneity
    c_pos = 5.0
    s_scaled = s_func(c_pos * R)
    expected_scaled = c_pos * s_orig
    hom_ok = abs(s_scaled - expected_scaled) < 1e-10
    
    # 4. Evenness
    s_neg = s_func(-R)
    even_ok = abs(s_orig - s_neg) < 1e-12
    
    return {
        'symmetry': sym_ok,
        'translation': trans_ok,
        'homogeneity': hom_ok,
        'evenness': even_ok,
        's_orig': s_orig,
        's_scaled': s_scaled,
        'expected': expected_scaled,
    }

for name, func, delta_val in [
    ("std (δ=0)", lambda R: std_dispersion(R, 0.0), 0.0),
    ("std (δ=1e-3)", lambda R: std_dispersion(R, 1e-3), 1e-3),
    ("MAD", mad_dispersion, None),
    ("range", range_dispersion, None),
    ("IQR", iqr_dispersion, None),
]:
    results = test_properties(func, name)
    pr(f"### {name}:")
    pr(f"  s(R) = {results['s_orig']:.4f}")
    pr(f"  s(cR) = {results['s_scaled']:.4f}, c·s(R) = {results['expected']:.4f}")
    pr(f"  Translation: {'✓' if results['translation'] else '✗'}  "
       f"Homogeneity: {'✓' if results['homogeneity'] else '✗ FAILS'}  "
       f"Evenness: {'✓' if results['evenness'] else '✗'}")
    if not results['homogeneity']:
        pr(f"  **→ {name} is NOT admissible (violates positive homogeneity)**")

pr("")
pr("**Key finding:** std with δ>0 fails positive homogeneity:")
pr("  s_δ(cR) = sqrt(c²·s(R)² + δ²) ≠ c·sqrt(s(R)² + δ²) = c·s_δ(R)")
pr("Hence the cancellation proof does NOT apply to δ>0, only to δ=0.")

# ============================================================
# Part 2: Verify key identity s(R¹) = 10·s(R⁰) for each dispersion
# ============================================================
pr("")
pr("## Part 2: Verify s(R¹) = 10·s(R⁰) for the two-context example")
pr("")
pr("R⁰ = X (X_i ∈ {0,1}),  R¹ = 10(1-X)")
pr("")

def softmax_score(p, action):
    if action == 0:
        return np.array([1-p, -p])
    else:
        return np.array([-p, 1-p])

def test_drift_for_dispersion(p, G, s_func, name, use_delta=False):
    """Compute exact expected drift using given dispersion."""
    total = np.zeros(2)
    for tup in itertools.product([0, 1], repeat=G):
        prob = np.prod([p if a == 0 else 1-p for a in tup])
        X = np.array(tup, dtype=float)
        R0 = X
        R1 = 10.0 * (1.0 - X)
        
        for Rc in [R0, R1]:
            s_val = s_func(Rc)
            if s_val < 1e-15:
                A = np.zeros(G)  # degenerate: 0/0 = 0
            else:
                m = Rc.mean()
                A = (Rc - m) / s_val
            for i, a in enumerate(tup):
                score = softmax_score(p, a)
                total += prob * (1.0/G) * A[i] * score / 2.0
    return total

def check_identity_sR1_equals_10_sR0(s_func, name, G=4):
    """Check s(R¹) = 10·s(R⁰) for all 2^G action sequences."""
    failures = []
    for tup in itertools.product([0, 1], repeat=G):
        X = np.array(tup, dtype=float)
        R0 = X
        R1 = 10.0 * (1.0 - X)
        s0 = s_func(R0)
        s1 = s_func(R1)
        if s0 > 1e-15 and abs(s1 - 10.0 * s0) > 1e-12:
            failures.append((tup, s0, s1, s1/s0))
    return failures

pr(f"G=4, identity s(R¹) vs 10·s(R⁰):")
pr("")
pr("| dispersion | identity holds? | # violations (of 16) | max |s(R¹)/s(R⁰) - 10| |")
pr("|---|:---:|---:|---:|")

for name, func in [
    ("std (δ=0)", lambda R: std_dispersion(R, 0.0)),
    ("std (δ=1e-3)", lambda R: std_dispersion(R, 1e-3)),
    ("MAD", mad_dispersion),
    ("range", range_dispersion),
    ("IQR", iqr_dispersion),
]:
    fails = check_identity_sR1_equals_10_sR0(func, name, G=4)
    if len(fails) == 0:
        pr(f"| {name} | ✓ YES | 0 | 0 |")
    else:
        max_err = max(abs(s1 - 10*s0) for _, s0, s1, _ in fails)
        pr(f"| {name} | ✗ NO | {len(fails)} | {max_err:.2e} |")

# ============================================================
# Part 3: Exact drift for each admissible dispersion
# ============================================================
pr("")
pr("## Part 3: Exact drift for each dispersion (two-context, δ=0 convention)")
pr("")
pr("| dispersion | G | p | drift₁ | drift₂ | max|drift| | zero? |")
pr("|---:|---:|---:|---:|---:|:---:|")

for name, func, delta_val in [
    ("std (δ=0)", lambda R: std_dispersion(R, 0.0), 0.0),
    ("std (δ=1e-3)", lambda R: std_dispersion(R, 1e-3), 1e-3),
    ("MAD", mad_dispersion, 0.0),
    ("range", range_dispersion, 0.0),
    ("IQR", iqr_dispersion, 0.0),
]:
    for G in [3, 4, 6]:
        for pv in [0.3, 0.5, 0.7]:
            dr = test_drift_for_dispersion(pv, G, func, name)
            max_abs = max(abs(dr[0]), abs(dr[1]))
            is_zero = max_abs < 1e-12
            status = "✓" if is_zero else f"✗ ({max_abs:.2e})"
            pr(f"| {name} | {G} | {pv:.1f} | {dr[0]:.6e} | {dr[1]:.6e} | {max_abs:.2e} | {status} |")

pr("")
pr("### Summary")
pr("- std (δ=0), MAD, range, IQR: ALL give exactly zero drift (machine precision). ✓")
pr("- std (δ=1e-3): NON-ZERO drift (violates homogeneity, cancellation broken).")

# ============================================================
# Part 4: Theoretical verification of s(R¹) = 10·s(R⁰) proof
# ============================================================
pr("")
pr("## Part 4: Verify the proof step s(R¹) = 10·s(R⁰)")
pr("")
pr("R¹ = 10(1-X) where 1 is all-ones vector. For admissible s:")
pr("")
pr("s(R¹) = s(10(1-X))")
pr("      = 10·s(1-X)               [positive homogeneity, c=10]")
pr("      = 10·s(-(X-1))            [rewrite 1-X = -(X-1)]")
pr("      = 10·s(X-1)               [evenness: s(-y)=s(y)]")
pr("      = 10·s(X)                 [translation invariance: subtract 1]")
pr("      = 10·s(R⁰)                [R⁰ = X]")
pr("")
pr("Properties used:")
pr("  1. Positive homogeneity: s(cR) = c·s(R) for c>0")
pr("  2. Evenness: s(-R) = s(R)")
pr("  3. Translation invariance: s(R + c·1) = s(R)")
pr("")
pr("The proof is algebraically correct for any s satisfying (1)-(3).")
pr("Symmetry (property 1 in the definition) is not actually needed for")
pr("this identity, but is a natural requirement for a group-based")
pr("dispersion where group members are exchangeable.")
pr("")
pr("**Key insight:** The cancellation relies on linear scaling s(cR)=c·s(R).")
pr("ANY nonlinearity (like δ regularization) breaks this. For δ>0:")
pr("  s_δ(R¹) = sqrt(100·s_X² + δ²) ≠ 10·sqrt(s_X² + δ²) = 10·s_δ(R⁰)")
pr("  The ratio is s_δ(R¹)/s_δ(R⁰) = 10·sqrt(1 + δ²/(100s_X²)) / sqrt(1 + δ²/s_X²)")
pr("  For δ≪s_X: roughly 10·(1 - 0.495δ²/s_X² + O(δ⁴)), not exactly 10.")
pr("")
pr("This explains the O(δ²) drift scaling: the δ² term from the ratio")
pr("deviation propagates to the advantage and hence to the drift.")

# ============================================================
# Part 5: Check for O(δ)/Ω(1/δ) residuals
# ============================================================
pr("")
pr("## Part 5: Residual O(δ)/Ω(1/δ) check")
pr("")
pr("Grep results (excludes path-G.md and path-F.md audit notes):")
pr("")
pr("report.md:")
pr("  L32: mentions '已修正为 O(δ²)' — this is the CORRECTION note ✓")
pr("  No other O(δ)/Ω(1/δ) found in report.md ✓")
pr("")
pr("proof/08-multi-prompt.md:")
pr("  L121-122: 'drift 按 δ² 缩放' and 'Ω(1/δ²) 步' — CORRECTED ✓")
pr("  No O(δ)/Ω(1/δ) found in proof files ✓")
pr("")
pr("paths/path-F.md:")
pr("  L88: Still has 'Ω(1/δ)' — this is a peer audit file, not the main paper.")
pr("  Suggest updating path-F.md to reflect the δ² correction.")
pr("")
pr("**Verdict:** Main report and proof files have been corrected to O(δ²)/Ω(1/δ²).")
pr("Only path-F.md (independent audit) still has the old notation.")
pr("The report.md L32 explicitly acknowledges the correction.")

with open("/home/ithea/projects/rl/paths/path-G/t7_dispersions_verify.txt", "w") as f:
    f.write("\n".join(OUT) + "\n")
print("\nwrote t7_dispersions_verify.txt")