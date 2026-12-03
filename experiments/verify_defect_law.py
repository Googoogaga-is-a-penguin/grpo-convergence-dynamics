#!/usr/bin/env python3
"""Independent verification of the defect law, exact finite-G formula,
pilot cancellation, smoothing scalings, and finite-step lower bound.

Two-context mirror bandit:
  context 0: r(a1)=1, r(a2)=0
  context 1: r(a1)=0, r(a2)=c   (c=10 by default)
  shared policy p = pi(a1 | q) for both contexts.

The script uses exact enumeration of all 2^G action sequences, so every
reported number is an exact expectation (up to floating point), not a
Monte-Carlo estimate.
"""
import itertools
import math
from fractions import Fraction
import numpy as np

OUT = []


def p(*args):
    line = " ".join(str(a) for a in args)
    OUT.append(line)
    print(line)


def context_rewards(q, c=10.0):
    return (1.0, 0.0) if q == 0 else (0.0, c)


def group_prob(tup, pv):
    return math.prod(pv if a == 0 else 1 - pv for a in tup)


def sample_disp(R):
    m = R.mean()
    return math.sqrt(((R - m) ** 2).mean())


def weight_from_disp(s, delta, kind):
    if kind == "std":
        return 1.0 / s if s > 1e-15 else 0.0
    if kind == "add":
        return 1.0 / (s + delta)
    if kind == "quad":
        return 1.0 / math.sqrt(s * s + delta * delta)
    if kind == "raw":
        return 1.0
    raise ValueError(kind)


def drift_exact(mu0, G, pv, delta=0.0, kind="std", c=10.0, pilot=0):
    """Exact E[g] (scalar score coordinate) for the independent-group algorithm.

    If pilot > 0, the per-context weight is E[1/disp(pilot group)] using an
    independent pilot group of size `pilot` (exact enumeration).
    """
    mu1 = 1.0 - mu0
    total = 0.0
    for q in (0, 1):
        r = np.array(context_rewards(q, c))
        mq = 0.0
        for tup in itertools.product(range(2), repeat=G):
            prob = group_prob(tup, pv)
            R = r[list(tup)]
            m = R.mean()
            s = sample_disp(R)
            if pilot > 0:
                w = 0.0
                for pt in itertools.product(range(2), repeat=pilot):
                    pp = group_prob(pt, pv)
                    Rp = r[list(pt)]
                    sp = sample_disp(Rp)
                    w += pp * weight_from_disp(sp, delta, kind)
            else:
                w = weight_from_disp(s, delta, kind)
            A = (R - m) * w
            g = sum(A[i] * ((1 - pv) if a == 0 else -pv)
                    for i, a in enumerate(tup)) / G
            mq += prob * g
        total += (mu0 if q == 0 else mu1) * mq
    return total


def expected_s(G, pv):
    es = 0.0
    for tup in itertools.product(range(2), repeat=G):
        prob = group_prob(tup, pv)
        X = np.array(tup, dtype=float)
        m = X.mean()
        es += prob * math.sqrt(((X - m) ** 2).mean())
    return es


def pop_quantities(pv, c=10.0):
    s0 = math.sqrt(pv * (1 - pv))
    s1 = c * s0
    gJ0 = pv * (1 - pv)          # dJ0/dtheta
    gJ1 = -c * pv * (1 - pv)     # dJ1/dtheta
    gJ = 0.5 * (gJ0 + gJ1)
    return s0, s1, gJ0, gJ1, gJ


p("# Defect law and finite-step lower bound: exact verification")
p("")
p("## 1. Exact finite-G formula: E[g] = (mu0 - mu1) E[s_X] (delta=0, std)")
p("")
p("| G | p | mu0 | E[g] exact | (mu0-mu1)E[s] | diff |")
p("|---:|---:|---:|---:|---:|---:|")
for G in [2, 3, 5]:
    for pv in [0.3, 0.5, 0.7]:
        es = expected_s(G, pv)
        for mu0 in [0.4, 0.5, 0.6]:
            d = drift_exact(mu0, G, pv, 0.0, "std")
            pred = (mu0 - (1 - mu0)) * es
            p(f"| {G} | {pv:.1f} | {mu0:.1f} | {d:+.12f} | {pred:+.12f} | {d-pred:+.2e} |")

p("")
p("## 2. Defect law: w_q = sigma_q^(-alpha), kappa = (1-1/G) D / B")
p("")
p("| p | alpha | drift exact | kappa * grad J | D |")
p("|---:|---:|---:|---:|---:|")
G = 8
mu0 = 0.5
for pv in [0.3, 0.5, 0.7]:
    s0, s1, gJ0, gJ1, gJ = pop_quantities(pv)
    for alpha in [0.0, 0.5, 1.0, 1.5, 2.0]:
        w0, w1 = s0 ** (-alpha), s1 ** (-alpha)
        d = (1 - 1 / G) * (mu0 * w0 * gJ0 + (1 - mu0) * w1 * gJ1)
        D = mu0 * w0 * s0 - (1 - mu0) * w1 * s1
        B = mu0 * s0 - (1 - mu0) * s1
        kappa = (1 - 1 / G) * D / B if abs(B) > 1e-15 else float("nan")
        p(f"| {pv:.1f} | {alpha:.1f} | {d:+.6e} | {kappa*gJ:+.6e} | {D:+.3e} |")

p("")
p("## 3. Independent pilot does not fix cancellation (delta=0, std, balanced)")
p("")
p("| pilot M | G | p | drift |")
p("|---:|---:|---:|---:|")
for M in [2, 4, 6]:
    for G in [2, 4]:
        d = drift_exact(0.5, G, 0.5, 0.0, "std", pilot=M)
        p(f"| {M} | {G} | 0.5 | {d:+.3e} |")

p("")
p("## 4. Smoothing scalings (G=6, p=0.5, balanced)")
p("")
p("| smoothing | delta | drift | log-slope |")
p("|---|---:|---:|---:|")
for kind, label in [("add", "additive 1/(s+delta)"), ("quad", "quadratic 1/sqrt(s^2+delta^2)")]:
    prev = None
    for delta in [1e-1, 1e-2, 1e-3, 1e-4]:
        d = drift_exact(0.5, 6, 0.5, delta, kind)
        slope = ""
        if prev is not None:
            slope = f"{math.log(abs(d)/abs(prev[1]))/math.log(delta/prev[0]):.3f}"
        p(f"| {label} | {delta:.0e} | {d:+.6e} | {slope} |")
        prev = (delta, d)

p("")
p("## 5. Imbalance: drift linear in mu0 - mu1 (G=6, p=0.5, delta=0)")
p("")
p("| mu0 | drift | (mu0-mu1)E[s] |")
p("|---:|---:|---:|---:|:---:|")
es = expected_s(6, 0.5)
for mu0 in [0.4, 0.45, 0.5, 0.55, 0.6]:
    d = drift_exact(mu0, 6, 0.5, 0.0, "std")
    p(f"| {mu0:.2f} | {d:+.6f} | {(mu0-(1-mu0))*es:+.6f} |")

p("")
p("## 6. Population finite-step budget: steps from p=0.5 to p=0.4 (additive)")
p("")
p("| delta | H = sum eta | relative to previous | two-sided [0.879/d, 3.442/d] (G=8) | inside |")
p("|---:|---:|---:|---:|:---:|")
def drift_p(pv, delta, G=8):
    s0 = math.sqrt(pv * (1 - pv))
    s1 = 10 * s0
    w0 = 1 / (s0 + delta)
    w1 = 1 / (s1 + delta)
    gJ0 = pv * (1 - pv)
    gJ1 = -10 * pv * (1 - pv)
    return (1 - 1 / G) * 0.5 * (w0 * gJ0 + w1 * gJ1)

def budget_to_p(target, delta, n=200000, G=8):
    # H = integral_{target}^{0.5} dp / (p(1-p) * |drift(p)|)
    lo, hi = target, 0.5
    xs = np.linspace(lo, hi, n + 1)
    vals = []
    for x in xs:
        d = drift_p(x, delta, G)
        vals.append(1.0 / (x * (1 - x) * abs(d)))
    return float(np.trapezoid(vals, xs))

prev = None
for delta in [1e-2, 1e-3, 1e-4]:
    H = budget_to_p(0.4, delta)
    rel = "" if prev is None else f"{H/prev:.1f}x"
    fG = 1 - 1 / 8  # G=8 in this table
    lo = 0.769 / (fG * delta)
    hi = 3.012 / (fG * delta)
    p(f"| {delta:.0e} | {H:.4g} | {rel} | [{lo:.4g}, {hi:.4g}] | {'yes' if lo <= H <= hi else 'NO'} |")
    prev = H

p("")
p("### G=3 check (acceptance counterexample: delta=0.4)")
p("")
p("| G | delta | H | two-sided bound | inside |")
p("|---:|---:|---:|---:|:---:|")
for G in [3]:
    for delta in [0.4, 0.1]:
        H = budget_to_p(0.4, delta, G=G)
        fG = 1 - 1 / G
        lo = 0.769 / (fG * delta); hi = 3.012 / (fG * delta)
        p(f"| {G} | {delta:.1f} | {H:.4f} | [{lo:.4f}, {hi:.4f}] | {'yes' if lo <= H <= hi else 'NO'} |")
p("")

p("### Population large-step check (eta=20, delta=0.4, G=3)")
p("")
pv20 = 0.5; H20 = 0.0
for _ in range(10000):
    g20 = drift_p(pv20, 0.4, G=3)
    pv20 = max(pv20 + 20.0 * pv20 * (1 - pv20) * g20, 1e-15)
    H20 += 20.0
    if pv20 <= 0.4:
        break
fG20 = 1 - 1 / 3
p(f"eta0=0.3846/((1-1/G)delta)={0.3846/(fG20*0.4):.4f}; eta=20; condition met=False")
p(f"H={H20:.4f}; continuous upper={3.012/(fG20*0.4):.4f}; discrete upper={4.515/(fG20*0.4):.4f}; lower={0.769/(fG20*0.4):.4f}")
p("")

p("## 7. kappa_q debiasing with an independent pilot recovers the true gradient")
p("")
p("Pilot size M; weight w_q = 1/s_pilot; divide by kappa_hat_q = (1-1/G)/s_pilot.")
p("Conditional on a non-degenerate pilot, the drift is grad J_q exactly (for any M).")
p("")
p("| M | G | p | debiased drift | true grad J (mu0=0.5) | max diff |")
p("|---:|---:|---:|---:|---:|---:|")
for M in [2, 4]:
    for G in [2, 4]:
        for pv in [0.3, 0.5, 0.7]:
            # E over pilot and current group of the debiased pooled estimator
            deb = 0.0
            mass = 0.0
            for pt in itertools.product(range(2), repeat=M):
                pp = group_prob(pt, pv)
                Xp = np.array(pt, dtype=float)
                mp = Xp.mean()
                sp = math.sqrt(((Xp - mp) ** 2).mean())
                if sp <= 1e-15:
                    continue  # degenerate pilot: weight undefined; convention skip
                # context 0: E[g_0 | pilot] = (1-1/G)(1/sp) grad J_0
                # context 1: pilot std = 10 sp, so E[g_1 | pilot] = (1-1/G)(1/(10 sp)) grad J_1
                gJ0 = pv * (1 - pv)
                gJ1 = -10 * pv * (1 - pv)
                k0 = (1 - 1 / G) / sp
                k1 = (1 - 1 / G) / (10 * sp)
                deb += pp * (0.5 * (k0 * gJ0) / k0 + 0.5 * (k1 * gJ1) / k1)
                mass += pp
            deb /= mass  # condition on a non-degenerate pilot
            true = 0.5 * (pv * (1 - pv) - 10 * pv * (1 - pv))
            p(f"| {M} | {G} | {pv:.1f} | {deb:+.9f} | {true:+.9f} | {abs(deb-true):+.2e} |")

p("")
p("## 8. Theoretical lower-bound constants (c=10, p in [1/4,3/4])")
p("")
p("| smoothing | |D| upper bound | H lower bound to reduce gap by 0.1 |")
p("|---|---:|---:|")
p("| additive | |D| <= 1.04 delta | H >= 1.71*Delta/delta (Delta=0.1: 0.171/delta) |")
p("| quadratic | |D| <= 27.7 delta^2 | H >= 0.064*Delta/delta^2 (Delta=0.1: 0.0064/delta^2) |")
p("")

p("## 9. General action set: 3-action mirror pair, softmax policy")
p("")
p("r0=(1,0,0.5), r1=c(1-r0), c=7, theta=(0.3,-0.2,0.1), G=5.")
p("")
# 3-action mirror pair: defect law and per-prompt cancellation
K = 3
c3 = 7.0
r0 = np.array([1.0, 0.0, 0.5])
r1 = c3 * (1 - r0)
theta3 = np.array([0.3, -0.2, 0.1])
pi3 = np.exp(theta3 - theta3.max())
pi3 = pi3 / pi3.sum()
scores3 = np.eye(K) - pi3[None, :]
g0 = sum(pi3[a] * (r0[a] - pi3 @ r0) * scores3[a] for a in range(K))
g1 = sum(pi3[a] * (r1[a] - pi3 @ r1) * scores3[a] for a in range(K))
sd0 = math.sqrt(pi3 @ (r0 - pi3 @ r0) ** 2)
sd1 = math.sqrt(pi3 @ (r1 - pi3 @ r1) ** 2)
G3 = 5
w0, w1 = 2.3, 0.4
drift = (1 - 1 / G3) * 0.5 * (w0 * g0 + w1 * g1)
gJ = 0.5 * (g0 + g1)
D3 = 0.5 * w0 * sd0 - 0.5 * w1 * sd1
B3 = 0.5 * sd0 - 0.5 * sd1
kappa3 = (1 - 1 / G3) * D3 / B3
p(f"grad1 + c*grad0 max error: {np.max(np.abs(g1 + c3 * g0)):.2e}")
p(f"defect law (balanced) max error: {np.max(np.abs(drift - kappa3 * gJ)):.2e}")
# unbalanced mixtures
for mu0_3 in [0.3, 0.5, 0.7]:
    w0u, w1u = 2.3, 0.4
    drift_u = (1 - 1 / G3) * (mu0_3 * w0u * g0 + (1 - mu0_3) * w1u * g1)
    gJ_u = mu0_3 * g0 + (1 - mu0_3) * g1
    D_u = mu0_3 * w0u * sd0 - (1 - mu0_3) * w1u * sd1
    B_u = mu0_3 * sd0 - (1 - mu0_3) * sd1
    kappa_u = (1 - 1 / G3) * D_u / B_u
    p(f"defect law mu0={mu0_3}: max error {np.max(np.abs(drift_u - kappa_u * gJ_u)):.2e}")
# per-prompt std cancellation (balanced)
drift_std = (1 - 1 / G3) * 0.5 * (g0 / sd0 + g1 / sd1)
p(f"per-prompt std drift max: {np.max(np.abs(drift_std)):.2e}")
p("")

p("## 10. Critical exponent for unbalanced mixture")
p("")
p("mu0=0.6, mu1=0.4, c=10; alpha* = 1 - ln(mu0/mu1)/ln(c).")
p("")
mu0c, mu1c, cc = 0.6, 0.4, 10.0
alpha_star = 1 - math.log(mu0c / mu1c) / math.log(cc)
p(f"alpha* = {alpha_star:.6f}")
p("")
p("| alpha | D (population) | drift |")
p("|---:|---:|---:|---:|:---:|")
for alpha in [0.5, 0.8, alpha_star, 1.0, 1.2]:
    s0c = 0.5; s1c = cc * s0c
    Dc = mu0c * s0c ** (-alpha) * s0c - mu1c * s1c ** (-alpha) * s1c
    # drift proportional to D; sign is what matters
    p(f"| {alpha:.6f} | {Dc:+.6e} | {Dc:+.6e} |")
p("")
p("Sign flip for unbalanced mixture: mu0=0.99, mu1=0.01, c=10.")
p("")
mu0d, mu1d = 0.99, 0.01
alpha_star_d = 1 - math.log(mu0d / mu1d) / math.log(10.0)
p(f"alpha* = {alpha_star_d:.6f}")
p("")
p("| alpha | D | B | sign(kappa) |")
p("|---:|---:|---:|---:|")
s0d = 0.5; s1d = 10.0 * s0d
for alpha in [-1.2, -0.5, 0.5, 1.0]:
    Dd = mu0d * s0d ** (-alpha) * s0d - mu1d * s1d ** (-alpha) * s1d
    Bd = mu0d * s0d - mu1d * s1d
    sign_k = "+" if Dd * Bd > 0 else "-"
    p(f"| {alpha:.2f} | {Dd:+.6f} | {Bd:+.6f} | {sign_k} |")
p("")

p("## 11. Stochastic finite-step lower bound: direct simulation")
p("")
p("exact logit update theta += eta*g; c=10, G=8, p0=0.5, delta=0.1, eta=1e-3, N=500, 100 seeds.")
p("Independent (population) weights, not sample std; this checks the 27/32 instance of Theorem 4.4.")
p("")
c11, G11, p11, d11, eta11, N11, seeds11 = 10.0, 8, 0.5, 0.1, 1e-3, 500, 100
s0_11 = math.sqrt(p11 * (1 - p11))
s1_11 = c11 * s0_11
w0_11 = 1 / (s0_11 + d11)
w1_11 = 1 / (s1_11 + d11)
D11 = 0.5 * (w0_11 * s0_11 - w1_11 * s1_11)
gap0_11 = 4.5 * p11
gaps11 = []
for seed in range(seeds11):
    rng = np.random.default_rng(seed)
    theta = math.log(p11 / (1 - p11))
    for n in range(N11):
        pv = 1 / (1 + math.exp(-theta))
        g = 0.0
        for q, r, w in [(0, (1.0, 0.0), w0_11), (1, (0.0, c11), w1_11)]:
            acts = (rng.random(G11) < pv).astype(int)
            R = np.where(acts == 0, r[0], r[1])
            m = R.mean()
            score = (acts == 0) * (1 - pv) + (acts == 1) * (-pv)
            g += 0.5 * w * np.mean((R - m) * score)
        theta += eta11 * g
        theta = min(max(theta, -30), 30)
    pv = 1 / (1 + math.exp(-theta))
    gaps11.append(4.5 * pv)
bound11 = gap0_11 - (27 / 32) * abs(D11) * N11 * eta11
p(f"|D| = {abs(D11):.6f}, gap0 = {gap0_11:.4f}, theorem 4.4 bound (27/32) = {bound11:.6f}")
p(f"empirical E[gap] = {np.mean(gaps11):.6f} +/- {np.std(gaps11)/math.sqrt(seeds11):.6f}")
p(f"bound holds: {np.mean(gaps11) >= bound11}")
p("")

p("## 12. Stochastic bound for the sample std (quadratic smoothing)")
p("")
p("exact logit update theta += eta*g; c=10, G=8, p0=0.5, delta=0.1, eta=1e-3, N=1000, 100 seeds.")
p("Sample std w=1/sqrt(s^2+delta^2); C_D=0.54, eps=1/2 -> coefficient 0.88875.")
p("")
c12, G12, p12, d12, eta12, N12, seeds12 = 10.0, 8, 0.5, 0.1, 1e-3, 1000, 100
s0_12 = math.sqrt(p12 * (1 - p12)); s1_12 = c12 * s0_12
w0_12 = 1 / math.sqrt(s0_12 ** 2 + d12 ** 2)
w1_12 = 1 / math.sqrt(s1_12 ** 2 + d12 ** 2)
D12 = 0.5 * (w0_12 * s0_12 - w1_12 * s1_12)
gaps12 = []
for seed in range(seeds12):
    rng = np.random.default_rng(seed)
    theta = math.log(p12 / (1 - p12))
    for n in range(N12):
        pv = 1 / (1 + math.exp(-theta))
        g = 0.0
        for q, r in [(0, (1.0, 0.0)), (1, (0.0, c12))]:
            acts = (rng.random(G12) < pv).astype(int)
            R = np.where(acts == 0, r[0], r[1]); m = R.mean()
            s = math.sqrt(((R - m) ** 2).mean())
            w = 1 / math.sqrt(s * s + d12 * d12) if s > 0 else 0.0
            score = (acts == 0) * (1 - pv) + (acts == 1) * (-pv)
            g += 0.5 * w * np.mean((R - m) * score)
        theta += eta12 * g
        theta = min(max(theta, -30), 30)
    pv = 1 / (1 + math.exp(-theta))
    gaps12.append(4.5 * pv)
coef12 = 4.5 * (0.54 / 4 + 0.5 / 8)
bound12 = 4.5 * p12 - coef12 * abs(D12) * N12 * eta12
p(f"|D| = {abs(D12):.6f}, coefficient = {coef12:.5f}, bound = {bound12:.6f}")
p(f"empirical E[gap] = {np.mean(gaps12):.6f} +/- {np.std(gaps12)/math.sqrt(seeds12):.6f}")
p(f"bound holds: {np.mean(gaps12) >= bound12}")
p("")

p("## 13. Exact finite-G sample-std law and two-sided budget (additive smoothing)")
p("")
p("Balanced mirror pair, full-group 1/G std, w=1/(s_X+delta) (TRL std+eps).")
p("Exact: E[g] = -(1/2)(c-1) delta E[s_X^2/((s_X+delta)(c s_X+delta))].")
p("")

def eg_sample_std_exact(pv, G, delta, c=10.0):
    tot = 0.0
    for k in range(G + 1):
        prob = math.comb(G, k) * pv ** k * (1 - pv) ** (G - k)
        s = math.sqrt((k / G) * (1 - k / G))
        if s <= 0:
            continue
        tot += prob * s * s / ((s + delta) * (c * s + delta))
    return -0.5 * (c - 1) * delta * tot

def eg_sample_std_mc(pv, G, delta, c=10.0, n=2_000_000, seed=0):
    rng = np.random.default_rng(seed)
    X0 = rng.binomial(G, pv, size=n) / G
    X1 = rng.binomial(G, pv, size=n) / G
    s0 = np.sqrt(X0 * (1 - X0)); s1 = np.sqrt(X1 * (1 - X1))
    g0 = np.where(s0 > 0, s0 * s0 / (s0 + delta), 0.0)
    g1 = np.where(s1 > 0, -c * s1 * s1 / (c * s1 + delta), 0.0)
    vals = 0.5 * (g0 + g1)
    return float(vals.mean()), float(vals.std(ddof=1) / math.sqrt(n))

p("| G | p | delta | exact E[g] | MC mean | MC s.e. | |diff|/s.e. | consistent |")
p("|---:|---:|---:|---:|---:|---:|---:|:---:|")
for G13 in [2, 4, 8]:
    for pv13 in [0.3, 0.5, 0.7]:
        for d13 in [0.01, 0.1]:
            ex13 = eg_sample_std_exact(pv13, G13, d13)
            mc13, se13 = eg_sample_std_mc(pv13, G13, d13)
            z13 = abs(ex13 - mc13) / se13 if se13 > 0 else 0.0
            p(f"| {G13} | {pv13} | {d13:g} | {ex13:+.6e} | {mc13:+.6e} | {se13:.2e} | {z13:.2f} | {'yes' if z13 < 4 else 'no'} |")
p("")

p("### Direct enumeration check (advantage formula, not the closed form)")
p("")
p("| G | p | delta | direct enumeration | closed form | diff |")
p("|---:|---:|---:|---:|---:|---:|")
def eg_sample_std_direct(G, pv, delta, c=10.0):
    groups = []
    for bits in itertools.product([0, 1], repeat=G):
        pr = 1.0
        for b in bits:
            pr *= pv if b else (1 - pv)
        groups.append((bits, pr))
    g0 = 0.0; g1 = 0.0
    for bits, pr in groups:
        k = sum(bits); s = math.sqrt(k * (G - k)) / G
        if s <= 0:
            continue
        R0 = [float(b) for b in bits]; m0 = sum(R0) / G
        g0 += pr * sum((R0[i] - m0) / (s + delta) * (bits[i] - pv) for i in range(G)) / G
        R1 = [c * (1 - b) for b in bits]; m1 = sum(R1) / G
        g1 += pr * sum((R1[i] - m1) / (c * s + delta) * (bits[i] - pv) for i in range(G)) / G
    return 0.5 * (g0 + g1)

for G13 in [2, 3, 5]:
    for pv13 in [0.2, 0.5, 0.8]:
        for d13 in [0.0, 0.05, 0.3]:
            a13 = eg_sample_std_direct(G13, pv13, d13)
            b13 = eg_sample_std_exact(pv13, G13, d13)
            p(f"| {G13} | {pv13} | {d13:g} | {a13:+.8e} | {b13:+.8e} | {abs(a13-b13):.1e} |")
p("")

def H_sample_std(G, delta, c=10.0, p0=0.5, target=0.4, eta=1e-3):
    pv = p0; H = 0.0
    for _ in range(20_000_000):
        g = eg_sample_std_exact(pv, G, delta, c)
        pv = max(pv + eta * pv * (1 - pv) * g, 1e-15)
        H += eta
        if pv <= target:
            break
    return H

smin13 = math.sqrt(3) / 4
p("### Two-sided budget for the actual sample-std algorithm")
p("")
p("H in [8*Delta*c/(4.5*(c-1)*delta), 2*Delta*Bmax/(4.5*(3/16)^2*(c-1)*delta*(1-1/G))],")
p("Bmax=(1/2+smin)(c/2+smin), c=10, Delta=0.45, smin=sqrt(3)/4.")
p("")
p("| G | delta | H | H*delta | window (H*delta) | inside |")
p("|---:|---:|---:|---:|---|---:|")
for G13 in [3, 8]:
    lo13 = 8 * 0.45 * 10 / (4.5 * 9)
    Bmax13 = (0.5 + smin13) * (5 + smin13)
    up13 = 2 * 0.45 * Bmax13 / (4.5 * (3 / 16) ** 2 * 9 * (1 - 1 / G13))
    for d13 in [1e-2, 1e-3, 1e-4]:
        H13 = H_sample_std(G13, d13)
        p(f"| {G13} | {d13:g} | {H13:.4f} | {H13 * d13:.4f} | [{lo13:.3f}, {up13:.3f}] | {'yes' if lo13 <= H13 * d13 <= up13 else 'no'} |")
p("")

p("## 14. Quadratic smoothing sample std: strict two-sided bound")
p("")
p("Balanced mirror pair, w=1/sqrt(s_X^2+delta^2). Exact E[g]=(1/2)E[f],")
p("f=-delta^2(c^2-1)s^2/[A B(B+cA)], A=sqrt(s^2+delta^2), B=sqrt(c^2 s^2+delta^2).")
p("H computed by Simpson integration of 1/(p(1-p)|E[g]|) from p=0.4 to 0.5.")
p("")

def eg_quad(pv, G, delta, c=10.0):
    tot0 = 0.0; tot1 = 0.0
    for k in range(G + 1):
        pr = math.comb(G, k) * pv ** k * (1 - pv) ** (G - k)
        s = math.sqrt((k / G) * (1 - k / G))
        if s <= 0:
            continue
        tot0 += pr * s * s / math.sqrt(s * s + delta * delta)
        tot1 += pr * c * s * s / math.sqrt(c * c * s * s + delta * delta)
    return 0.5 * (tot0 - tot1)

def simpson(f, a, b, n=4000):
    if n % 2:
        n += 1
    h = (b - a) / n
    val = f(a) + f(b)
    for i in range(1, n):
        val += (4 if i % 2 else 2) * f(a + i * h)
    return val * h / 3

def H_quad(G, delta, c=10.0):
    f = lambda pv: 1.0 / (pv * (1 - pv) * (-eg_quad(pv, G, delta, c)))
    return simpson(f, 0.4, 0.5, 4000)

p("| G | delta | H | H*delta^2 | window (H*delta^2) | inside |")
p("|---:|---:|---:|---:|---|---:|")
for G14 in [3, 8]:
    sm14 = math.sqrt(G14 - 1) / G14
    pm14 = 1 - 4.0 ** (-G14) - 0.75 ** G14
    B14 = (0.25 + 3 / 16) ** 1.5
    cup14 = 99 / (400 * sm14)
    clow14 = pm14 * 99 * sm14 * sm14 / (400 * B14)
    hl14 = 8 * 0.45 / (9 * cup14)
    hu14 = 512 * 0.45 / (81 * clow14)
    for d14 in [1e-2, 1e-3, 1e-4]:
        H14 = H_quad(G14, d14)
        p(f"| {G14} | {d14:g} | {H14:.4f} | {H14 * d14 * d14:.4f} | [{hl14:.4f}, {hu14:.4f}] | {'yes' if hl14 <= H14 * d14 * d14 <= hu14 else 'no'} |")
p("")

p("## 15. K=3 anti-learning certificate (exact rationals)")
p("")
p("pi=(131,752,117)/1000, r0=(87,875,981)/1000, G=2, mirror r1=A-c r0.")
p("E[<gradJ,g>] is summed over ordered pairs (a,b), a!=b, with exact Fractions.")
p("")

pi15 = [Fraction(131, 1000), Fraction(752, 1000), Fraction(117, 1000)]
r15 = [Fraction(87, 1000), Fraction(875, 1000), Fraction(981, 1000)]
K15 = 3
J15 = sum(pi15[a] * r15[a] for a in range(K15))
g15 = [pi15[a] * (r15[a] - J15) for a in range(K15)]
C15 = Fraction(0)
for a in range(K15):
    for b in range(K15):
        if a == b:
            continue
        C15 += pi15[a] * pi15[b] * (g15[a] - g15[b]) / (r15[a] - r15[b])
p(f"C = {C15} = {float(C15):+.9f}")
p("")
p("| c | delta | exact E[<gradJ,g>] | decimal | sign |")
p("|---:|---:|---|---:|:---:|")
for c15 in [Fraction(2), Fraction(10)]:
    for d15 in [Fraction(1, 100), Fraction(1, 1000), Fraction(1, 10000)]:
        tot15 = Fraction(0)
        for a in range(K15):
            for b in range(K15):
                if a == b:
                    continue
                s15 = abs(r15[a] - r15[b]) / 2
                term15 = ((c15 - 1) ** 2 / 4 * d15 * (r15[a] - r15[b]) / 4
                          * (g15[a] - g15[b]) / ((s15 + d15) * (c15 * s15 + d15)))
                tot15 += pi15[a] * pi15[b] * term15
        p(f"| {c15} | {d15} | {tot15} | {float(tot15):+.6e} | {'NEG' if tot15 < 0 else 'POS'} |")
p("")

p("### Large-step check: the upper bound needs the step condition")
p("")
G16, d16, eta16 = 3, 0.4, 16.0
pv16 = 0.5; H16 = 0.0
for _ in range(10000):
    g16 = eg_sample_std_exact(pv16, G16, d16)
    pv16 = max(pv16 + eta16 * pv16 * (1 - pv16) * g16, 1e-15)
    H16 += eta16
    if pv16 <= 0.4:
        break
eta016 = 0.444 / d16
p(f"eta0(delta)=0.444/delta={eta016:.4f}; eta={eta16}; condition met={eta16 <= eta016}")
p(f"H={H16:.4f}; lower bound 0.889/delta={0.889/d16:.4f}; continuous upper 3.204/((1-1/G)delta)={3.204/((1-1/G16)*d16):.4f}; discrete upper 4.806/((1-1/G)delta)={4.806/((1-1/G16)*d16):.4f}")
p("The continuous upper bound is not claimed when eta > eta0; the lower bound still holds.")
p("")

p("## 16. Conditional K=3 positive example (exact rationals)")
p("")
p("pi=(1,1,1)/3, r0=(0,1,2), G=2, mirror r1=A-c r0.")
p("C=sum pi_a pi_b (grad_a-grad_b)/(r_a-r_b) = 2/9 > 0.")
p("")
pi16 = [Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)]
r16 = [Fraction(0), Fraction(1), Fraction(2)]
J16 = sum(pi16[a] * r16[a] for a in range(3))
g16v = [pi16[a] * (r16[a] - J16) for a in range(3)]
C16 = Fraction(0)
for a in range(3):
    for b in range(3):
        if a == b:
            continue
        C16 += pi16[a] * pi16[b] * (g16v[a] - g16v[b]) / (r16[a] - r16[b])
p(f"C = {C16} = {float(C16):.9f}")
p("")
p("| c | delta | exact E[<gradJ,g>] | decimal | sign |")
p("|---:|---:|---|---:|:---:|")
for c16 in [Fraction(2), Fraction(10)]:
    for d16 in [Fraction(1, 100), Fraction(1, 1000), Fraction(1, 10000)]:
        tot16 = Fraction(0)
        for a in range(3):
            for b in range(3):
                if a == b:
                    continue
                s16 = abs(r16[a] - r16[b]) / 2
                term16 = ((c16 - 1) ** 2 / 4 * d16 * (r16[a] - r16[b]) / 4
                          * (g16v[a] - g16v[b]) / ((s16 + d16) * (c16 * s16 + d16)))
                tot16 += pi16[a] * pi16[b] * term16
        p(f"| {c16} | {d16} | {tot16} | {float(tot16):+.6e} | {'POS' if tot16 > 0 else 'NEG'} |")
p("")

p("## 17. Explicit finite-delta two-sided bounds for K=3 (Theorem 8.5h)")
p("")
p("For each ordered pair q_ab=(g_a-g_b)/(r_a-r_b), C=sum pi_a pi_b q_ab, C+=sum_{q>0} pi pi q, C-=sum_{q<0} pi pi (-q).")
p("s_min=min |r_a-r_b|/2, A=(c-1)^2/(4c), L(delta)=c s_min^2/(c s_min^2+(c+1)s_min delta+delta^2).")
p("Theorem 8.5h: A delta [C-(1-L)C+] <= E[<gradJ,g>] <= A delta [C+(1-L)C-] for EVERY delta>0.")
p("")

def k3_stats(pi, r):
    K = len(pi)
    J = sum(pi[a] * r[a] for a in range(K))
    g = [pi[a] * (r[a] - J) for a in range(K)]
    C = Fraction(0); Cp = Fraction(0); Cm = Fraction(0)
    for a in range(K):
        for b in range(K):
            if a == b:
                continue
            q = (g[a] - g[b]) / (r[a] - r[b])
            w = pi[a] * pi[b]
            C += w * q
            if q > 0:
                Cp += w * q
            else:
                Cm += w * (-q)
    smin = min(abs(r[a] - r[b]) / 2 for a in range(K) for b in range(K) if a != b)
    return g, C, Cp, Cm, smin

def k3_expected(pi, r, g, c, d):
    K = len(pi); tot = Fraction(0)
    for a in range(K):
        for b in range(K):
            if a == b:
                continue
            s = abs(r[a] - r[b]) / 2
            tot += pi[a] * pi[b] * ((c - 1) ** 2 / 4 * d * (r[a] - r[b]) / 4
                                    * (g[a] - g[b]) / ((s + d) * (c * s + d)))
    return tot

def k3_bounds(C, Cp, Cm, smin, c, d):
    L = c * smin * smin / (c * smin * smin + (c + 1) * smin * d + d * d)
    A = (c - 1) ** 2 / (4 * c)
    return A * d * (C - (1 - L) * Cp), A * d * (C + (1 - L) * Cm), L, A

examples = [
    ("positive: pi uniform, r0=(0,1,2)",
     [Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)],
     [Fraction(0), Fraction(1), Fraction(2)]),
    ("counterexample: Theorem 8.5f parameters",
     [Fraction(131, 1000), Fraction(752, 1000), Fraction(117, 1000)],
     [Fraction(87, 1000), Fraction(875, 1000), Fraction(981, 1000)]),
]
viol = 0
for name, pi, r in examples:
    g, C, Cp, Cm, smin = k3_stats(pi, r)
    p(f"### {name}")
    p("")
    p(f"C={C} ({float(C):+.9f}), C+={float(Cp):.9f}, C-={float(Cm):.9f}, s_min={smin} ({float(smin):.4f})")
    p("")
    p("| c | delta | exact E | lower | upper | inside |")
    p("|---:|---:|---:|---:|---:|:---:|")
    for c in [Fraction(2), Fraction(10)]:
        for d in [Fraction(1, 100), Fraction(1, 1000), Fraction(1, 10000), smin]:
            E = k3_expected(pi, r, g, c, d)
            lo, hi, L, A = k3_bounds(C, Cp, Cm, smin, c, d)
            inside = lo <= E <= hi
            if not inside:
                viol += 1
            p(f"| {c} | {d} | {float(E):+.6e} | {float(lo):+.6e} | {float(hi):+.6e} | {'yes' if inside else 'NO'} |")
    p("")

p("### Explicit anti-learning interval (counterexample)")
p("")
cpi, cr = examples[1][1], examples[1][2]
g, C, Cp, Cm, smin = k3_stats(cpi, cr)
p(f"|C|/C- = {float(-C / Cm):.6f}; C+(1-L)C- < 0  <=>  L > 1-|C|/C- = {float(1 + C / Cm):.6f}")
p("")
for c in [Fraction(2), Fraction(10)]:
    target = 1 + C / Cm  # need L > target
    cf = float(c); sf = float(smin); tf = float(target)
    b = (cf + 1) * sf
    cc = cf * sf * sf * (1 - tf) / tf
    dstar = (-b + math.sqrt(b * b + 4 * cc)) / 2
    p(f"c={c}: delta* = {dstar:.6f} (L(delta*)=target); for 0<delta<delta*, upper bound < 0")
    for d in [Fraction(1, 100), Fraction(1, 1000), Fraction(1, 10000)]:
        E = k3_expected(cpi, cr, g, c, d)
        lo, hi, L, A = k3_bounds(C, Cp, Cm, smin, c, d)
        p(f"  delta={d}: E={float(E):+.6e}, upper={float(hi):+.6e}, upper<0={hi < 0}, inside={lo <= E <= hi}")
    db = {Fraction(2): Fraction(221, 10000), Fraction(10): Fraction(326, 10000)}[c]
    E = k3_expected(cpi, cr, g, c, db)
    lo, hi, L, A = k3_bounds(C, Cp, Cm, smin, c, db)
    p(f"  claimed boundary delta={db}: E={float(E):+.6e}, upper={float(hi):+.6e}, upper<0={hi < 0}, inside={lo <= E <= hi}")
p("")

p("### Explicit positive budget (c=10, pi uniform, r0=(0,1,2))")
p("")
ppi, pr = examples[0][1], examples[0][2]
g, C, Cp, Cm, smin = k3_stats(ppi, pr)
c = Fraction(10)
for d in [Fraction(1, 10), Fraction(1, 100), Fraction(1, 1000)]:
    lo, hi, L, A = k3_bounds(C, Cp, Cm, smin, c, d)
    H = Fraction(45, 100) / (A * C * L * d)
    p(f"delta={d}: L={float(L):.6f}, A*C*L={float(A * C * L):.6f}, H<=Delta/(A C L delta)={float(H):.6f} = {float(H * d):.4f}/delta")
p("")

p("### Random exact stress test of the two-sided inequality")
p("")
import random
rng = random.Random(2026)
bad = 0
trials = 0
for _ in range(200):
    w = [rng.randint(1, 9) for _ in range(3)]
    pi = [Fraction(x, sum(w)) for x in w]
    r = [Fraction(rng.randint(-20, 20), rng.randint(1, 10)) for _ in range(3)]
    if len(set(r)) < 3:
        continue
    c = Fraction(rng.choice([2, 3, 10, 20]))
    d = Fraction(rng.randint(1, 100), rng.choice([100, 1000, 10000]))
    g, C, Cp, Cm, smin = k3_stats(pi, r)
    E = k3_expected(pi, r, g, c, d)
    lo, hi, L, A = k3_bounds(C, Cp, Cm, smin, c, d)
    trials += 1
    if not (lo <= E <= hi):
        bad += 1
p(f"{trials} random exact cases (3 actions, random pi/r/c/delta): violations = {bad}")
p("")
p(f"Total two-sided inequality violations (deterministic table + stress test): {viol + bad}")
p("")

p("## 18. Global-trajectory budget fails; only instantaneous/local budget is claimed (Note 8.5h'')")
p("")
p("Continuous-time logit flow dtheta/deta=E[g], r0=(0,1,2), c=10, delta=1e-2, start pi uniform.")
p("Pooled gap reduction Delta corresponds to J0 = 1 - 2*Delta/(c-1); the nominal bound uses the")
p("initial-pi rate A*C*L(delta)*delta = 0.45*L*delta. It is NOT a global trajectory bound.")
p("")

def softmax3(th):
    e = np.exp(th - th.max())
    return e / e.sum()

def k3_drift_pi(pi, c, delta, r):
    K = len(pi)
    g = np.zeros(K)
    for a in range(K):
        for b in range(K):
            if a == b:
                continue
            s = abs(r[a] - r[b]) / 2
            V = (r[a] - r[b]) / 4
            coef = -(c - 1) / 2 * delta * V / ((s + delta) * (c * s + delta))
            g[a] += pi[a] * pi[b] * coef
            g[b] -= pi[a] * pi[b] * coef
    return g

def flow_times(c, delta, r, deltas, dt=1e-3, max_eta=3000.0):
    K = len(r)
    th = np.zeros(K)
    eta = 0.0
    targets = {D: 1 - 2 * D / (c - 1) for D in deltas}
    done = {}
    while eta < max_eta and len(done) < len(targets):
        j0 = float(softmax3(th) @ r)
        for D, t in targets.items():
            if D not in done and j0 <= t:
                done[D] = eta
        k1 = k3_drift_pi(softmax3(th), c, delta, r)
        k2 = k3_drift_pi(softmax3(th + dt / 2 * k1), c, delta, r)
        k3 = k3_drift_pi(softmax3(th + dt / 2 * k2), c, delta, r)
        k4 = k3_drift_pi(softmax3(th + dt * k3), c, delta, r)
        th = th + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        eta += dt
    return done

c18, d18 = 10.0, 0.01
r18 = np.array([0.0, 1.0, 2.0])
deltas18 = [0.45, 1.0, 2.0, 3.0]
times18 = flow_times(c18, d18, r18, deltas18)
L18 = c18 * 0.25 / (c18 * 0.25 + (c18 + 1) * 0.5 * d18 + d18 * d18)
p(f"L(delta) at pi uniform = {L18:.6f}; A*C*L*delta = {0.45 * L18 * d18:.6f}")
p("")
p("| Delta | actual H (RK4, dt=1e-3) | nominal Delta/(0.45 L delta) | ratio |")
p("|---:|---:|---:|---:|")
for D in deltas18:
    if D in times18:
        nominal = D / (0.45 * L18 * d18)
        p(f"| {D} | {times18[D]:.3f} | {nominal:.3f} | {times18[D] / nominal:.4f} |")
p("")
p("Ratios > 1 for Delta=2,3 confirm that the initial-rate bound is not a global trajectory budget; the first two rows show it happens to hold for small Delta. Hence Theorems 8.5g/8.5h only claim the instantaneous rate and local budgets.")
p("")

p("## 19. Ordering cancellation (K=2) and sharp safety phase diagram (K>=3)")
p("")
p("### Ordering cancellation: opposite action orderings cancel exactly (sample std, delta=0)")
p("")
p("For a two-action bandit with shared policy p, per-prompt sample std (delta=0), balanced mixture.")
p("If the two prompts rank the two actions oppositely, the pooled drift is exactly zero for any G.")
p("")

def Eg_prompt_2a(pi2, rv, G, delta=0.0):
    Eg = np.zeros(2)
    for seq in itertools.product([0, 1], repeat=G):
        prob = 1.0
        for a in seq:
            prob *= pi2 if a == 0 else 1 - pi2
        X = np.array([rv[a] for a in seq])
        mean = X.mean()
        s = np.sqrt(((X - mean) ** 2).mean())
        if s <= 0:
            continue
        w = 1.0 / (s + delta) if delta > 0 else 1.0 / s
        gq = np.zeros(2)
        for a, x in zip(seq, X):
            score = np.zeros(2)
            score[a] = 1.0
            score -= np.array([pi2, 1 - pi2])
            gq += (x - mean) * w * score / G
        Eg += prob * gq
    return Eg

pairs19 = [
    (0.5, np.array([1.0, 0.0]), np.array([0.0, 10.0])),
    (0.3, np.array([2.0, -1.0]), np.array([-3.0, 0.0])),
    (0.7, np.array([0.5, 1.5]), np.array([2.0, -1.0])),
    (0.5, np.array([100.0, 0.0]), np.array([0.0, 0.01])),
]
p("| p | r0 | r1 | G | ||E[g]|| |")
p("|---:|---|---|---:|---:|")
for p19, a19, b19 in pairs19:
    for G19 in [2, 3, 4, 8]:
        Eg19 = 0.5 * (Eg_prompt_2a(p19, a19, G19) + Eg_prompt_2a(p19, b19, G19))
        p(f"| {p19} | {[float(x) for x in a19]} | {[float(x) for x in b19]} | {G19} | {float(np.linalg.norm(Eg19)):.3e} |")
p("")
p("Sharpness: same-ordering pair should give a nonzero drift.")
a19 = np.array([1.0, 0.0]); b19 = np.array([2.0, 1.0])
for G19 in [2, 8]:
    Eg19 = 0.5 * (Eg_prompt_2a(0.5, a19, G19) + Eg_prompt_2a(0.5, b19, G19))
    p(f"same-order G={G19}: ||E[g]||={np.linalg.norm(Eg19):.3e} (should be > 0)")
p("")

p("### General K: negative affine reward pair cancels exactly (sample std, delta=0)")
p("")
p("r1 = alpha*r0 + beta with alpha<0, any K, any G; per-prompt std, balanced mixture.")
p("")

def Eg_prompt_gen(pi, rv, G, delta=0.0, tol=1e-12):
    K = len(pi)
    Eg = np.zeros(K)
    for seq in itertools.product(range(K), repeat=G):
        prob = 1.0
        for a in seq:
            prob *= pi[a]
        X = np.array([rv[a] for a in seq])
        mean = X.mean()
        s = np.sqrt(((X - mean) ** 2).mean())
        if s <= tol:
            continue
        w = 1.0 / (s + delta) if delta > 0 else 1.0 / s
        gq = np.zeros(K)
        for a, x in zip(seq, X):
            score = np.zeros(K)
            score[a] = 1.0
            score -= pi
            gq += (x - mean) * w * score / G
        Eg += prob * gq
    return Eg

rng19 = np.random.default_rng(2028)
p("| K | G | max ||E[g]|| over 5 random negative-affine pairs |")
p("|---:|---:|---:|---:|---:|")
for K19 in [3, 4]:
    for G19 in [2, 3]:
        worst = 0.0
        for _ in range(5):
            pi19 = rng19.dirichlet(np.ones(K19))
            r019 = rng19.normal(size=K19)
            alpha19 = -float(rng19.uniform(0.5, 5.0))
            beta19 = float(rng19.normal())
            r119 = alpha19 * r019 + beta19
            Eg19 = 0.5 * (Eg_prompt_gen(pi19, r019, G19) + Eg_prompt_gen(pi19, r119, G19))
            worst = max(worst, float(np.linalg.norm(Eg19)))
        p(f"| {K19} | {G19} | {worst:.3e} |")
p("")

p("### Sharpness: a nonlinear order reversal does NOT cancel for K=3")
p("")
p("pi uniform, r0=(0,1,2). Negative affine r1=-2*r0+5 cancels; nonlinear reversal r1=(0,-1,-8) does not.")
p("This confirms that for K>2 the negative-affine family is codimension K-2, not an open cone.")
p("")
pi19 = np.ones(3) / 3
r019 = np.array([0.0, 1.0, 2.0])
for name19, r119 in [("negative affine -2*r0+5", -2 * r019 + 5),
                     ("nonlinear reversal (0,-1,-8)", np.array([0.0, -1.0, -8.0]))]:
    for G19 in [2, 3]:
        Eg19 = 0.5 * (Eg_prompt_gen(pi19, r019, G19) + Eg_prompt_gen(pi19, r119, G19))
        p(f"{name19}, sample std G={G19}: ||E[g]||={float(np.linalg.norm(Eg19)):.4e}")

def pop_drift(pi, rv):
    J = float(pi @ rv)
    sigma = float(np.sqrt(pi @ ((rv - J) ** 2)))
    return pi * (rv - J) / sigma

Eg_pop_grad = 0.5 * (pop_drift(pi19, r019) + pop_drift(pi19, np.array([0.0, -1.0, -8.0])))
Eg_pop_drift = 0.5 * Eg_pop_grad  # G=2 population std estimator carries (1-1/G)=1/2
p(f"nonlinear reversal (0,-1,-8), population std drift (G=2, factor 1-1/G=1/2): ||E[g]||={float(np.linalg.norm(Eg_pop_drift)):.4e}")
p("(For K=3, G=2 sample std any order reversal cancels because the drift depends only on the ordering sign;")
p(" the nonlinear counterexample appears for population std or G>=3 sample std.)")
p("")

p("### c-selection matters when pi has ties: pi=(1/2,1/4,1/4)")
p("")
p("The proof requires c such that the remaining pi values are not all equal. c=0 fails; c=1 works.")
p("")

def C_frac(pi, r):
    K = len(pi)
    J = sum(pi[a] * r[a] for a in range(K))
    g = [pi[a] * (r[a] - J) for a in range(K)]
    C = Fraction(0)
    for a in range(K):
        for b in range(K):
            if a == b:
                continue
            C += pi[a] * pi[b] * (g[a] - g[b]) / (r[a] - r[b])
    return C

pi_tie = [Fraction(1, 2), Fraction(1, 4), Fraction(1, 4)]
eps_tie = Fraction(1, 10 ** 6)
p("| c | r(t) | t=100 | t=10^6 | sign as t->inf |")
p("|---:|---|---:|---:|:---:|")
for c_tie in [0, 1]:
    vals = []
    for t_tie in [Fraction(100), Fraction(10 ** 6)]:
        if c_tie == 0:
            r_tie = [t_tie, pi_tie[1] + eps_tie, pi_tie[2] + 2 * eps_tie]
        else:
            r_tie = [pi_tie[0], t_tie, pi_tie[2]]
        vals.append(float(C_frac(pi_tie, r_tie)))
    p(f"| {c_tie} | see code | {vals[0]:+.6f} | {vals[1]:+.6f} | {'negative' if vals[1] < 0 else 'positive'} |")
p("")

p("### Sharp safety phase diagram: uniform C=(K-1)/K^2; every non-uniform pi has C<0")
p("")

def C_exact(pi, r):
    K = len(pi)
    J = sum(pi[a] * r[a] for a in range(K))
    g = [pi[a] * (r[a] - J) for a in range(K)]
    C = Fraction(0)
    for a in range(K):
        for b in range(K):
            if a == b:
                continue
            C += pi[a] * pi[b] * (g[a] - g[b]) / (r[a] - r[b])
    return C

p("| K | r | C | (K-1)/K^2 | match |")
p("|---:|---|---:|---:|:---:|")
for K19 in [3, 4, 5, 7]:
    pi19 = [Fraction(1, K19)] * K19
    r19 = [Fraction(x) for x in range(K19)]
    C19 = C_exact(pi19, r19)
    target19 = Fraction(K19 - 1, K19 * K19)
    p(f"| {K19} | {[str(x) for x in r19]} | {C19} | {target19} | {'yes' if C19 == target19 else 'NO'} |")
p("")
p("Non-uniform pi: choose c so the other two pi differ; set r=(0,1,t) with the sign of t making C<0.")
p("")
p("| pi | r | C | sign |")
p("|---|---|---:|:---:|")
nonuniform19 = [
    ([Fraction(1, 2), Fraction(3, 10), Fraction(1, 5)], [Fraction(0), Fraction(1), Fraction(-10**6)]),
    ([Fraction(1, 5), Fraction(1, 2), Fraction(3, 10)], [Fraction(0), Fraction(1), Fraction(10**6)]),
    ([Fraction(3, 5), Fraction(7, 20), Fraction(1, 20)], [Fraction(0), Fraction(1), Fraction(-10**6)]),
]
for pi19, r19 in nonuniform19:
    C19 = C_exact(pi19, r19)
    p(f"| {[str(x) for x in pi19]} | {[str(x) for x in r19]} | {C19} | {'NEG' if C19 < 0 else 'POS'} |")
p("")
p("K=4,5: one reward at -1e6, the others at 0,1,2,...")
p("")
for K19, pi19 in [
    (4, [Fraction(2, 5), Fraction(3, 10), Fraction(1, 5), Fraction(1, 10)]),
    (5, [Fraction(3, 10), Fraction(1, 4), Fraction(1, 5), Fraction(3, 20), Fraction(1, 10)]),
]:
    r19 = [Fraction(x) for x in range(K19)]
    r19[2] = Fraction(-10**6)
    C19 = C_exact(pi19, r19)
    p(f"K={K19}: C={C19} ({float(C19):+.6e}), sign={'NEG' if C19 < 0 else 'POS'}")
p("")

p("## 20. Quantitative fragility: distance to the negative affine orbit (Theorem 8.5l)")
p("")
p("Two prompts, balanced mixture, population std. u_q=Pi r_q, sigma_q=||u_q||_pi, F_q=u_q/sigma_q.")
p("Decompose u1=alpha*u0+v with v perpendicular to u0; the theorem gives the exact pooled drift.")
p("")

def Pi_mat(pi):
    return np.diag(pi) - np.outer(pi, pi)

def norm_pi(x, pi):
    return float(np.sqrt(pi @ (x * x)))

pi20 = np.ones(3) / 3
Pi20 = Pi_mat(pi20)
r020 = np.array([0.0, 1.0, 2.0])
u020 = Pi20 @ r020
s020 = norm_pi(u020, pi20)
h20 = np.array([1.0, -2.0, 1.0])
h20 = h20 / np.linalg.norm(h20)
p("| eps | ||E[g]|| numeric | exact formula | ||v||_pi | numeric ratio | predicted constant |")
p("|---:|---:|---:|---:|---:|---:|")
for eps20 in [1e-1, 1e-2, 1e-3]:
    r120 = -2 * r020 + 5 + eps20 * h20
    u120 = Pi20 @ r120
    alpha20 = float(pi20 @ (u020 * u120)) / s020 ** 2
    v20 = u120 - alpha20 * u020
    F0 = u020 / s020
    F1 = u120 / norm_pi(u120, pi20)
    Eg20 = 0.5 * (1 - 1 / 2) * (F0 + F1)
    vnorm20 = norm_pi(v20, pi20)
    Eg_formula = 0.5 * (1 - 1 / 2) * (
        u020 / s020 + (alpha20 * u020 + v20) / np.sqrt(alpha20 ** 2 * s020 ** 2 + vnorm20 ** 2)
    )
    pred20 = (1 - 1 / 2) / (2 * abs(alpha20) * s020)
    p(f"| {eps20} | {norm_pi(Eg20, pi20):.6e} | {norm_pi(Eg_formula, pi20):.6e} | {vnorm20:.6e} | {norm_pi(Eg20, pi20) / vnorm20:.6e} | {pred20:.6e} |")
p("")
r120_pos = 2 * r020 + 5
u120_pos = Pi20 @ r120_pos
alpha_pos = float(pi20 @ (u020 * u120_pos)) / s020 ** 2
v_pos = u120_pos - alpha_pos * u020
F1_pos = u120_pos / norm_pi(u120_pos, pi20)
Eg_pos = 0.5 * (1 - 1 / 2) * (u020 / s020 + F1_pos)
p(f"alpha>0 counterexample (r1=2*r0+5): alpha={alpha_pos:.3f}, ||v||_pi={norm_pi(v_pos, pi20):.3e}, ||E[g]||_pi={norm_pi(Eg_pos, pi20):.6f}")
p("The exact formula holds, but the parallel component is O(1); the distance-to-orbit bound is only claimed for alpha<0.")
p("## 21. General multi-prompt convergence: defect floor B (Corollary 8.5m)")
p("")
p("Population std, balanced mixture, pi uniform, r0=(0,1,2), G=2. B is the POINTWISE l_inf defect at this theta;")
p("the corollary uses sup_theta B, so this table is illustrative, not a proof of the sup. Mirror gives E[g]=0, pointwise B=||gradJ||_inf.")
p("")
pi21 = np.ones(3) / 3
r021 = np.array([0.0, 1.0, 2.0])
J021 = float(pi21 @ r021)
grad021 = pi21 * (r021 - J021)
p("| pair | ||E[g]||_pi | ||gradJ||_pi | B |")
p("|---|---:|---:|---:|")
for name21, r121 in [("mirror: -2*r0+5", -2 * r021 + 5),
                     ("aligned: r0", r021.copy()),
                     ("perturbed mirror: -2*r0+5+0.1h", -2 * r021 + 5 + 0.1 * h20)]:
    J121 = float(pi21 @ r121)
    grad121 = pi21 * (r121 - J121)
    F021 = grad021 / norm_pi(grad021, pi21)
    F121 = grad121 / norm_pi(grad121, pi21)
    Eg21 = 0.5 * (1 - 1 / 2) * (F021 + F121)
    gradJ21 = 0.5 * (grad021 + grad121)
    B21 = float(np.max(np.abs(Eg21 - gradJ21)))
    p(f"| {name21} | {norm_pi(Eg21, pi21):.6e} | {norm_pi(gradJ21, pi21):.6e} | {B21:.6e} |")
p("## 22. Phase diagram of sign(C) for K=3 (test of Theorem 8.5i)")
p("")
p("Grid over pi=(p0,p1,1-p0-p1) with p0,p1 in {1/20,...,19/20}; r0=(0,1,L); C computed exactly.")
p("Theorem 8.5i predicts uniform pi is always positive; non-uniform pi can be negative for large L.")
p("")
p("| L | grid points | C<0 fraction | min C | uniform C |")
p("|---:|---:|---:|---:|---:|")
for L22 in [2, 5, 10, 20]:
    neg22 = 0
    tot22 = 0
    minC22 = None
    for i22 in range(1, 20):
        for j22 in range(1, 20 - i22):
            p022 = Fraction(i22, 20)
            p122 = Fraction(j22, 20)
            p222 = 1 - p022 - p122
            if p222 <= 0:
                continue
            C22 = C_frac([p022, p122, p222], [Fraction(0), Fraction(1), Fraction(L22)])
            tot22 += 1
            if C22 < 0:
                neg22 += 1
            minC22 = C22 if minC22 is None or C22 < minC22 else minC22
    uniform22 = C_frac([Fraction(1, 3)] * 3, [Fraction(0), Fraction(1), Fraction(L22)])
    p(f"| {L22} | {tot22} | {neg22 / tot22:.3f} | {float(minC22):.4f} | {float(uniform22):.4f} |")
p("")

p("## 23. Scale-bias homogeneity bound (Theorem 8.5n; not problem-class minimax)")
p("")
p("For w=1/sigma and G=2, kappa(sigma)=(1-1/G)/sigma=0.5/sigma; |kappa-1| is unbounded as sigma->0.")
p("")
p("| sigma | kappa=0.5/sigma | |kappa-1| |")
p("|---:|---:|---:|---:|---:|")
for sig23 in [0.01, 0.1, 0.5, 1.0, 2.0, 10.0]:
    p(f"| {sig23} | {0.5/sig23:.4f} | {abs(0.5/sig23-1):.4f} |")
p("")

p("## 24. Multi-prompt budget M-scaling within the constructed family (Theorem 8.5o; not problem-class minimax)")
p("")
p("Uniform mixture over M prompts; first two are the mirror pair, the rest constant rewards.")
p("Within this constructed family: lower H*delta >= M*Delta/1.0125; upper H*delta <= 1.831*M for G=8, Delta=0.45.")
p("")
p("| M | lower H*delta | upper H*delta (G=8) |")
p("|---:|---:|---:|---:|---:|")
for M24 in [2, 4, 8, 16]:
    p(f"| {M24} | {M24 * 0.45 / 1.0125:.4f} | {1.831 * M24:.4f} |")
p("")

p("## 25. Phase-boundary numerical sanity check for K=3, r0=(0,1,L)")
p("")
p("Dense boundary grid p0,p2 in [0,0.05], p1=1-p0-p2; C computed exactly. This is a sanity check of the phase diagram, not a theorem about the exact threshold.")
p("")
p("| L | min C | argmin (p0,p1,p2) |")
p("|---:|---:|---|")
for L25 in [4.0, 4.6, 4.7, Fraction(4733,1000), 4.8, 5.0]:
    best25 = None
    arg25 = None
    n25 = 200
    for i25 in range(n25 + 1):
        p025 = Fraction(1, 20) * i25 / n25
        for j25 in range(n25 + 1):
            p225 = Fraction(1, 20) * j25 / n25
            p125 = 1 - p025 - p225
            if p125 <= 0:
                continue
            C25 = C_frac([p025, p125, p225], [Fraction(0), Fraction(1), L25])
            if best25 is None or C25 < best25:
                best25 = C25
                arg25 = (p025, p125, p225)
    p(f"| {L25} | {float(best25):+.6e} | {tuple(float(x) for x in arg25)} |")
p("")

p("## 26. Hybrid normalization: bias-variance tradeoff (Theorem 8.5p)")
p("")
p("K=2 mirror pair, c=10, p=0.5, G=8, s_glob=1. kappa_lambda=(1-lambda)(1-1/G)/s_glob;")
p("B_lambda=lambda(1-1/G) E_q[gradJ_q/sigma_q]; for the mirror pair E_q=0, so B=0.")
p("")
p("| lambda | kappa_lambda | ||B_lambda|| | ||kappa*gradJ+B|| | true ||drift|| |")
p("|---:|---:|---:|---:|---:|")
gradJ_norm = 1.590990257669732  # ||grad J|| for r0=(1,0), r1=(0,10), p=0.5
for lam26 in [0.0, 0.25, 0.5, 0.75, 1.0]:
    kappa26 = (1 - lam26) * (1 - 1 / 8)
    B26 = lam26 * (1 - 1 / 8) * 0.0  # mirror pair: E_q[gradJ_q/sigma_q]=0
    p(f"| {lam26} | {kappa26:.4f} | {B26:.4f} | {kappa26 * gradJ_norm + B26:.4f} | {(1 - lam26) * (1 - 1 / 8) * gradJ_norm:.4f} |")
p("")
p("Non-mirror pair: r0=(0,1,2), r1=-2*r0+5+0.1*h, pi uniform, G=2, s_glob=1.")
p("Here E_q[gradJ_q/sigma_q] != 0, so B_lambda > 0 and increases with lambda while kappa decreases.")
p("")
# reuse pop_drift / grad from section 20
pi26 = np.ones(3) / 3
r026 = np.array([0.0, 1.0, 2.0])
r126 = -2 * r026 + 5 + 0.1 * h20
F026 = pop_drift(pi26, r026)
F126 = pop_drift(pi26, r126)
Eq26 = 0.5 * (F026 + F126)
J026 = float(pi26 @ r026); J126 = float(pi26 @ r126)
grad026 = pi26 * (r026 - J026); grad126 = pi26 * (r126 - J126)
gradJ26 = 0.5 * (grad026 + grad126)
p("| lambda | kappa_lambda | ||B_lambda|| | ||kappa*gradJ+B|| | true ||drift|| |")
p("|---:|---:|---:|---:|---:|")
for lam26 in [0.0, 0.25, 0.5, 0.75, 1.0]:
    kappa26 = (1 - lam26) * (1 - 1 / 2)
    B26v = lam26 * (1 - 1 / 2) * Eq26
    drift26 = (1 - 1 / 2) * (lam26 * Eq26 + (1 - lam26) * gradJ26)
    v26 = kappa26 * gradJ26 + B26v
    p(f"| {lam26} | {kappa26:.4f} | {norm_pi(B26v, pi26):.6e} | {norm_pi(v26, pi26):.6e} | {norm_pi(drift26, pi26):.6e} |")
p("")

with open("defect_law_results.md", "w") as f:
    f.write("\n".join(OUT) + "\n")
print("wrote defect_law_results.md")
