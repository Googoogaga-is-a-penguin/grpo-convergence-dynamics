#!/usr/bin/env python3
"""Non-conservativity of per-prompt std GRPO.

Single prompt, 3 actions, softmax policy, reward r=(1,0,1/2).
The population per-prompt std drift is G = (1-1/G) grad J / sigma.
We compute its curl exactly at pi=(1/2,1/4,1/4), and verify the exact
formula and the finite-G sample-std version numerically.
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


def softmax3(theta):
    z = np.array([theta[0], theta[1], 0.0], dtype=float)
    e = np.exp(z - z.max())
    return e / e.sum()


def gradJ_sigma(theta, r):
    pi = softmax3(theta)
    J = float(pi @ r)
    g = np.zeros(2)
    for a in range(3):
        score = np.array([(1.0 if a == 0 else 0.0) - pi[0],
                          (1.0 if a == 1 else 0.0) - pi[1]])
        g += pi[a] * (r[a] - J) * score
    var = float(pi @ (r - J) ** 2)
    return g, math.sqrt(max(var, 1e-300)), J, pi


def population_field(theta, r, G=8.0):
    g, sig, J, pi = gradJ_sigma(theta, r)
    return (1 - 1 / G) * g / sig


def population_curl(theta, r, G=8.0, h=1e-6):
    # standard curl: d G_2 / d theta_1 - d G_1 / d theta_2
    G1p = population_field([theta[0] + h, theta[1]], r, G)
    G1m = population_field([theta[0] - h, theta[1]], r, G)
    G2p = population_field([theta[0], theta[1] + h], r, G)
    G2m = population_field([theta[0], theta[1] - h], r, G)
    return (G1p[1] - G1m[1]) / (2 * h) - (G2p[0] - G2m[0]) / (2 * h)


def exact_N():
    pi = [Fraction(1, 2), Fraction(1, 4), Fraction(1, 4)]
    r = [Fraction(1), Fraction(0), Fraction(1, 2)]
    J = sum(pi[a] * r[a] for a in range(3))
    d = [r[a] - J for a in range(3)]
    eps = {(0, 1): pi[2], (0, 2): -pi[1], (1, 2): pi[0],
           (1, 0): -pi[2], (2, 0): pi[1], (2, 1): -pi[0]}
    N = sum(pi[a] * d[a] ** 2 * pi[b] * d[b] * eps[(a, b)]
            for a in range(3) for b in range(3) if a != b)
    var = sum(pi[a] * r[a] ** 2 for a in range(3)) - J * J
    return J, d, var, N


def sample_std_drift(theta, r, G=8, delta=0.0):
    """Exact E[g] for full-group sample std, 3 actions, 3^G groups."""
    pi = softmax3(theta)
    scores = [np.array([(1.0 if a == 0 else 0.0) - pi[0],
                        (1.0 if a == 1 else 0.0) - pi[1]]) for a in range(3)]
    Eg = np.zeros(2)
    for tup in itertools.product(range(3), repeat=G):
        prob = 1.0
        for a in tup:
            prob *= pi[a]
        if prob == 0.0:
            continue
        R = np.array([r[a] for a in tup])
        m = R.mean()
        s = math.sqrt(((R - m) ** 2).mean())
        if s <= 1e-15:
            continue
        w = 1.0 / s if delta == 0.0 else 1.0 / math.sqrt(s * s + delta * delta)
        for i, a in enumerate(tup):
            Eg += prob * (1.0 / G) * (R[i] - m) * w * scores[a]
    return Eg


def sample_std_curl(theta, r, G=8, delta=0.0, h=1e-4):
    G1p = sample_std_drift([theta[0] + h, theta[1]], r, G, delta)
    G1m = sample_std_drift([theta[0] - h, theta[1]], r, G, delta)
    G2p = sample_std_drift([theta[0], theta[1] + h], r, G, delta)
    G2m = sample_std_drift([theta[0], theta[1] - h], r, G, delta)
    return (G1p[1] - G1m[1]) / (2 * h) - (G2p[0] - G2m[0]) / (2 * h)


p("# Non-conservativity of per-prompt std GRPO")
p("")
p("Single prompt, 3 actions, r=(1,0,1/2), theta*=(log 2,0,0) (pi=(1/2,1/4,1/4)).")
p("")
J, d, var, N = exact_N()
p("## 1. Exact rational computation (population drift)")
p("")
p(f"J = {J} = {float(J):.10f}")
p(f"d = r - J = {tuple(str(x) for x in d)}")
p(f"sigma^2 = {var} = {float(var):.10f}")
p(f"N = sum pi_a d_a^2 pi_b d_b eps_ab = {N} = {float(N):.10e}")
C = 1 - 1 / 8
curl_exact = -C * float(N) / (2 * float(var) ** 1.5)
p(f"curl = -C N / (2 sigma^3) = {curl_exact:.12f}")
p("")
p("## 2. Numerical curl of the population field")
p("")
th = [math.log(2.0), 0.0]
r = np.array([1.0, 0.0, 0.5])
curl_num = population_curl(th, r, G=8, h=1e-6)
p(f"numerical curl = {curl_num:.12f}")
p(f"exact formula  = {curl_exact:.12f}")
p(f"difference     = {curl_num - curl_exact:+.3e}")
p("")
p("## 3. Finite-G sample std (full-group, exact enumeration)")
p("")
p("| G | delta | curl | nonzero |")
p("|---:|---:|---:|:---:|")
for G in [2, 4, 6, 8]:
    for delta in [0.0, 1e-3]:
        c = sample_std_curl(th, r, G=G, delta=delta, h=1e-4)
        p(f"| {G} | {delta:.0e} | {c:+.6e} | {'yes' if abs(c) > 1e-10 else 'no'} |")
p("")
p("Note: G=8 uses 3^8=6561 groups per drift evaluation; G=8 is the largest here.")
p("")

p("## 4. Binary vs non-binary and multi-prompt curl")
p("")


def Gfield_multi(theta, rewards, G=8.0, mu=None):
    pi = softmax3(theta)
    K = 3
    n = len(rewards)
    if mu is None:
        mu = np.ones(n) / n
    Gf = np.zeros(2)
    for q, r in enumerate(rewards):
        r = np.array(r, dtype=float)
        J = float(pi @ r)
        g = np.zeros(2)
        for a in range(K):
            score = np.array([(1.0 if a == 0 else 0.0) - pi[0],
                              (1.0 if a == 1 else 0.0) - pi[1]])
            g += pi[a] * (r[a] - J) * score
        sig = math.sqrt(max(pi @ (r - J) ** 2, 1e-30))
        kappa = (1 - 1 / G) / sig
        Gf += mu[q] * kappa * g
    return Gf


def curl_multi(theta, rewards, h=1e-6):
    G1p = Gfield_multi([theta[0] + h, theta[1]], rewards)
    G1m = Gfield_multi([theta[0] - h, theta[1]], rewards)
    G2p = Gfield_multi([theta[0], theta[1] + h], rewards)
    G2m = Gfield_multi([theta[0], theta[1] - h], rewards)
    return (G1p[1] - G1m[1]) / (2 * h) - (G2p[0] - G2m[0]) / (2 * h)


p("| case | rewards | max abs curl over grid | nonzero |")
p("|---|---|---:|:---:|")
cases = [
    ("binary single (1,0,0)", [(1.0, 0.0, 0.0)]),
    ("binary single (1,1,0)", [(1.0, 1.0, 0.0)]),
    ("binary multi", [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]),
    ("binary multi 2", [(1.0, 1.0, 0.0), (0.0, 0.0, 1.0)]),
    ("non-binary multi", [(1.0, 0.0, 0.0), (0.0, 0.0, 0.5)]),
    ("non-binary multi 2", [(1.0, 0.0, 0.5), (0.0, 1.0, 0.0)]),
]
for name, rewards in cases:
    vals = [abs(curl_multi([a, b], rewards)) for a in [-1, -0.5, 0, 0.5, 1]
            for b in [-1, -0.5, 0, 0.5, 1]]
    mx = max(vals)
    p(f"| {name} | {rewards} | {mx:.3e} | {'yes' if mx > 1e-9 else 'no'} |")
p("")
p("Binary rewards give curl 0 (numerically); non-binary multi-prompt can give nonzero.")
p("The non-binary multi-prompt case is numerical only; the theorem is single-prompt.")
p("")

with open("nonconservative_results.md", "w") as f:
    f.write("\n".join(OUT) + "\n")
print("wrote nonconservative_results.md")
