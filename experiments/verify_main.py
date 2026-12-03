#!/usr/bin/env python3
"""Numerical sanity checks for the GRPO convergence notes.

Outputs a Markdown table file `results.md`.  Pure numpy; no external deps.
"""
import itertools
import math
import numpy as np

OUT = []
def p(*args):
    line = " ".join(str(a) for a in args)
    OUT.append(line)
    print(line)

# ---------------------------------------------------------------------------
# 1. Exact bandit drift: raw identity and standardized direction bias
# ---------------------------------------------------------------------------
def bandit_drift(r, p, G, delta, standardized):
    """Exact E[(1/G) sum_i A_i (e_{a_i} - p)] for a K-action bandit."""
    K = len(r)
    D = np.zeros(K)
    for tup in itertools.product(range(K), repeat=G):
        prob = np.prod([p[a] for a in tup])
        if prob == 0.0:
            continue
        R = np.array([r[a] for a in tup])
        m = R.mean()
        s = math.sqrt(((R - m) ** 2).mean() + delta ** 2)
        A = (R - m) / s if standardized else (R - m)
        for i in range(G):
            D += prob * (1.0 / G) * A[i] * (np.eye(K)[tup[i]] - p)
    return D

def bandit_grad(r, p):
    return p * (r - p @ r)

p("## 1. Unstandardized group-mean identity (bandit)")
p("")
p("r=(1,0), p=0.5, delta=1e-9.  E[g_raw] should equal (1-1/G) grad J.")
p("")
p("| G | E[g_raw]_1 | (1-1/G) grad J_1 | ratio |")
p("|---:|---:|---:|---:|")
r = np.array([1.0, 0.0]); pv = np.array([0.5, 0.5])
for G in [2, 3, 4, 8, 16]:
    D = bandit_drift(r, pv, G, 1e-9, standardized=False)
    g = bandit_grad(r, pv)
    p(f"| {G} | {D[0]:.10f} | {(1-1/G)*g[0]:.10f} | {D[0]/((1-1/G)*g[0]):.8f} |")

p("")
p("## 2. Standardized drift: angle with grad J and best-scalar residual")
p("")
p("r=(1.0,0.37,0.11), p=(0.5,0.3,0.2), delta=1e-2.")
p("A nonzero angle means D_std is not a scalar multiple of grad J.")
p("")
p("| G | ||D_std|| | ||grad J|| | angle (deg) | best-kappa residual | G * residual |")
p("|---:|---:|---:|---:|---:|---:|")
r = np.array([1.0, 0.37, 0.11]); pv = np.array([0.5, 0.3, 0.2])
for G in [3, 4, 5, 6, 7, 8]:
    D = bandit_drift(r, pv, G, 1e-2, standardized=True)
    g = bandit_grad(r, pv)
    k = (D @ g) / (g @ g)
    res = D - k * g
    cos = (D @ g) / (np.linalg.norm(D) * np.linalg.norm(g))
    angle = math.degrees(math.acos(max(-1.0, min(1.0, cos))))
    p(f"| {G} | {np.linalg.norm(D):.6f} | {np.linalg.norm(g):.6f} | {angle:.4f} | {np.linalg.norm(res):.6f} | {G*np.linalg.norm(res):.6f} |")

p("")
p("## 3. H=2 stationary-point counterexample")
p("")
p("One state, two actions, stationary softmax, payoff 3 if the two actions match, 1 otherwise.")
p("J(p)=3-4p(1-p); p=1/2 is a stationary point with J=2 < 3=J*.")
p("")
p("| p | J(p) | dJ/dp |")
p("|---:|---:|---:|")
for pval in [0.0, 0.25, 0.5, 0.75, 1.0]:
    J = 3 - 4 * pval * (1 - pval)
    dJ = -4 + 8 * pval
    p(f"| {pval:.2f} | {J:.6f} | {dJ:.6f} |")

p("")
p("## 4. Clipping flat region (fixed old policy)")
p("")
p("p_old=0.5, epsilon=0.2, fixed advantages +1/-1.")
p("For p>=0.6 the clipped surrogate is constant 0.2, while true J(p)=p increases.")
p("")
p("| p | L_clip(p) | J_true(p) |")
p("|---:|---:|---:|")
def L_clip(p, pold=0.5, eps=0.2):
    # good action (A=+1): min(rho, 1+eps)
    a = pold * min(p / pold, 1 + eps)
    # bad action (A=-1): min(rho*A, clip(rho)*A) = max(rho, 1-eps) * A
    b = (1 - pold) * max((1 - p) / (1 - pold), 1 - eps) * (-1)
    return a + b
for pval in [0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
    p(f"| {pval:.2f} | {L_clip(pval):.6f} | {pval:.6f} |")

p("")
p("## 5. Exploration lower bound")
p("")
p("E[T_first] = 1/(1-(1-p)^G) for a 2-action bandit.")
p("")
p("| p | G | E[T_first] |")
p("|---:|---:|---:|")
for pval in [1e-1, 1e-2, 1e-3, 1e-4]:
    for G in [4, 16]:
        q = 1 - (1 - pval) ** G
        p(f"| {pval:.0e} | {G} | {1/q:.1f} |")

with open("results.md", "w") as f:
    f.write("\n".join(OUT) + "\n")
print("\nwrote results.md")
