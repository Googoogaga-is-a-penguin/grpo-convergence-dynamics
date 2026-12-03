#!/usr/bin/env python3
"""Two-context exact cancellation experiment for GRPO.

Context 0: action 1 reward 1, action 2 reward 0.
Context 1: action 1 reward 0, action 2 reward 10.
Shared policy p = pi(action 1 | q) for both contexts.

For delta=0, the per-prompt-std GRPO drift is exactly zero for every G and p,
while grad J = -4.5 p(1-p) is nonzero.  Global-std uses a common denominator
and gives a nonzero drift.
"""
import itertools
import math
import numpy as np

OUT = []
def p(*args):
    line = " ".join(str(a) for a in args)
    OUT.append(line)
    print(line)

def softmax(z):
    z = z - z.max(); e = np.exp(z); return e / e.sum()

def exact_drift(pval, G, delta, mode):
    """Exact E[g] for one context pair, averaged over the two contexts.

    mode: 'std' (per-prompt sample std), 'raw' (no std), 'glob' (common scale 1).
    The policy is shared; the score is the same for both contexts.
    """
    total = np.zeros(2)
    rewards = [(1.0, 0.0), (0.0, 10.0)]
    for q, (r1, r2) in enumerate(rewards):
        r = np.array([r1, r2])
        for tup in itertools.product(range(2), repeat=G):
            prob = np.prod([pval if a == 0 else 1 - pval for a in tup])
            R = r[list(tup)]
            m = R.mean()
            s = math.sqrt(((R - m) ** 2).mean() + delta ** 2)
            if mode == "std":
                A = (R - m) / s if s > 0 else np.zeros(G)
            elif mode == "raw":
                A = R - m
            else:  # glob, common scale 1
                A = (R - m)
            for i, a in enumerate(tup):
                score = np.array([1 - pval, -pval]) if a == 0 else np.array([-pval, 1 - pval])
                total += prob * (1.0 / G) * A[i] * score / 2.0
    return total

p("# Two-context cancellation experiment")
p("")
p("Context 0: r=(1,0); context 1: r=(0,10); shared p for action 1.")
p("J(p)=5-4.5p, grad J (w.r.t. logits) = -4.5 p(1-p) (1,-1).")
p("")
p("## Exact drift vs G (delta=0)")
p("")
p("| G | p | std drift | raw drift | grad J |")
p("|---:|---:|---:|---:|---:|")
for G in [2, 3, 4, 5, 6, 8]:
    for pv in [0.3, 0.5, 0.7]:
        ds = exact_drift(pv, G, 0.0, "std")
        dr = exact_drift(pv, G, 0.0, "raw")
        gj = np.array([-4.5 * pv * (1 - pv), 4.5 * pv * (1 - pv)])
        p(f"| {G} | {pv:.1f} | {ds[0]:.3e} | {dr[0]:.4f} | {gj[0]:.4f} |")

p("")
p("## Effect of delta (G=6)")
p("")
p("| delta | std drift_1 | grad J_1 |")
p("|---:|---:|---:|")
for delta in [0.0, 1e-6, 1e-4, 1e-3, 1e-2]:
    ds = exact_drift(0.5, 6, delta, "std")
    gj = -4.5 * 0.5 * 0.5
    p(f"| {delta:.0e} | {ds[0]:.3e} | {gj:.4f} |")

p("")
p("## Stochastic simulation: standard per-prompt std vs global-std")
p("")
p("Grid G=8, delta=1e-3, step size eta=0.05 on the logit, 2000 steps.")
p("Initial p=0.95; optimum is p=0 (boundary).")
p("")
p("| algorithm | p_final | J(p_final) | J* - J |")
p("|---|---:|---:|---:|")
rng = np.random.default_rng(0)

def simulate(mode, steps=2000, G=8, delta=1e-3, eta=0.05, p0=0.95):
    theta = math.log(p0 / (1 - p0))
    for _ in range(steps):
        pv = 1 / (1 + math.exp(-theta))
        # sample groups for both contexts
        g = np.zeros(2)
        for q, (r1, r2) in enumerate([(1.0, 0.0), (0.0, 10.0)]):
            acts = (rng.random(G) < pv).astype(int)  # 0 -> action 1
            R = np.where(acts == 0, r1, r2)
            m = R.mean()
            s = math.sqrt(((R - m) ** 2).mean() + delta ** 2)
            A = (R - m) / s if mode == "std" else (R - m)
            for i, a in enumerate(acts):
                score = np.array([1 - pv, -pv]) if a == 0 else np.array([-pv, 1 - pv])
                g += A[i] * score / (2 * G)
        theta += eta * g[0]
        theta = max(min(theta, 30.0), -30.0)
    pv = 1 / (1 + math.exp(-theta))
    J = 5 - 4.5 * pv
    return pv, J

for mode, label in [("std", "standard per-prompt std"), ("raw", "global-std / unstandardized")]:
    pf, Jf = simulate(mode)
    p(f"| {label} | {pf:.4f} | {Jf:.4f} | {5 - Jf:.4f} |")

p("")
p("Note: the standard per-prompt std drift is exactly zero at delta=0; with the")
p("quadratic smoothing s_delta=sqrt(s^2+delta^2) and delta=1e-3 it is O(delta^2),")
p("so the algorithm moves very slowly.  With the additive smoothing s+delta")
p("(TRL default) it is O(delta); see verify_defect_law.py.  Global-std has an O(1) drift.")
p("")


# ---------------------------------------------------------------------------
# Finite-step rate check: global-std vs standard per-prompt std
# ---------------------------------------------------------------------------
def simulate_gap(mode, N, seeds=5, G=8, delta=1e-3, eta0=0.5):
    gaps = []
    for seed in range(seeds):
        r = np.random.default_rng(seed)
        theta = math.log(0.95 / 0.05)
        for n in range(1, N + 1):
            pv = 1 / (1 + math.exp(-theta))
            eta = eta0 / math.sqrt(n)
            g = np.zeros(2)
            for q, (r1, r2) in enumerate([(1.0, 0.0), (0.0, 10.0)]):
                acts = (r.random(G) < pv).astype(int)
                R = np.where(acts == 0, r1, r2)
                m = R.mean()
                s = math.sqrt(((R - m) ** 2).mean() + delta ** 2)
                A = (R - m) / s if mode == "std" else (R - m)
                for i, a in enumerate(acts):
                    score = np.array([1 - pv, -pv]) if a == 0 else np.array([-pv, 1 - pv])
                    g += A[i] * score / (2 * G)
            theta += eta * g[0]
            theta = max(min(theta, 30.0), -30.0)
        pv = 1 / (1 + math.exp(-theta))
        gaps.append(5 - (5 - 4.5 * pv))
    return float(np.mean(gaps))

p("")
p("## Finite-step gap (5 seeds, eta_n=0.5/sqrt(n), G=8, delta=1e-3)")
p("")
p("| N | standard per-prompt std gap | global-std gap |")
p("|---:|---:|---:|")
for N in [100, 400, 1600]:
    p(f"| {N} | {simulate_gap('std', N):.4f} | {simulate_gap('raw', N):.4f} |")
p("")

with open("cancellation_results.md", "w") as f:
    f.write("\n".join(OUT) + "\n")
print("wrote cancellation_results.md")
