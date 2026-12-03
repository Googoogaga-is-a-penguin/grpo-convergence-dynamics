#!/usr/bin/env python3
"""Independent recomputation for novelty audit (path F).

Checks, without importing the project's experiment code:
  A. two-context exact cancellation, exhaustive over 2^G action sequences, for
     several reward scales c, G, p  (delta = 0, unanimous group -> advantage 0);
  B. the population-level statement implied by the arcsin surrogate
     (Thrampoulidis et al. 2510.23049 / Bay & Yearick 2607.00152):
     2*asin(sqrt(p)) + 2*asin(sqrt(1-p)) == pi for all p, i.e. the aggregate
     surrogate objective of the mirror pair is constant => zero drift for all p
     in the large-G limit as well;
  C. general condition: E[g] = sum_q kappa_q grad J_q, so exact cancellation is
     the codimension-1 condition sum_q grad J_q / sigma_q = 0.
"""
import itertools
import math

import numpy as np


def two_context_drift(G, p, c=10.0, delta=0.0, mu=(0.5, 0.5)):
    """Exact enumeration of E[g] (scalar logit direction) for the mirror pair.

    context 0 rewards (1, 0); context 1 rewards (0, c); shared policy p.
    Returns drift along the (a1 - a2) score direction, per prompt of the batch.
    """
    total = np.zeros(2)  # contributions in [-1, +1] score basis
    for seq in itertools.product((0, 1), repeat=G):  # 0 -> a1, 1 -> a2
        X = np.array(seq)                      # indicator of a1
        w = (p ** (G - X.sum())) * ((1 - p) ** X.sum())  # prob of this sequence
        # scores in the 2-action softmax: S(a1) = 1-p, S(a2) = -p  (dir of p)
        S = np.where(X == 0, 1 - p, -p)
        g = np.zeros(2)
        for q, R in ((0, X.astype(float)), (1, c * (1 - X).astype(float))):
            Rbar = R.mean()
            s = R.std()  # population std of the group (ddof=0)
            A = np.zeros(G) if s < 1e-12 else (R - Rbar) / (s + delta)
            g += A @ S * mu[q] / G
        total += w * g
    return total


def main():
    print("A. exact two-context cancellation (delta=0, exhaustive)")
    print(f"{'c':>5} {'G':>3} {'p':>5} {'drift[p]':>14} {'gradJ[p]':>10}")
    for c in (10.0, 3.0, 1.0, 0.1):
        for G in (2, 3, 4, 5, 6):
            for p in (0.2, 0.5, 0.8):
                d = two_context_drift(G, p, c=c)[0]
                # J(p) = 0.5*p + 0.5*c*(1-p); dJ/dp = 0.5(1-c)
                print(f"{c:5.1f} {G:3d} {p:5.1f} {d:14.3e} {0.5*(1-c):10.3f}")

    print("\nB. arcsin surrogate of the mirror pair is constant (= pi)")
    worst = 0.0
    for p in np.linspace(1e-9, 1 - 1e-9, 20001):
        v = 2 * math.asin(math.sqrt(p)) + 2 * math.asin(math.sqrt(1 - p))
        worst = max(worst, abs(v - math.pi))
    print(f"max |2asin(sqrt p) + 2asin(sqrt(1-p)) - pi| = {worst:.3e}")

    print("\nC. population drift = sum_q (1/sigma_q) grad J_q  (mirror pair, any c)")
    for c in (10.0, 3.0, 0.1):
        for p in (0.05, 0.3, 0.5, 0.9):
            s0 = math.sqrt(p * (1 - p))
            s1 = c * s0
            g = (1.0 / s0) * 1.0 + (1.0 / s1) * (-c)   # dJ0/dp=1, dJ1/dp=-c
            print(f"c={c:5.1f} p={p:4.2f}  population drift = {g: .3e}")


if __name__ == "__main__":
    main()
