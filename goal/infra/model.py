"""Definitive infrastructure for the finite-G / stochastic GRPO study.

Model (exact one-step law, tabular softmax, GRPO estimator)
----------------------------------------------------------
Actions A = {0,...,A-1}; prompts q = 0..K-1 with weights mu_q; rewards r_q in R^A.
At theta with pi = softmax(theta), each prompt draws its own iid group of G actions.
Group q has empirical distribution p_q = n_q / G (counts n_q).
The GRPO update in theta coordinates is

    theta <- theta + eta * ghat,    ghat = sum_q mu_q w_q M_q(p_q),
    M_q(p) = diag(p) r_q - (p . r_q) p      (group-mean baseline, exact)

with per-prompt weight w_q:
    'pop'  : w_q = 1 / sigma_q(pi),  sigma_q = sd_pi(r_q)      (population std)
    'sam'  : w_q = 1 / s_q(p_q),     s_q = sd_{p_q}(r_q)       (sample std; s=0 -> update 0)

Exact facts used below
----------------------
1. E[ M_q(P_hat) ] = (1 - 1/G) Pi r_q      (exact, for P_hat the empirical law of G draws)
   hence for population std:  E[ghat] = (1-1/G) sum_q mu_q (1/sigma_q) Pi r_q =: kappa_G F_inf.
2. For sample std everything is a finite sum over compositions (multinomial weights),
   computable exactly (rational probabilities; the only irrationalities are square roots s_q).

This module works with (prob, value) pairs so that interval-arithmetic or exact-rational
post-processing is possible.  Values are floats by default (mpmath optional).
"""

import itertools
from fractions import Fraction as Fr
from math import factorial, sqrt
import numpy as np

# ---------------------------------------------------------------- pools
RR120 = [[1.0, -1.0, 0.0], [0.0, 1.0, -1.0], [-10.0, 0.0, 10.0]]
MU120 = [Fr(1, 2), Fr(3, 10), Fr(1, 5)]
ONEHOT3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
MU1H3 = [Fr(1, 2), Fr(3, 10), Fr(1, 5)]
A2K1 = [[1.0, 0.0]]          # A=2, K=1, r=(1,0)
MU_A2K1 = [Fr(1)]
A2MIRROR = [[1.0, 0.0], [0.0, 1.0]]
MU_A2MIRROR = [Fr(1, 2), Fr(1, 2)]


def compositions(G, A):
    """All count vectors n with sum n = G."""
    for c in itertools.combinations(range(G + A - 1), A - 1):
        prev = -1
        out = []
        for x in c:
            out.append(x - prev - 1)
            prev = x
        out.append(G + A - 2 - prev)
        yield tuple(out)


def multinom_prob(n, pi):
    """Multinomial probability of count vector n at distribution pi (exact if pi rational, n floats)."""
    G = sum(n)
    c = factorial(G)
    for x in n:
        c //= factorial(x)
    p = 1.0
    for x, q in zip(n, pi):
        if x:
            if q == 0:
                return 0.0
            p *= float(q) ** x
    return c * p


def _vec(r):
    return np.asarray(r, dtype=float)


def sd_from_p(p, r):
    r = _vec(r)
    p = np.asarray(p, dtype=float)
    m = float(p @ r)
    s2 = float(np.sum(p * (r - m) ** 2))
    return sqrt(s2) if s2 > 0 else 0.0


def Mq(p, r):
    r = _vec(r)
    p = np.asarray(p, dtype=float)
    m = float(p @ r)
    return p * r - m * p


def prompt_table(pi, r, mu_q, G, kind):
    """Exact table over compositions for one prompt.

    Returns list of (prob, v) with v = w_q * M_q(p) in R^A (v = 0 when the update is exactly 0).
    """
    A = len(pi)
    r = _vec(r)
    pi = np.asarray(pi, dtype=float)
    if kind == 'pop':
        sig = sd_from_p(pi, r)
        if sig == 0.0:                      # constant reward vector: update is 0 everywhere
            return [(1.0, np.zeros(A))]
        w = 1.0 / sig
        out = []
        for n in compositions(G, A):
            pr = multinom_prob(n, pi)
            if pr == 0:
                continue
            p = np.array([x / G for x in n])
            out.append((pr, w * Mq(p, r)))
        return out
    # sample std
    out = []
    for n in compositions(G, A):
        pr = multinom_prob(n, pi)
        if pr == 0:
            continue
        p = np.array([x / G for x in n])
        s = sd_from_p(p, r)
        if s == 0.0:
            out.append((pr, np.zeros(A)))
        else:
            out.append((pr, Mq(p, r) / s))
    return out


def moments(pi, rrs, mus, G, kind):
    """E[ghat], Cov(ghat) with independent groups per prompt (true sums, tot = 1)."""
    A = len(pi)
    E = np.zeros(A)
    C = np.zeros((A, A))
    per_prompt = []
    for q in range(len(rrs)):
        tab = prompt_table(pi, rrs[q], mus[q], G, kind)
        Ev = np.zeros(A)
        Evv = np.zeros((A, A))
        tot = 0.0
        for pr, v in tab:
            Ev += pr * v
            Evv += pr * np.outer(v, v)
            tot += pr
        assert abs(tot - 1.0) < 1e-9, tot
        Cv = Evv - np.outer(Ev, Ev)
        per_prompt.append((Ev, Cv))
        E += float(mus[q]) * Ev
        C += float(mus[q]) ** 2 * Cv
    return E, C, per_prompt


def generator(pi, rrs, mus, G, kind):
    """eta -> 0 generator.

    b      : dtheta/dt = E[ghat]
    C      : Cov(ghat) (theta space, per unit time *up to the factor eta: Cov(theta_n) = eta*C/n ... )
    bpi    : dpi/dt = pi * (b - pi.b)
    CX     : Cov(X),  X_a = pi_a (ghat_a - pi.ghat);  Cov(Delta pi | step) = eta^2 CX + O(eta^3)
    """
    pi = np.asarray(pi, dtype=float)
    A = len(pi)
    E, C, per = moments(pi, rrs, mus, G, kind)
    dot = float(pi @ E)
    bpi = pi * (E - dot)
    P = np.eye(A) - np.outer(np.ones(A), pi)
    CX = np.zeros((A, A))
    for q, (Ev, Cv) in enumerate(per):
        CX += float(mus[q]) ** 2 * np.outer(pi, pi) * (P @ Cv @ P.T)
    return E, C, bpi, CX
