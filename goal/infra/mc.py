"""Monte Carlo engines (vectorised over independent replicas).

(1) sim_a2mirror: A=2, K=2, r1=(1,0), r2=(0,1), sample std, independent groups.
(2) sim_a2k1:     A=2, K=1, r=(1,0), sample std.
(3) sim_pool:     generic K-prompt tabular-softmax GRPO chain (population or sample std).

All take a numpy Generator; common random numbers are obtained by using the same
seed for the same comparison row.
"""

import math
import numpy as np


def _softmax_rows(th):
    mx = th.max(axis=1, keepdims=True)
    e = np.exp(th - mx)
    return e / e.sum(axis=1, keepdims=True)


def sim_a2mirror(G, eta, eps0, nsteps, rng, mu1, mu2, reps=1, record=1):
    """Returns array (reps, nsteps//record + 1) of eps = pi_1."""
    eps = np.full(reps, float(eps0))
    X = np.array([math.sqrt(m * (G - m)) / G for m in range(G + 1)])
    out = [eps.copy()]
    for n in range(nsteps):
        m1 = rng.binomial(G, eps)
        m2 = rng.binomial(G, eps)
        c = mu1 * X[m1] - mu2 * X[m2]
        a = np.exp(-2 * eta * c)
        eps = eps * a / (1 - eps + eps * a)
        if (n + 1) % record == 0:
            out.append(eps.copy())
    return np.array(out).T


def sim_a2k1(G, eta, eps0, nsteps, rng, reps=1, record=1):
    eps = np.full(reps, float(eps0))
    X = np.array([math.sqrt(m * (G - m)) / G for m in range(G + 1)])
    out = [eps.copy()]
    for n in range(nsteps):
        m = rng.binomial(G, eps)
        c = X[m]
        a = np.exp(-2 * eta * c)
        eps = eps * a / (1 - eps + eps * a)
        if (n + 1) % record == 0:
            out.append(eps.copy())
    return np.array(out).T


def sim_pool(rrs, mus, G, eta, theta0, nsteps, rng, kind='pop', reps=1, record=1):
    """Returns (reps, nsteps//record+1) trace of eps = 1 - pi_0."""
    rrs = np.asarray(rrs, float)
    mus = np.asarray(mus, float)
    K, A = rrs.shape
    th = np.tile(np.asarray(theta0, float), (reps, 1))
    pi = _softmax_rows(th)
    out = [1 - pi[:, 0]]
    for n in range(nsteps):
        g = np.zeros((reps, A))
        for q in range(K):
            counts = rng.multinomial(G, pi)          # (reps, A)
            p = counts / G
            m = p @ rrs[q]
            M = p * rrs[q] - m[:, None] * p
            if kind == 'pop':
                mpi = pi @ rrs[q]
                sig = np.sqrt(np.sum(pi * (rrs[q][None, :] - mpi[:, None]) ** 2, axis=1))
                ok = sig > 0
                g += mus[q] * M / np.where(ok, sig, 1.0)[:, None]
            else:
                s2 = np.sum(p * (rrs[q][None, :] - m[:, None]) ** 2, axis=1)
                ok = s2 > 0
                g += mus[q] * M / np.where(ok, np.sqrt(np.maximum(s2, 1e-300)), 1.0)[:, None]
                g[~ok] -= mus[q] * M[~ok]  # zero contribution (M is zero anyway)
        th = th + eta * g
        pi = _softmax_rows(th)
        if (n + 1) % record == 0:
            out.append(1 - pi[:, 0])
    return np.array(out).T


# ------------------------------------------------------------------ CRN engines
def sim_a2mirror_crn(G, eta, eps0, nsteps, rng, mu1, mu2, reps=1, record=1, Gmax=None):
    """A=2 mirror pool with shared uniform stream: at each step draw Gmax iid
    uniforms and set action 1 iff u<eps.  Using the first G uniforms gives
    genuine common random numbers across G (same seed)."""
    if Gmax is None:
        Gmax = G
    eps = np.full(reps, float(eps0))
    X = np.array([math.sqrt(m * (G - m)) / G for m in range(G + 1)])
    out = [eps.copy()]
    for n in range(nsteps):
        U = rng.random((reps, Gmax))
        m1 = (U[:, :G] < eps[:, None]).sum(axis=1)
        U2 = rng.random((reps, Gmax))
        m2 = (U2[:, :G] < eps[:, None]).sum(axis=1)
        c = mu1 * X[m1] - mu2 * X[m2]
        a = np.exp(-2 * eta * c)
        eps = eps * a / (1 - eps + eps * a)
        if (n + 1) % record == 0:
            out.append(eps.copy())
    return np.array(out).T


def sim_a2k1_crn(G, eta, eps0, nsteps, rng, reps=1, record=1, Gmax=None):
    if Gmax is None:
        Gmax = G
    eps = np.full(reps, float(eps0))
    X = np.array([math.sqrt(m * (G - m)) / G for m in range(G + 1)])
    out = [eps.copy()]
    for n in range(nsteps):
        U = rng.random((reps, Gmax))
        m = (U[:, :G] < eps[:, None]).sum(axis=1)
        c = X[m]
        a = np.exp(-2 * eta * c)
        eps = eps * a / (1 - eps + eps * a)
        if (n + 1) % record == 0:
            out.append(eps.copy())
    return np.array(out).T


def sim_pool_crn(rrs, mus, G, Gmax, eta, theta0, nsteps, rng, kind='pop', reps=1, record=1):
    """Generic K-prompt chain with shared uniform streams across G.

    At each step we draw U of shape (reps, K, Gmax) once; the group of prompt q
    of size G uses the first G columns.  Increasing G therefore refines the same
    random sample (genuine CRN)."""
    rrs = np.asarray(rrs, float)
    mus = np.asarray(mus, float)
    K, A = rrs.shape
    th = np.tile(np.asarray(theta0, float), (reps, 1))
    pi = _softmax_rows(th)
    out = [1 - pi[:, 0]]
    for n in range(nsteps):
        U = rng.random((reps, K, Gmax))
        g = np.zeros((reps, A))
        for q in range(K):
            p = pi
            cum = np.cumsum(p, axis=1)                    # (reps,A)
            u = U[:, q, :G]                               # (reps,G)
            act = (u[:, :, None] > cum[:, None, :]).sum(axis=2)  # (reps,G)
            act = np.clip(act, 0, A - 1)
            counts = np.zeros((reps, A))
            for a in range(A):
                counts[:, a] = (act == a).sum(axis=1)
            pp = counts / G
            m = pp @ rrs[q]
            M = pp * rrs[q] - m[:, None] * pp
            if kind == 'pop':
                mpi = pi @ rrs[q]
                sig = np.sqrt(np.sum(pi * (rrs[q][None, :] - mpi[:, None]) ** 2, axis=1))
                ok = sig > 0
                g += mus[q] * M / np.where(ok, sig, 1.0)[:, None]
            else:
                s2 = np.sum(pp * (rrs[q][None, :] - m[:, None]) ** 2, axis=1)
                ok = s2 > 0
                g += mus[q] * M / np.where(ok, np.sqrt(np.maximum(s2, 1e-300)), 1.0)[:, None]
        th = th + eta * g
        pi = _softmax_rows(th)
        if (n + 1) % record == 0:
            out.append(1 - pi[:, 0])
    return np.array(out).T
