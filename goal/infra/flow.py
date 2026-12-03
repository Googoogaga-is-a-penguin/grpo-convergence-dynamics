"""Blow-up coordinate integrator (exact finite-eps expected flow F_G).

Integrates  dpi/dt = pi * (F_G(pi) - <pi, F_G(pi)>)  by RK4, where F_G is the
EXACT finite-G expected drift evaluated by composition enumeration.  Used in
run_all S10 to check the asymptotic laws (population std: t^{-2}; sample std:
t^{-1/2} with the frozen-edge invariant) against the exact finite-eps flow.
"""
import itertools
import math

import numpy as np


def _compositions(G, A):
    for c in itertools.combinations(range(G + A - 1), A - 1):
        prev = -1
        out = []
        for x in c:
            out.append(x - prev - 1)
            prev = x
        out.append(G + A - 2 - prev)
        yield tuple(out)


def build_tables(G, A):
    comps = list(_compositions(G, A))
    logmult = []
    for n in comps:
        c = math.lgamma(G + 1)
        for x in n:
            c -= math.lgamma(x + 1)
        logmult.append(c)
    N = np.array(comps, float) / G
    return comps, np.array(logmult), N


def FG_exact(pi, rrs, mus, G, kind, tbl):
    pi = np.asarray(pi, float)
    rrs = np.asarray(rrs, float)
    K, A = rrs.shape
    comps, logmult, N = tbl
    logp = logmult.copy()
    for a in range(A):
        logp = logp + np.array([n[a] for n in comps]) * math.log(max(pi[a], 1e-300))
    P = np.exp(logp - logp.max())
    P = P / P.sum()
    F = np.zeros(A)
    for q in range(K):
        r = rrs[q]
        m = N @ r
        M = N * r - m[:, None] * N
        if kind == 'pop':
            mpi = pi @ r
            sig = math.sqrt(float(pi @ (r - mpi) ** 2))
            if sig == 0:
                continue
            F += mus[q] * (P[:, None] * (M / sig)).sum(axis=0)
        else:
            s2 = np.sum(N * (r[None, :] - m[:, None]) ** 2, axis=1)
            v = np.zeros_like(M)
            ok = s2 > 0
            v[ok] = M[ok] / np.sqrt(s2[ok, None])
            F += mus[q] * (P[:, None] * v).sum(axis=0)
    return F


def rhs(pi, rrs, mus, G, kind, tbl):
    F = FG_exact(pi, rrs, mus, G, kind, tbl)
    dot = float(pi @ F)
    return pi * (F - dot)


def integrate(rrs, mus, G, kind, eps0, y0, T, dt, record=1):
    tbl = build_tables(G, len(rrs[0]))
    pi = np.array([1 - eps0, eps0 * y0, eps0 * (1 - y0)])
    rows = []
    t = 0.0
    step = 0
    while t < T - 1e-12:
        if step % record == 0 or t == 0.0:
            eps = 1 - pi[0]
            rows.append((t, eps, pi[1] / eps, 1 - pi[1] / eps))
        k1 = rhs(pi, rrs, mus, G, kind, tbl)
        k2 = rhs(pi + 0.5 * dt * k1, rrs, mus, G, kind, tbl)
        k3 = rhs(pi + 0.5 * dt * k2, rrs, mus, G, kind, tbl)
        k4 = rhs(pi + dt * k3, rrs, mus, G, kind, tbl)
        pi = pi + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        pi = np.clip(pi, 1e-300, None)
        pi = pi / pi.sum()
        t += dt
        step += 1
    return np.array(rows)


# ------------------------------------------------------------------ tau-flow (reduced blow-up)
def tau_rhs_pop(e, y, rrs, mus, a, G):
    """Leading-order blow-up flow in tau for population std:
    d eps/d tau = -eps * Lambda(y),  dy/d tau = -y(y h1 - (1-y) h2)."""
    from pool import hvec, Lambda
    h = hvec(y, rrs, mus, a, G)
    Phi = y * h[0] - (1 - y) * h[1]
    return -e * Lambda(y, rrs, mus, a, G), -y * (1 - y) * Phi


def tau_rhs_sam(e, y, G):
    """Leading-order blow-up flow in tau for sample std (120-pool):
    d eps/d tau = -eps * c_G(y),  dy/d tau = +0.6 sqrt(G-1) y (1-y)^2."""
    s = 1 - y
    cG = 0.6 * math.sqrt(G - 1) * (1 + s) * s
    return -cG * e, 0.6 * math.sqrt(G - 1) * y * s * s


def integrate_tau(kind, eps0, y0, T, dt, G, rrs=None, mus=None, a=0, record=1):
    """RK4 integrator in the tau coordinate; returns rows (tau, eps, y)."""
    rows = []
    e, y, tau = eps0, y0, 0.0
    i = 0
    while tau < T - 1e-12:
        if i % record == 0:
            rows.append((tau, e, y))
        if kind == 'pop':
            f = lambda ee, yy: tau_rhs_pop(ee, yy, rrs, mus, a, G)
        else:
            f = lambda ee, yy: tau_rhs_sam(ee, yy, G)
        k1 = f(e, y); k2 = f(e + dt / 2 * k1[0], y + dt / 2 * k1[1])
        k3 = f(e + dt / 2 * k2[0], y + dt / 2 * k2[1]); k4 = f(e + dt * k3[0], y + dt * k3[1])
        e += dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        y += dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        tau += dt
        i += 1
    return rows
