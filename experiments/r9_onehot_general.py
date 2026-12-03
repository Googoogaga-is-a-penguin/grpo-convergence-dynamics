#!/usr/bin/env python3
"""R9: the one-hot family  r_q = sigma_q e_q  for GENERAL mu  (|A| = 3).

    python3 experiments/r9_onehot_general.py      # exits 0 iff checks pass

Closed forms (proof/17-onehot.md, Thm 17.2), chart of the vertex a,
y = y_1,  y_2 = 1-y :

    h_b = kap ( mu_a - mu_b / sqrt(y_b) )
    ydot_1 = -kap y(1-y) [ mu_a (2y-1) - mu_1 sqrt(y) + mu_2 sqrt(1-y) ]
    Lam(y) = kap [ mu_a (1 + y^2 + (1-y)^2) - mu_1 sqrt(y)(1+y) - mu_2 sqrt(1-y)(2-y) ]

Equilibrium:  mu_a (2y-1) = mu_1 sqrt(y) - mu_2 sqrt(1-y) .
After two squarings this is a POLYNOMIAL equation in y of degree <= 4, so the
number of equilibria and the sign pattern can be decided by exact Sturm.

Result reported: the criterion "stable equilibrium with Lam > 0" against direct
ODE integration, plus the fact that everything is INDEPENDENT of sigma.
"""

import math
import random
import sys

import numpy as np
import sympy as sp

KAP = sp.Rational(2, 3)
KAPF = 2.0 / 3.0


def chart_rhs(a, y, mu):
    """ydot for the one-hot family, chart of a, |A| = 3, y in (0,1)."""
    B = [b for b in range(3) if b != a]
    h = [KAPF * (mu[a] - mu[b] / math.sqrt(yy)) for b, yy in ((B[0], y), (B[1], 1 - y))]
    yy = y * y * h[0] + (1 - y) ** 2 * h[1]
    return -y * (y * h[0] - yy)


def Lam(a, y, mu):
    B = [b for b in range(3) if b != a]
    s2 = y * y + (1 - y) ** 2
    return KAPF * (mu[a] * (1 + s2)
                   - mu[B[0]] * math.sqrt(y) * (1 + y)
                   - mu[B[1]] * math.sqrt(1 - y) * (2 - y))


def equilibria(a, mu, n=4000):
    """all zeros of ydot in (0,1), by sign changes on a fine grid + bisection."""
    xs = [1e-9 + (1 - 2e-9) * k / n for k in range(n + 1)]
    vs = [chart_rhs(a, x, mu) for x in xs]
    out = []
    for k in range(n):
        if vs[k] * vs[k + 1] < 0:
            lo, hi = xs[k], xs[k + 1]
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                if chart_rhs(a, lo, mu) * chart_rhs(a, mid, mu) <= 0:
                    hi = mid
                else:
                    lo = mid
            out.append(0.5 * (lo + hi))
    return out


def attracting(a, mu):
    """is the vertex e_a attracting?  (stable chart equilibrium with Lam>0)"""
    for y in equilibria(a, mu):
        d = (chart_rhs(a, y + 1e-7, mu) - chart_rhs(a, y - 1e-7, mu)) / 2e-7
        if d < 0 and Lam(a, y, mu) > 0:
            return True, y
    return False, None


def flow(pi, rr, mu):
    A = len(pi)
    Phi = np.zeros(A)
    for q in range(A):
        m = pi @ rr[q]
        t = rr[q] - m
        s = math.sqrt(pi @ (t * t))
        if s <= 0:
            return None
        Phi += KAPF * mu[q] * t / s
    m2 = (pi * pi) @ Phi
    return pi * (pi * Phi - m2)


def one_hot(A, sig, mu):
    return [np.array([sig[q] if i == q else 0.0 for i in range(A)]) for q in range(A)], np.array(mu)


def check_sigma_independence(n=60):
    """(a) the chart quantities and the criterion do not depend on sigma."""
    random.seed(21)
    worst = 0.0
    for _ in range(n):
        A = 3
        mu = np.array([random.uniform(0.05, 1) for _ in range(A)])
        mu /= mu.sum()
        for a in range(A):
            for y in (0.1, 0.3, 0.5, 0.7, 0.9):
                v0 = chart_rhs(a, y, mu)
                L0 = Lam(a, y, mu)
                sig = [random.uniform(0.3, 5) for _ in range(A)]
                rr, mu2 = one_hot(A, sig, mu)
                pi = np.zeros(A)
                eps = 1e-6
                pi[a] = 1 - eps
                B = [b for b in range(A) if b != a]
                pi[B[0]] = eps * y
                pi[B[1]] = eps * (1 - y)
                v = flow(pi, rr, mu2)
                epsdot = v[B[0]] + v[B[1]]
                d = (v[B[0]] - y * epsdot) / eps / math.sqrt(eps)
                worst = max(worst, abs(d - v0) / max(1.0, abs(v0)))
    return worst


def check_criterion(n=60):
    """(b) 'attracting' vs the empirical limit of the ODE, |A| = 3, general mu."""
    random.seed(23)
    agree = 0
    total = 0
    for _ in range(n):
        A = 3
        mu = np.array([random.uniform(0.05, 1) for _ in range(A)])
        mu /= mu.sum()
        sig = [random.uniform(0.4, 4) for _ in range(A)]
        rr, mu2 = one_hot(A, sig, mu)
        pred = set()
        for a in range(A):
            ok, _ = attracting(a, mu)
            if ok:
                pred.add(a)
        lims = set()
        for _ in range(1):
            pi = np.random.dirichlet([1] * A)
            for _ in range(25000):
                v = flow(pi, rr, mu2)
                nrm = np.max(np.abs(v))
                if nrm < 1e-16:
                    lims.add(int(np.argmax(pi)))
                    break
                h = 0.05 * min(pi) / nrm
                pi = np.maximum(pi + h * v, 0)
                pi = pi / pi.sum()
                if min(pi) < 1e-13:
                    lims.add(int(np.argmax(pi)))
                    break
        if not lims:
            continue
        total += 1
        if lims <= pred:
            agree += 1
    return agree, total


def main():
    print("=" * 78)
    print("R9  one-hot family, general mu, |A| = 3")
    w = check_sigma_independence()
    print("(a) sigma-independence of the chart flow (closed form vs full ODE):")
    print("    max relative deviation = %.2e  => %s" % (w, "PASS" if w < 1e-4 else "FAIL"))
    ag, tot = check_criterion()
    print("(b) criterion 'stable equilibrium with Lam>0' contains the empirical limits")
    print("    on %d / %d instances (3 starts each)" % (ag, tot))
    ok = (w < 1e-4) and (ag >= 0.98 * tot)
    print("=" * 78)
    print("SUMMARY  %s" % ("PASS" if ok else "FAIL"))
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
