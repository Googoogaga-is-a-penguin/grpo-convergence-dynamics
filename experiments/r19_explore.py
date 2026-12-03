#!/usr/bin/env python3
"""R19 / O-5 exploration: the EXACT closed form of the radial exponent in the
e_1 chart, and what its sign looks like.

Chart of the vertex e_1 (action 1):   pi = (eps*u, 1-eps, eps*v),  u+v = 1.
    eps = 1 - pi_1,  u = pi_0/eps,  v = pi_2/eps.
Delta_{q,b} = r_q(1) - r_q(b),  b in {0,2}:
    s_q  = sqrt(u Delta_{q,0}^2 + v Delta_{q,2}^2)
    barD_q = u Delta_{q,0} + v Delta_{q,2}
    sigma_q^2 = eps (s_q^2 - eps barD_q^2) =: eps Q_q     (EXACT identity)
    D_q = sqrt(Q_q)

Derivation (exact, no expansion) from  dot pi_c = pi_c(pi_c Phi_c - <pi^2,Phi>):

    dot pi_1 = (1-eps) eps^{3/2} kappa_G sum_q mu_q P_q / D_q ,
    P_q = u(1+u) Delta_{q,0} + v(1+v) Delta_{q,2} - eps barD_q (1+u^2+v^2).

Hence   Lam_ex := -dot eps / eps^{3/2} = -dot pi_1/eps^{3/2}
              = (1-eps) kappa_G sum_q mu_q P_q / D_q      (EXACT)

and at eps=0 this is kappa_G sum_q mu_q [u(1+u)D_{q,0}+v(1+v)D_{q,2}]/s_q = Lambda_0
(Proposition 13.2 / 13.27).  Prints:
  (1) symbolic check of the closed form against the definition of Phi;
  (2) numeric check against a finite difference of the full ODE;
  (3) sign map of Lam_ex and of Theta := Lam_ex/(1-u) on a grid, base pool;
  (4) same over random pools in the ball ||r-r0||_inf <= 1/200.
"""

import itertools
import random
import sys
from fractions import Fraction as Fr

import sympy as sp

KAP = sp.Rational(2, 3)
MU = [sp.Rational(1, 2), sp.Rational(3, 10), sp.Rational(1, 5)]
# base pool, r_1=(1,-1,0), r_2=(0,1,-1), r_3=(-10,0,10);  Delta_{q,b}=r_q(1)-r_q(b)
D0 = [[Fr(-2), Fr(-1)],
      [Fr(1), Fr(2)],
      [Fr(10), Fr(-10)]]


def lam_ex(eps, u, D, kap=KAP, mu=MU):
    """exact Lam_ex, floats in / floats out (D = list of 3 pairs)."""
    v = 1 - u
    tot = 0.0
    for q in range(3):
        d0, d2 = D[q]
        T = u * (1 + u) * d0 + v * (1 + v) * d2
        bD = u * d0 + v * d2
        Q = u * d0 * d0 + v * d2 * d2 - eps * bD * bD
        tot += float(mu[q]) * (T - eps * bD * (1 + u * u + v * v)) / Q ** 0.5
    return (1 - eps) * float(kap) * tot


def phi_of(eps, u, D, kap=KAP, mu=MU):
    """Phi_c for the chart, floats."""
    v = 1 - u
    pi = [eps * u, 1 - eps, eps * v]
    # r_q(1) = 0 WLOG (shift invariance), r_q(0) = -Delta_{q,0}, r_q(2) = -Delta_{q,2}
    rv = [[-D[q][0], 0.0, -D[q][1]] for q in range(3)]
    Phi = []
    for c in range(3):
        ssum = 0.0
        for q in range(3):
            m = sum(pi[k] * rv[q][k] for k in range(3))
            sg = (sum(pi[k] * (rv[q][k] - m) ** 2 for k in range(3))) ** 0.5
            ssum += float(mu[q]) * (rv[q][c] - m) / sg
        Phi.append(float(kap) * ssum)
    return pi, Phi


def dpi1(eps, u, D, kap=KAP, mu=MU):
    pi, Phi = phi_of(eps, u, D, kap, mu)
    M = sum(pi[c] ** 2 * Phi[c] for c in range(3))
    return pi[1] * (pi[1] * Phi[1] - M)


def check_identity():
    print("=" * 78)
    print("(1) symbolic check of the closed form  (sympy, exact rationals)")
    e, u = sp.symbols('eps u', positive=True)
    Ds = sp.symbols('d10 d12 d20 d22 d30 d32', real=True)
    v = 1 - u
    pi = [e * u, 1 - e, e * v]
    rv = [[-Ds[0], 0, -Ds[1]], [-Ds[2], 0, -Ds[3]], [-Ds[4], 0, -Ds[5]]]
    Phi = []
    for c in range(3):
        ex = 0
        for q in range(3):
            m = sum(pi[k] * rv[q][k] for k in range(3))
            sg = sp.sqrt(sp.expand(sum(pi[k] * (rv[q][k] - m) ** 2 for k in range(3))))
            ex += MU[q] * (rv[q][c] - m) / sg
        Phi.append(sp.Rational(2, 3) * ex)
    M = sp.expand(sum(pi[c] ** 2 * Phi[c] for c in range(3)))
    dpi1_sym = sp.expand(pi[1] * (pi[1] * Phi[1] - M))
    # closed form
    cf = 0
    for q in range(3):
        d0, d2 = Ds[2 * q], Ds[2 * q + 1]
        T = u * (1 + u) * d0 + v * (1 + v) * d2
        bD = u * d0 + v * d2
        Q = u * d0 ** 2 + v * d2 ** 2 - e * bD ** 2
        cf += MU[q] * (T - e * bD * (1 + u ** 2 + v ** 2)) / sp.sqrt(Q)
    cf = (1 - e) * sp.Rational(2, 3) * cf
    diff = sp.simplify(dpi1_sym / (e ** sp.Rational(3, 2)) - cf)
    print("    dot pi_1 / eps^{3/2} - closed form  =  %s   (0 => identity holds)" % diff)
    return diff == 0


def check_numeric():
    print("-" * 78)
    print("(2) numeric check against a finite difference of the full ODE")
    worst = 0.0
    for eps in (1e-3, 1e-5):
        for uu in (0.15, 0.5, 0.83):
            Df = [[float(x) for x in row] for row in D0]
            a = dpi1(eps, uu, Df) / eps ** 1.5
            b = (dpi1(eps * (1 + 1e-6), uu, Df) / (eps * (1 + 1e-6)) ** 1.5)
            rel = abs(a - b) / max(1e-30, abs(a))
            worst = max(worst, rel)
    print("    max relative change of dot pi_1/eps^{3/2} under eps -> eps(1+1e-6): %.2e" % worst)
    return worst < 1e-4


def grid_base():
    print("-" * 78)
    print("(3) sign map, base pool:  Lam_ex  and  Theta = Lam_ex/(1-u)")
    Df = [[float(x) for x in row] for row in D0]
    NE, NU = 60, 120
    worst_lam, worst_th = -1e9, -1e9
    arg_lam = arg_th = None
    for i in range(NE):
        eps = (i + 0.5) / NE
        for j in range(NU):
            uu = (j + 0.5) / NU
            L = lam_ex(eps, uu, Df)
            if L > worst_lam:
                worst_lam, arg_lam = L, (eps, uu)
            th = L / (1 - uu)
            if th > worst_th:
                worst_th, arg_th = th, (eps, uu)
    print("    max Lam_ex   = %+.6f   at (eps,u) = (%.4f, %.4f)" % (worst_lam, *arg_lam))
    print("    max Theta    = %+.6f   at (eps,u) = (%.4f, %.4f)" % (worst_th, *arg_th))
    # rows: eps, min/max of Theta over u
    print("    %6s %12s %12s %12s" % ("eps", "min Theta", "max Theta", "argmax u"))
    for eps in (0.0, 1e-4, 1e-2, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99):
        vals = [(lam_ex(eps, (j + 0.5) / 400, Df) / (1 - (j + 0.5) / 400), (j + 0.5) / 400)
                for j in range(400)]
        mn = min(v[0] for v in vals)
        mx = max(vals)
        print("    %6.4f %12.6f %12.6f %12.4f" % (eps, mn, mx[0], mx[1]))
    return worst_lam, worst_th


def grid_ball(npool=60, seed=19):
    print("-" * 78)
    print("(4) same over %d random pools in the ball ||r-r0||_inf <= 1/200" % npool)
    rng = random.Random(seed)
    eta = 1.0 / 200
    worst_lam, worst_th = -1e9, -1e9
    arg = None
    for trial in range(npool):
        Df = []
        for q in range(3):
            row = []
            for b in range(2):
                row.append(float(D0[q][b]) + rng.uniform(-2 * eta, 2 * eta))
            Df.append(row)
        for i in range(20):
            eps = (i + 0.5) / 20
            for j in range(60):
                uu = (j + 0.5) / 60
                L = lam_ex(eps, uu, Df)
                worst_lam = max(worst_lam, L)
                th = L / (1 - uu)
                if th > worst_th:
                    worst_th, arg = th, (eps, uu, trial)
    print("    max Lam_ex over ball  = %+.6f" % worst_lam)
    print("    max Theta  over ball  = %+.6f  at (eps,u,pool) = (%.3f,%.3f,%d)" % (worst_th, *arg))
    return worst_lam, worst_th


if __name__ == "__main__":
    ok1 = check_identity()
    ok2 = check_numeric()
    grid_base()
    grid_ball()
    print("=" * 78)
    print("  identity:", ok1, " numeric:", ok2)
    sys.exit(0 if (ok1 and ok2) else 1)
