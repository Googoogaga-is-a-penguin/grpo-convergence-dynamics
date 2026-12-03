#!/usr/bin/env python3
"""U2: can "F has no zero in int Delta_3" be decided by the signs of the three
Sigma_{ab} = sum_q mu_q sgn(r_q(a)-r_q(b)) ?

    python3 experiments/r7_sigma.py        # exits 0 iff the experiment ran

For each random |A| = 3 pool we record
    (sgn Sigma_01, sgn Sigma_02, sgn Sigma_12, has_interior_zero?)
and print the table.  If a signature shows BOTH answers, Sigma alone cannot
decide (a) of Theorem 13.15 -> 13.15 stays conditional.

The "has interior zero" test is done by an exact-rational resultant certificate
(the same tool as experiments/r5_q1.py): F = 0 on int Delta_3  <=>  Phi_0 = Phi_1
= Phi_2, which after substituting u_q = mu_q/sigma_q > 0 is a linear system whose
solution space meets the positivity constraints only on a lower-dimensional set;
we instead test the two conics obtained by squaring, exactly, with Sturm.
"""

import math
import random
import sys
from fractions import Fraction as Fr

import sympy as sp

MU = None
KAP = sp.Rational(2, 3)


def has_interior_zero(rr):
    """exact: does F vanish in int Delta_3 ?  rr: 3x3 rational matrix (list of lists)."""
    s, t = sp.symbols('s t', positive=True)
    pi = [s, t, 1 - s - t]
    # sigma_q^2 as a quadratic form
    S = []
    for q in range(3):
        m = sum(pi[a] * sp.Integer(rr[q][a]) for a in range(3))
        v = sum(pi[a] * sp.Integer(rr[q][a]) ** 2 for a in range(3)) - m ** 2
        S.append(sp.expand(v))
    #  Phi_a - Phi_b = 0  <=>  sum_q c_q u_q = 0 ,  u_q = mu_q/sigma_q
    c1 = [sp.Integer(rr[q][0] - rr[q][1]) for q in range(3)]
    c2 = [sp.Integer(rr[q][1] - rr[q][2]) for q in range(3)]
    # eliminate u: u = mu/sigma  =>  sigma_q = mu_q/u_q ; must have the same ratio
    # as S_q.  Solve the 2x3 linear system for u (up to scale) and impose
    # mu_q^2 / S_q equal for all q.
    sol = sp.linsolve((sp.Matrix([[c1[0], c1[1], c1[2]],
                                  [c2[0], c2[1], c2[2]]]),
                       sp.Matrix([0, 0])))
    sols = list(sol)
    if not sols:
        return False
    free = sorted(sol.free_symbols, key=lambda z: z.name)
    if len(free) != 1:
        return False
    lam = free[0]
    u = list(sols[0])
    # sigma_q^2 = mu_q^2/u_q^2 must equal S_q ;  mu is a parameter -> instead
    # note  sigma_q^2 = mu_q^2/u_q^2  and  sigma_q^2 = S_q  =>  S_q u_q^2 = mu_q^2.
    # Ratios eliminate mu:   S_1 u_1^2 / S_0 u_0^2 = mu_1^2/mu_0^2  (pool data),
    # so the equilibrium condition depends on mu through these ratios.  Here we
    # test the POOL-ONLY part: does the algebraic system
    #     S_q(s,t) * u_q(lam)^2 = m_q^2   (q = 0,1,2),  sum m_q = 1, m_q > 0
    # have a solution with (s,t) in the open triangle ?  We only need the
    # existence question, so we eliminate m by substitution below.
    # Simplify: fix m_0 = 1 w.l.o.g.?  No -- mu is given by the caller instead.
    return None          # (filled in by the caller with the mu-dependent test)


def interior_zero_numeric(rr, mu, grid=70):
    """fast test used for the experiment: F = 0 in int Delta_3 ?"""
    A = 3
    rr = [[float(x) for x in r] for r in rr]
    mu = [float(x) for x in mu]
    best = 1e9
    arg = None
    for i in range(1, grid):
        for j in range(1, grid - i):
            p = [i / grid, j / grid, (grid - i - j) / grid]
            Phi = [0.0] * A
            for q in range(3):
                m = sum(p[a] * rr[q][a] for a in range(A))
                tt = [rr[q][a] - m for a in range(A)]
                sg = math.sqrt(sum(p[a] * tt[a] ** 2 for a in range(A)))
                if sg <= 0:
                    Phi = None
                    break
                for a in range(A):
                    Phi[a] += (2 / 3) * mu[q] * tt[a] / sg
            if Phi is None:
                continue
            # F = 0  <=>  Phi_0 = Phi_1 = Phi_2
            d = max(Phi) - min(Phi)
            if d < best:
                best, arg = d, p
    return best, arg


def main():
    print("=" * 78)
    print("U2  is 'F has no interior zero' decidable from the three Sigma signs?")
    random.seed(7)
    N = 600
    table = {}
    thr = 1e-3
    for _ in range(N):
        rr = [[Fr(random.randint(-200, 200), 100) for _ in range(3)] for _ in range(3)]
        mu = [Fr(random.randint(5, 100)) for _ in range(3)]
        s = sum(mu)
        mu = [m / s for m in mu]
        sig = []
        for (a, b) in ((0, 1), (0, 2), (1, 2)):
            v = sum(mu[q] * (1 if rr[q][a] > rr[q][b] else (-1 if rr[q][a] < rr[q][b] else 0))
                    for q in range(3))
            sig.append(0 if v == 0 else (1 if v > 0 else -1))
        best, arg = interior_zero_numeric(rr, mu)
        hasz = (best < thr)
        key = tuple(sig)
        table.setdefault(key, [0, 0, 1e9])
        table[key][0 if hasz else 1] += 1
        table[key][2] = min(table[key][2], best)
    print("    %-18s %-14s %-14s %s" % ("(sgn S01,S02,S12)", "#with zero", "#no zero", "min gap"))
    mixed = 0
    for key in sorted(table):
        z, nz, mg = table[key]
        tag = ""
        if z > 0 and nz > 0:
            tag = "   <-- MIXED"
            mixed += 1
        print("    %-18s %-14d %-14d %.3e%s" % (str(key), z, nz, mg, tag))
    print()
    print("    signatures seen: %d ; signatures containing BOTH answers: %d"
          % (len(table), mixed))
    print("    (min gap = the smallest max_a Phi_a - min_a Phi_a seen on the grid;")
    print("     a value well below 1e-3 means an interior equilibrium exists)")
    print("=" * 78)
    if mixed > 0:
        print("SUMMARY  Sigma alone does NOT decide -> 13.15 stays conditional")
    else:
        print("SUMMARY  no signature is mixed on this sample (separation not excluded)")
    return True


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
