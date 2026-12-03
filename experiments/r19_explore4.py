#!/usr/bin/env python3
"""R19 exploration 4: over the ball  ||r-r0||_inf <= 1/200, what do the
ratio conditions  D_q |c_q| = lam  (q=1,2,3)  look like?

  c   = (mu_q D_{q,0}) x (mu_q D_{q,2})            (2-D cross product)
  Q_q = w a_q^2 + u v d_q^2 ,  w = 1-eps = pi_1
  a_q = u D_{q,0} + v D_{q,2} ,  d_q = D_{q,0}-D_{q,2}
  ratio conditions  <=>  Q_q c_q^2 = lam^2  (q=1,2,3)

Two linear equations in (w, uv):
     w*A1 + uv*B1 = 0 ,  w*A3 + uv*B3 = 0 ,
     A_q = c_q^2 a_q^2 - c_2^2 a_2^2 ,  B_q = c_q^2 d_q^2 - c_2^2 d_2^2 .
For a nonzero solution we need det(u) = A1 B3 - A3 B1 = 0; at such u the
implied radial coordinate is  w = -uv B1/A1  (must lie in (0,1)).

Prints, over random pools in the ball: the roots of det(u) in C, and the
implied w there.  Also prints the sign pattern of c (must be constant).
"""

import cmath
import random
import sys
from fractions import Fraction as Fr

import sympy as sp

MU = [0.5, 0.3, 0.2]
D0 = [[-2.0, -1.0], [1.0, 2.0], [10.0, -10.0]]
ETA = 1.0 / 200


def pool(rng=None, D=None):
    if D is not None:
        return D
    return [[D0[q][b] + rng.uniform(-2 * ETA, 2 * ETA) for b in range(2)] for q in range(3)]


def coeffs(DD):
    """returns c (3 floats), and for each q the pair (a2 coeffs [c0,c1,c2], d^2)."""
    uq = [MU[q] * DD[q][0] for q in range(3)]
    wq = [MU[q] * DD[q][1] for q in range(3)]
    c = [uq[1] * wq[2] - uq[2] * wq[1],
         uq[2] * wq[0] - uq[0] * wq[2],
         uq[0] * wq[1] - uq[1] * wq[0]]
    A = []
    d2 = []
    for q in range(3):
        d0, d2v = DD[q]
        # a_q = u d0 + (1-u) d2 = d2 + u (d0-d2)
        a0, a1 = d2v, d0 - d2v
        # a_q^2 = a0^2 + 2 a0 a1 u + a1^2 u^2
        A.append((a0 * a0, 2 * a0 * a1, a1 * a1))
        d2.append((d0 - d2v) ** 2)
    return c, A, d2


def detpoly(DD):
    c, A, d2 = coeffs(DD)
    c2 = [x * x for x in c]
    # A_q := c_q^2 a_q^2 - c_2^2 a_2^2
    Aq = [[c2[q] * A[q][k] - c2[1] * A[1][k] for k in range(3)] for q in (0, 2)]
    Bq = [c2[0] * d2[0] - c2[1] * d2[1], c2[2] * d2[2] - c2[1] * d2[1]]
    # det = A1*B3 - A3*B1
    return [Aq[0][k] * Bq[1] - Aq[1][k] * Bq[0] for k in range(3)], Aq, Bq


def roots_of(p):
    """real+complex roots of the quadratic p[0]+p[1]u+p[2]u^2."""
    a, b, cc = p[2], p[1], p[0]
    if abs(a) < 1e-14:
        if abs(b) < 1e-14:
            return []
        return [-cc / b]
    disc = b * b - 4 * a * cc
    if disc < 0:
        return [(-b + cmath.sqrt(disc)) / (2 * a), (-b - cmath.sqrt(disc)) / (2 * a)]
    s = disc ** 0.5
    return [(-b + s) / (2 * a), (-b - s) / (2 * a)]


def main():
    rng = random.Random(2024)
    print("=" * 78)
    print("base pool")
    DDb = pool(D=[row[:] for row in D0])
    p, Aq, Bq = detpoly(DDb)
    print("  det coeffs (u^0,u^1,u^2) = %s" % ["%.6f" % x for x in p])
    print("  det roots =", roots_of(p))
    c = coeffs(DDb)[0]
    print("  c = %s  (all negative: %s)" % (["%.5f" % x for x in c], all(x < 0 for x in c)))
    print("  A1 = %s  A3 = %s  B1 = %.4f B3 = %.4f" % (["%.4f" % x for x in Aq[0]],
                                                      ["%.4f" % x for x in Aq[1]], Bq[0], Bq[1]))
    print("-" * 78)
    print("ball sweep: 3000 pools")
    worst_Amax = 9e9
    negs = 0
    info = []
    for t in range(3000):
        DD = pool(rng)
        c, A, d2 = coeffs(DD)
        if not (all(x < 0 for x in c) or all(x > 0 for x in c)):
            negs += 1
        p, Aq, Bq = detpoly(DD)
        rr = roots_of(p)
        for u in rr:
            if abs(u.imag) > 1e-12:
                continue
            u = u.real
            if not (0 < u < 1):
                continue
            uv = u * (1 - u)
            A1 = Aq[0][0] + Aq[0][1] * u + Aq[0][2] * u * u
            A3 = Aq[1][0] + Aq[1][1] * u + Aq[1][2] * u * u
            # w = -uv*B1/A1 (from eq 1) and w = -uv*B3/A3 (eq 3)
            w1 = -uv * Bq[0] / A1 if abs(A1) > 1e-300 else float('inf')
            w3 = -uv * Bq[1] / A3 if abs(A3) > 1e-300 else float('inf')
            info.append((u, w1, w3, A1, A3))
            if (0 < w1 < 1) and (0 < w3 < 1):
                worst_Amax = min(worst_Amax, abs(A1) * 1e9)
    print("  pools with a sign change among the c_q : %d / 3000" % negs)
    print("  det-roots inside (0,1): %d" % len(info))
    if info:
        us = [x[0] for x in info]
        w1s = [x[1] for x in info]
        print("    u range      : [%.8f, %.8f]  (7/8 = %.8f)" % (min(us), max(us), 0.875))
        print("    w1 range     : [%.6g, %.6g]" % (min(w1s), max(w1s)))
        inwin = [x for x in info if 0 < x[1] < 1]
        print("    with w1 in (0,1): %d" % len(inwin))
        if inwin:
            print("      sample:", inwin[:5])
        # distance of w1 from [0,1]
        def dist(w):
            if 0 <= w <= 1:
                return 0.0
            return min(abs(w), abs(w - 1))
        print("    min distance of w1 to [0,1] : %.4g" % min(dist(x[1]) for x in info))
        print("    min |A1| over these roots   : %.4g" % min(abs(x[3]) for x in info))
    return 0


if __name__ == "__main__":
    sys.exit(main())
