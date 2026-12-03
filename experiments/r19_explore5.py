#!/usr/bin/env python3
"""R19 exploration 5: the (t_q = c_q a_q) geometry and the final scalar XY.

FACTS (to be certified symbolically in the final script):
  t_q(u) := c_q a_q(u) = u c_q D_{q,0} + (1-u) c_q D_{q,2} ,  a_q = u D_{q,0}+v D_{q,2}
  (i)   sum_q mu_q t_q(u) = 0  for all u       [because c = (mu D_0) x (mu D_2)]
  (ii)  mu_1 = mu_2 + mu_3  =>  (1,-1,-1) in mu^perp, so the AFFINE LINE {t(u)}
        meets the LINE R(1,-1,-1) in exactly one point u_0:
              t_1(u_0) = -t_2(u_0) = -t_3(u_0)
        which is exactly the common root of A_1 = t_1^2-t_2^2 and A_3 = t_3^2-t_2^2.
  (iii) hence  A_1 = (t_1-t_2) * s1 * (u-u_0),  A_3 = (t_3+t_2) * s3 * (u-u_0)
        with s1, s3 the slopes of (t_1+t_2), (t_3-t_2).

Equilibrium => u in (0,1) with G(u) = A_1 |B_3| + A_3 |B_1| = 0 and A_1(u) > 0.
G = (u-u_0) * Ghat(u),  Ghat linear.  At its root u_1:
        A_1(u_1) = X Y / ghat_1^2 ,  X = -ghat_0 - u_0 ghat_1 , Y = al_0 ghat_1 - al_1 ghat_0
so  X Y < 0  for every pool in the ball  =>  no interior equilibrium.
"""

import random
import sys

import sympy as sp

MU = [sp.Rational(1, 2), sp.Rational(3, 10), sp.Rational(1, 5)]
D0 = [[sp.Integer(-2), sp.Integer(-1)], [sp.Integer(1), sp.Integer(2)],
      [sp.Integer(10), sp.Integer(-10)]]
ETA = sp.Rational(1, 200)


def symbolic_identities():
    print("=" * 78)
    print("(A) symbolic identities with SIX FREE Delta symbols")
    u = sp.symbols('u', real=True)
    Ds = sp.symbols('d10 d12 d20 d22 d30 d32', real=True)
    D = [[Ds[0], Ds[1]], [Ds[2], Ds[3]], [Ds[4], Ds[5]]]
    a = [sp.expand(u * D[q][0] + (1 - u) * D[q][1]) for q in range(3)]
    U = [MU[q] * D[q][0] for q in range(3)]
    W = [MU[q] * D[q][1] for q in range(3)]
    c = [sp.expand(U[1] * W[2] - U[2] * W[1]),
         sp.expand(U[2] * W[0] - U[0] * W[2]),
         sp.expand(U[0] * W[1] - U[1] * W[0])]
    t = [sp.expand(c[q] * a[q]) for q in range(3)]
    print("  (i)  sum_q mu_q t_q(u) =",
          sp.simplify(sum(MU[q] * t[q] for q in range(3))))

    s1 = sp.expand(t[0] + t[1])      # linear in u
    s3 = sp.expand(t[2] - t[1])
    print("  (ii) t_1+t_2 and t_3-t_2 proportional? ratio =",
          sp.simplify(sp.Poly(s1, u).coeff_monomial(u) / sp.Poly(s3, u).coeff_monomial(u)),
          " / constants ratio =",
          sp.simplify(sp.Poly(s1, u).coeff_monomial(1) / sp.Poly(s3, u).coeff_monomial(1)))
    k = sp.simplify(sp.Poly(s1, u).coeff_monomial(u) / sp.Poly(s3, u).coeff_monomial(u))
    print("      s1 - k*s3 =", sp.simplify(sp.expand(s1 - k * s3)))
    # u_0 from s1 = 0
    n0 = sp.simplify(-sp.Poly(s1, u).coeff_monomial(1))
    d0 = sp.simplify(sp.Poly(s1, u).coeff_monomial(u))
    u0 = sp.simplify(n0 / d0)
    print("      u_0 = %s" % u0)
    A1 = sp.expand(t[0] ** 2 - t[1] ** 2)
    A3 = sp.expand(t[2] ** 2 - t[1] ** 2)
    print("  (iii) A_1(u_0) =", sp.simplify(A1.subs(u, u0)))
    print("        A_3(u_0) =", sp.simplify(A3.subs(u, u0)))
    q1 = sp.simplify(sp.cancel(A1 / (t[0] + t[1])))
    q3 = sp.simplify(sp.cancel(A3 / (t[2] - t[1])))
    print("        A_1/(t_1+t_2) =", sp.expand(q1), "  [must equal t_1-t_2]")
    print("        A_3/(t_3-t_2) =", sp.expand(q3), "  [must equal t_3+t_2]")
    print("        check:", sp.simplify(q1 - (t[0] - t[1])), sp.simplify(q3 - (t[2] + t[1])))
    return None


def numeric_ball(npool=4000, seed=7):
    print("-" * 78)
    print("(B) numeric sweep over the ball, %d pools" % npool)
    rng = random.Random(seed)
    eta = 1.0 / 200
    worstXY = -1e300
    worst_gap = 1e300
    bad = 0
    for tr in range(npool):
        D = [[float(D0[q][b]) + rng.uniform(-2 * eta, 2 * eta) for b in range(2)] for q in range(3)]
        U = [MU[q] * D[q][0] for q in range(3)]
        W = [MU[q] * D[q][1] for q in range(3)]
        c = [U[1] * W[2] - U[2] * W[1], U[2] * W[0] - U[0] * W[2], U[0] * W[1] - U[1] * W[0]]
        if not all(x < 0 for x in c):
            bad += 1
            continue
        a = [[D[q][1], D[q][0] - D[q][1]] for q in range(3)]      # a_q = a0 + a1 u
        d = [D[q][0] - D[q][1] for q in range(3)]
        c2 = [x * x for x in c]
        Aq = [[c2[q] * (a[q][0] ** 2) - c2[1] * a[1][0] ** 2,
               c2[q] * (2 * a[q][0] * a[q][1]) - c2[1] * 2 * a[1][0] * a[1][1],
               c2[q] * (a[q][1] ** 2) - c2[1] * a[1][1] ** 2] for q in (0, 2)]
        B1 = c2[0] * d[0] ** 2 - c2[1] * d[1] ** 2
        B3 = c2[2] * d[2] ** 2 - c2[1] * d[1] ** 2
        # t_q
        def tq(q, uu):
            return c[q] * (a[q][0] + a[q][1] * uu)
        s1 = [tq(0, 0) + tq(1, 0), tq(0, 1) + tq(1, 1) - tq(0, 0) - tq(1, 0)]
        u0 = -s1[0] / s1[1]
        # exact factorisation check
        A1 = lambda uu: Aq[0][0] + Aq[0][1] * uu + Aq[0][2] * uu ** 2
        A3 = lambda uu: Aq[1][0] + Aq[1][1] * uu + Aq[1][2] * uu ** 2
        scaleA1 = max(1.0, abs(A1(u0)))
        gap = max(abs(A1(u0)), abs(A3(u0))) / max(1.0, abs(tq(0, u0)) ** 2)
        worst_gap = min(worst_gap, gap)
        # tildeA_1 = A_1/(u-u0) linear
        al1 = Aq[0][2]
        al0 = Aq[0][1] + u0 * Aq[0][2]
        be1 = Aq[1][2]
        be0 = Aq[1][1] + u0 * Aq[1][2]
        gh1 = al1 * B3 - be1 * B1
        gh0 = al0 * B3 - be0 * B1
        X = -gh0 - u0 * gh1
        Y = al0 * gh1 - al1 * gh0
        XY = X * Y
        worstXY = max(worstXY, XY)
        if XY >= 0:
            bad += 1
    print("  pools with c not all-negative      : %d" % bad)
    print("  max over the ball of X*Y           : %.6e   (need < 0)" % worstXY)
    print("  min shared-root residual |A(u_0)|/|t|^2 : %.3e" % worst_gap)
    return worstXY


if __name__ == "__main__":
    symbolic_identities()
    numeric_ball()
    print("=" * 78)
    sys.exit(0)
