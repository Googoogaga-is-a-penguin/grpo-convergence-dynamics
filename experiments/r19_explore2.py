#!/usr/bin/env python3
"""R19 exploration 2: the equilibrium system in the e_1 chart, symbolically.

F = 0  <=>  Phi_0 = Phi_1 = Phi_2  <=>  A = B = 0   with
    A = sum_q mu_q Delta_{q,0}/D_q ,  B = sum_q mu_q Delta_{q,2}/D_q ,
    D_q = sqrt(Q_q),  Q_q = s_q^2 - eps*barD_q^2  (affine in eps!)

A = B = 0 are two LINEAR equations for beta_q = 1/D_q > 0, so
    beta  is proportional to  c = (mu_q Delta_{q,0}) x (mu_q Delta_{q,2})
hence  D_q  is proportional to  ct_q = 1/c_q  and
    Q_1 = r12 Q_2 ,  Q_3 = r32 Q_2 ,   r12 = ct_1^2/ct_2^2, r32 = ct_3^2/ct_2^2 .
Both are AFFINE in eps => solve each for eps and equate.
"""

import sys
from fractions import Fraction as Fr

import sympy as sp

u, e = sp.symbols('u eps', real=True)
MU = [sp.Rational(1, 2), sp.Rational(3, 10), sp.Rational(1, 5)]
D0 = [[Fr(-2), Fr(-1)], [Fr(1), Fr(2)], [Fr(10), Fr(-10)]]


def data(D):
    D = [[sp.Rational(x.numerator, x.denominator) if isinstance(x, Fr) else sp.nsimplify(x) for x in row]
         for row in D]
    return D


def Qs(D):
    """Q_q = s_q^2 - eps*barD_q^2 as affine expressions in eps (coefficients in u)."""
    out = []
    for q in range(3):
        d0, d2 = D[q]
        s2 = u * d0 ** 2 + (1 - u) * d2 ** 2
        bD = u * d0 + (1 - u) * d2
        out.append(sp.expand(s2 - e * sp.expand(bD ** 2)))
    return out


def cross(D):
    uq = [MU[q] * D[q][0] for q in range(3)]
    wq = [MU[q] * D[q][1] for q in range(3)]
    c1 = uq[1] * wq[2] - uq[2] * wq[1]
    c2 = uq[2] * wq[0] - uq[0] * wq[2]
    c3 = uq[0] * wq[1] - uq[1] * wq[0]
    return [sp.nsimplify(sp.expand(x)) for x in (c1, c2, c3)]


def main():
    D = data(D0)
    c = cross(D)
    print("c = (mu_q D_{q,0}) x (mu_q D_{q,2}) =", c)
    print("  all same sign:", all(x < 0 for x in c))
    ct = [sp.Rational(1, 1) / x for x in c]          # ct_q = 1/c_q  (>0 ray)
    # normalise ct so that ct_2 = 3 (cosmetic)
    sc = sp.Rational(3, 1) / ct[1]
    ct = [sp.nsimplify(x * sc) for x in ct]
    print("  ct = (1/c_q) normalised to ct_2=3 :", ct)
    r12 = sp.nsimplify(ct[0] ** 2 / ct[1] ** 2)
    r32 = sp.nsimplify(ct[2] ** 2 / ct[1] ** 2)
    print("  r12 = ct_1^2/ct_2^2 =", r12, "   r32 = ct_3^2/ct_2^2 =", r32)

    Q = Qs(D)
    for q in range(3):
        print("  Q_%d = %s" % (q + 1, sp.expand(Q[q])))

    # affine in eps: Q_q = q0_q(u) - eps*q1_q(u)
    def ab(Qq):
        p = sp.Poly(sp.expand(Qq), e)
        return sp.expand(p.coeff_monomial(1)), sp.expand(-p.coeff_monomial(e))
    a1, b1 = ab(Q[0])
    a2, b2 = ab(Q[1])
    a3, b3 = ab(Q[2])
    # Q_1 = r12 Q_2   ->  a1 - eps b1 = r12(a2 - eps b2)
    N1 = sp.expand(a1 - r12 * a2)
    D1 = sp.expand(b1 - r12 * b2)
    N3 = sp.expand(a3 - r32 * a2)
    D3 = sp.expand(b3 - r32 * b2)
    print("  eq1: eps = N1/D1 with N1 = %s , D1 = %s" % (N1, D1))
    print("  eq2: eps = N3/D3 with N3 = %s , D3 = %s" % (N3, D3))
    for nm, expr in (("N1", N1), ("D1", D1), ("N3", N3), ("D3", D3)):
        print("     %s factored: %s" % (nm, sp.factor(expr)))

    P = sp.expand(N1 * D3 - N3 * D1)
    print("  P(u) = N1 D3 - N3 D1 =", sp.factor(P))
    print("  P(1) =", sp.simplify(P.subs(u, 1)))
    Qp = sp.simplify(sp.cancel(P / (1 - u)))
    print("  Q~(u) = P/(1-u) =", sp.expand(Qp))
    print("  discriminant of Q~ :", sp.factor(sp.discriminant(sp.Poly(Qp, u))))
    print("  roots of Q~ :", [sp.nsimplify(r) for r in sp.Poly(Qp, u).nroots()])
    print("  count_roots in (0,1) of P :", sp.Poly(P, u).count_roots(0, 1))
    print("  count_roots in (0,1) of Q~:", sp.Poly(Qp, u).count_roots(0, 1))
    print("  count_roots in (91/102,1) of Q~:",
          sp.Poly(Qp, u).count_roots(sp.Rational(91, 102), 1))
    # where is eps1(u) in (0,1)?
    print("  N1 root (u>91/102 needed):", sp.solve(N1, u), "  D1 roots:", sp.solve(D1, u))
    print("  N3 root:", sp.solve(N3, u), "  D3 roots:", sp.solve(D3, u))
    # eps on the candidate window
    for uu in (sp.Rational(91, 102), sp.Rational(19, 20), sp.Rational(99, 100),
               sp.Rational(999, 1000), sp.Rational(1)):
        print("    u=%s: eps1=%s eps3=%s" % (uu, sp.nsimplify(N1.subs(u, uu) / D1.subs(u, uu)),
                                            sp.nsimplify(N3.subs(u, uu) / D3.subs(u, uu))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
