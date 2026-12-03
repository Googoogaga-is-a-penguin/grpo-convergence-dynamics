#!/usr/bin/env python3
"""R19 exploration 3: the (w, u*v) form of the ratio conditions.

KEY REARRANGEMENT.  With  w := 1-eps = pi_1,  v = 1-u,
    Q_q = s_q^2 - eps*barD_q^2 = w*barD_q^2 + u*v*(Delta_{q,0}-Delta_{q,2})^2
        = w*a_q^2 + u*v*d_q^2 ,     a_q = u D_{q,0}+v D_{q,2} ,  d_q = D_{q,0}-D_{q,2}
(uses s_q^2 = barD_q^2 + uv d_q^2).  So the two ratio conditions
    Q_1 = r12 Q_2 ,  Q_3 = r32 Q_2
are two LINEAR equations in (w, u*v):
    w*A_1 + uv*B_1 = 0 ,   w*A_3 + uv*B_3 = 0 ,
    A_q = a_q^2 - r_q2 a_2^2 ,  B_q = d_q^2 - r_q2 d_2^2   (polynomials in u).

Hence a solution exists only if  det = A_1 B_3 - A_3 B_1 = 0  or  (w,uv)=(0,0).
This script prints det(u) factored for the base pool, and its roots.
"""

import sys
from fractions import Fraction as Fr

import sympy as sp

u, e, w = sp.symbols('u eps w', real=True)
MU = [sp.Rational(1, 2), sp.Rational(3, 10), sp.Rational(1, 5)]
D0 = [[Fr(-2), Fr(-1)], [Fr(1), Fr(2)], [Fr(10), Fr(-10)]]


def s2(D, q):
    d0, d2 = D[q]
    return sp.expand(u * d0 ** 2 + (1 - u) * d2 ** 2)


def a_expr(D, q):
    d0, d2 = D[q]
    return sp.expand(u * d0 + (1 - u) * d2)


def cross(D):
    uq = [MU[q] * sp.nsimplify(D[q][0]) for q in range(3)]
    wq = [MU[q] * sp.nsimplify(D[q][1]) for q in range(3)]
    return [sp.expand(uq[1] * wq[2] - uq[2] * wq[1]),
            sp.expand(uq[2] * wq[0] - uq[0] * wq[2]),
            sp.expand(uq[0] * wq[1] - uq[1] * wq[0])]


def main():
    D = [[sp.Rational(x.numerator, x.denominator) for x in row] for row in D0]
    c = cross(D)
    ct = [sp.Rational(1, 1) / x for x in c]
    sc = sp.Rational(3, 1) / ct[1]
    ct = [sp.nsimplify(x * sc) for x in ct]
    r12 = sp.nsimplify(ct[0] ** 2 / ct[1] ** 2)
    r32 = sp.nsimplify(ct[2] ** 2 / ct[1] ** 2)
    print("c =", c, "  ct =", ct, "  r12 =", r12, " r32 =", r32)

    a = [a_expr(D, q) for q in range(3)]
    d = [sp.nsimplify(D[q][0] - D[q][1]) for q in range(3)]
    print("a_q =", a)
    print("d_q =", d)
    for q in range(3):
        print("  check s_q^2 = a_q^2+uv d_q^2 :",
              sp.simplify(s2(D, q) - sp.expand(a[q] ** 2 + u * (1 - u) * d[q] ** 2)))
        print("  check Q_q = w a_q^2+uv d_q^2 :",
              sp.simplify(sp.expand(s2(D, q) - e * a[q] ** 2
                                    - sp.expand(w * a[q] ** 2 + u * (1 - u) * d[q] ** 2))))

    A1 = sp.expand(a[0] ** 2 - r12 * a[1] ** 2)
    A3 = sp.expand(a[2] ** 2 - r32 * a[1] ** 2)
    B1 = sp.expand(d[0] ** 2 - r12 * d[1] ** 2)
    B3 = sp.expand(d[2] ** 2 - r32 * d[1] ** 2)
    print("A1 =", sp.factor(A1), "  B1 =", B1)
    print("A3 =", sp.factor(A3), "  B3 =", B3)
    det = sp.expand(A1 * B3 - A3 * B1)
    print("det(u) =", sp.factor(det))
    print("  roots:", sp.Poly(det, u).nroots() if det != 0 else "identically 0")
    for iv in [(0, 1), (sp.Rational(1, 100), sp.Rational(99, 100))]:
        print("  count_roots in %s : %s" % (iv, sp.Poly(det, u).count_roots(*iv)))
    print()
    print("  cross-check with the eps-elimination P(u):")
    N1 = sp.expand(sp.expand(s2(D, 0)) - r12 * sp.expand(s2(D, 1)))
    D1 = sp.expand(a[0] ** 2 - r12 * a[1] ** 2)
    N3 = sp.expand(sp.expand(s2(D, 2)) - r32 * sp.expand(s2(D, 1)))
    D3 = sp.expand(a[2] ** 2 - r32 * a[1] ** 2)
    P = sp.expand(N1 * D3 - N3 * D1)
    print("   P(u) =", sp.factor(P))
    print("   det/(P) =", sp.simplify(sp.cancel(det / P)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
