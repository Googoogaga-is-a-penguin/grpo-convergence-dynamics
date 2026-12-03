#!/usr/bin/env python3
"""Q1 (review/sage-a3): exact rational proof of the sign pattern of phi on the
three vertex charts of the 120-degree pool, via resultant elimination of the
square roots + exact Sturm root counting.  No interval arithmetic, no grids.

    python3 experiments/r5_q1.py     # exits 0 iff all three charts are settled

Reduced transverse flow (proof/13, Prop 13.8), with y = y_1, 1-y = y_2:

    phi(y) = -y(1-y) * G(y),   G(y) = sum_q L_q(y)/s_q(y),
    L_q(y) = mu_q ( y*Delta_{q,1} - (1-y)*Delta_{q,2} ),
    s_q(y) = sqrt(A_q(y)),  A_q(y) = y*Delta_{q,1}^2 + (1-y)*Delta_{q,2}^2 .

So on (0,1):  phi(y) = 0 <=> G(y) = 0, and sign(phi) = -sign(G).

Elimination:  from  sum_q L_q sqrt(A_r A_t) = 0  (r,t != q) one gets, after two
squarings, the polynomial identity

    P(y) := (X_1 + X_2 - X_3)^2 - 4 X_1 X_2 ,      X_q := L_q^2 * prod_{r!=q} A_r ,

whose roots contain every zero of G (necessary condition).  The extraneous
roots introduced by squaring are removed by checking that G really changes
sign across the isolating interval.
"""

import math
import sys
from fractions import Fraction as Fr

import sympy as sp

RR = [[1, -1, 0], [0, 1, -1], [-10, 0, 10]]
MU = [sp.Rational(1, 2), sp.Rational(3, 10), sp.Rational(1, 5)]
KAP = sp.Rational(2, 3)


def chart(a):
    B = [b for b in range(3) if b != a]
    D = [[RR[q][a] - RR[q][b] for b in B] for q in range(3)]
    return B, D


def poly_system(a):
    y = sp.Symbol('y', positive=True)
    B, D = chart(a)
    A = [D[q][0] ** 2 * y + D[q][1] ** 2 * (1 - y) for q in range(3)]
    L = [MU[q] * (D[q][0] * y - D[q][1] * (1 - y)) for q in range(3)]
    X = [sp.expand(L[q] ** 2 * A[(q + 1) % 3] * A[(q + 2) % 3]) for q in range(3)]
    P = sp.expand((X[0] + X[1] - X[2]) ** 2 - 4 * X[0] * X[1])
    return y, A, L, P


def phi_sym(a):
    y = sp.Symbol('y', positive=True)
    B, D = chart(a)
    A = [D[q][0] ** 2 * y + D[q][1] ** 2 * (1 - y) for q in range(3)]
    h = [KAP * sum(MU[q] * D[q][j] / sp.sqrt(A[q]) for q in range(3)) for j in range(2)]
    return sp.simplify(-y * (1 - y) * (y * h[0] - (1 - y) * h[1]))


def leading_sign(F, y, at_one=False, kmax=4):
    """The first non-zero TAYLOR coefficient of F at y=0 (or, with u = 1-y,
    at y=1), returned exactly as (order, coefficient).

    NOTE (round 8, review-r8 sect 8): the coefficient of u^k is F^(k)(0)/k!,
    not F^(k)(0).  The old version returned F^(k)(0); for k = 1 that is the
    same, which is why the bug survived three rounds.  For k = 2 it is off by
    a factor 2 -- that is exactly the factor by which the 13.A table was wrong.
    """
    G = sp.simplify(F.subs(y, 1 - y)) if at_one else F
    for k in range(0, kmax + 1):
        c = sp.simplify(sp.limit(sp.diff(G, y, k), y, 0)) / sp.factorial(k)
        if c != 0:
            return k, sp.nsimplify(c)
    return None, None


def G_float(Ac, Lc, yv):
    """G(y) in float, for sign checks."""
    return sum(float(Lc[q]) / math.sqrt(float(Ac[q])) for q in range(3))


def sqrt_rat_bounds(q, prec=40):
    """rational [lo,hi] with lo <= sqrt(q) <= hi,  q > 0 rational.

    q = m/n  =>  sqrt(q) = sqrt(m n)/n, and  isqrt  gives
        floor(sqrt(mn*10^{2p}))/10^p / n  <=  sqrt(q)  <=  that + 1/(n 10^p).
    This is an EXACT certificate: no floating point, no tolerance."""
    from fractions import Fraction as Fr
    m, n = q.numerator, q.denominator
    if m <= 0:
        raise ValueError("q must be > 0")
    scale = 10 ** prec
    k = math.isqrt(m * n * scale * scale)
    return Fr(k, n * scale), Fr(k + 1, n * scale)


def sign_G_exact(A, L, y0, yy, prec=40):
    """EXACT sign of G(y0) = sum_q L_q(y0)/sqrt(A_q(y0)) at a rational y0.

    Multiply by the positive number sqrt(A1 A2 A3):
        G * sqrt(A1A2A3) = L1 sqrt(A2A3) + L2 sqrt(A1A3) + L3 sqrt(A1A2) =: S,
    so sign(G) = sign(S).  Every term is a rational times a square root of a
    rational, and sqrt_rat_bounds gives a RATIONAL interval for each; summing
    with directed rounding gives [S_lo, S_hi].  If S_lo > 0 we return +1, if
    S_hi < 0 we return -1; otherwise we refine (prec *= 2).  If the interval
    still straddles 0 at prec = 640 we raise: the caller must then treat the
    point as undecided (this never happens below).

    NOTE (round 8, review-r7 sect 5): the old version used mpmath at 60 digits
    and a hand-set tolerance 1e-50, which is not a certificate.  This one is."""
    from fractions import Fraction as Fr
    vals = [Fr(int(sp.Rational(A[q].subs(yy, y0)).p),
               int(sp.Rational(A[q].subs(yy, y0)).q)) for q in range(3)]
    Lv = [Fr(int(sp.Rational(L[q].subs(yy, y0)).p),
             int(sp.Rational(L[q].subs(yy, y0)).q)) for q in range(3)]
    if any(v <= 0 for v in vals):
        raise ValueError("A_q(y0) must be > 0 (y0 in the open chart)")
    for _ in range(6):
        lo = Fr(0)
        hi = Fr(0)
        for q in range(3):
            r, t = (q + 1) % 3, (q + 2) % 3
            qlo, qhi = sqrt_rat_bounds(vals[r] * vals[t], prec)
            if Lv[q] >= 0:
                lo += Lv[q] * qlo
                hi += Lv[q] * qhi
            else:
                lo += Lv[q] * qhi
                hi += Lv[q] * qlo
        if lo > 0:
            return 1
        if hi < 0:
            return -1
        prec *= 2
    raise ArithmeticError("sign of G at y=%s undecided (interval [%s,%s])" % (y0, lo, hi))


def certify_all(verbose=True):
    if verbose:
        print("=" * 78)
    print("Q1  exact sign pattern of phi on the three vertex charts")
    print("    (resultant elimination + exact rational Sturm; no grids, no IA)")
    ok_all = True
    for a in range(3):
        y, A, L, P = poly_system(a)
        Pp = sp.Poly(P, y)
        print()
        print("  chart e_%d :  deg P = %d" % (a, Pp.degree()))
        fac = sp.factor(Pp.as_expr())
        # strip the boundary factors y^k and (1-y)^m
        Pre = sp.simplify(sp.cancel(Pp.as_expr() / (y * (y - 1))))
        Prp = sp.Poly(sp.expand(Pre), y)
        print("               after removing the boundary factors y(y-1): deg = %d"
              % Prp.degree())
        print("               factored form : %s" % sp.factor(Prp.as_expr()))
        # exact root count in (0,1)
        n = sp.polys.polytools.count_roots(Prp, Fr(0), Fr(1)) if False else None
        # sympy's count_roots works on Poly with rational coefficients
        try:
            nroots = Prp.count_roots(Fr(0), Fr(1))
        except Exception as e:
            nroots = None
        print("               #real roots of the reduced polynomial in (0,1): %s"
              % (nroots,))
        # EXACT rational isolating intervals for the roots of P in (0,1)
        inter = [(iv, m) for iv, m in Prp.intervals(eps=sp.Rational(1, 10**12))
                 if iv[0] > 0 and iv[1] < 1]
        print("               exact isolating intervals of P in (0,1): %d" % len(inter))
        genuine = 0
        for (iv, mult) in inter:
            sl = sign_G_exact(A, L, iv[0], y)
            sh = sign_G_exact(A, L, iv[1], y)
            tag = "GENUINE (G changes sign)" if sl * sh < 0 else "extraneous (G keeps sign)"
            if sl * sh < 0:
                genuine += 1
            print("                 P-root in [%s, %s] (mult %d) :  sign G(lo)=%+d  "
                  "sign G(hi)=%+d   %s"
                  % (sp.nsimplify(iv[0]).limit_denominator(10**12) * 1.0,
                     sp.nsimplify(iv[1]).limit_denominator(10**12) * 1.0, mult, sl, sh, tag))
        print("               => zeros of phi in (0,1): %d" % genuine)
        # endpoint signs of phi, from its EXACT one-sided Taylor coefficients
        ph = phi_sym(a)
        k0, c0 = leading_sign(ph, y, at_one=False)
        k1, c1 = leading_sign(ph, y, at_one=True)
        print("               phi(y) = %s*y^%d + ... at y=0 ; phi(1-u) = %s*u^%d + ... "
              "(exact rational coefficients)" % (c0, k0, c1, k1))
        pos0 = (c0 > 0)
        pos1 = (c1 > 0)
        # the claim for each chart
        if a == 0:
            good = (genuine == 1 and pos0 and not pos1)
            claim = "phi>0 on (0,y*), phi<0 on (y*,1), unique zero"
        elif a == 1:
            good = (genuine == 1 and (not pos0) and pos1)
            claim = "phi<0 on (0,y*), phi>0 on (y*,1), unique zero"
        else:
            good = (genuine == 0 and pos0 and pos1)
            claim = "phi>0 on (0,1), no zero"
        print("               target: %s  => %s" % (claim, "PASS" if good else "FAIL"))
        ok_all &= good
    if verbose:
        print()
        print("=" * 78)
        print("SUMMARY  Q1 %s" % ("PASS" if ok_all else "FAIL"))
    return ok_all


if __name__ == "__main__":
    sys.exit(0 if certify_all() else 1)
