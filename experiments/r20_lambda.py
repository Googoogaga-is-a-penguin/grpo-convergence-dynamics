#!/usr/bin/env python3
"""R20 / review-r10 item 2 : Lambda at the corner of the 120-degree pool.

    python3 experiments/r20_lambda.py      # exits 0 iff every check passes

WHAT WAS WRONG (review-r10 sec.3)
  report:977 / proof/13:669 wrote   "Lambda|_{eps=1/16} = 8.3312e-3 * y_2 + O(y_2^2)".
  But Lambda is the eps = 0 radial exponent (h_b depends on y only, through s_q(y)),
  so "Lambda|_{eps=1/16}" is meaningless, and the coefficient is wrong by ~90x.
  The true expansion is  Lambda(y_2) = (3/4) y_2 + O(y_2^2) ,  Lambda(1/128) = 0.0057894,
  and the EXACT radial rate  -d log(eps)/d tau  at eps = 1/16 has slope 0.72618.

WHY IT MATTERS (the trap)
  The corner trap of Lemma 13.24 needs an EXACT sign:  dot eps <= 0 on
  {eps = 1/16, y_2 <= 1/128}.  With  dot eps = -eps^{3/2} Lambda + O(eps^{5/2}),
  at y_2 = 1/128 the main term is 9.1e-5 while the remainder bound is 2.4e-4:
  the expansion does NOT close the sign.  Fix: put the SAME rational interval
  arithmetic directly on the exact quantity
      Lambda_exact(eps,y_2) := -eps^{-3/2} dot eps   (a closed form, no expansion)
  and prove  Lambda_exact(eps,y_2) / y_2 >= c > 0  on the whole box.

Sections
  A  the exact closed form of Lambda_exact (sympy, verified against the definition)
  B  the expansion: Lambda(0,y_2) = (3/4) y_2 + O(y_2^2), Lambda(1/128), the slope at 1/16
  C  rational interval certificate:  Lambda_exact / y_2 >= c > 0 on [0,1/16] x (0,1/128]
     hence  dot eps <= -c eps^{3/2} y_2 <= 0  (the trap, with NO expansion error)
"""

import math
import sys
from fractions import Fraction as Fr

import sympy as sp

MU = [Fr(1, 2), Fr(3, 10), Fr(1, 5)]
MU_S = [sp.Rational(1, 2), sp.Rational(3, 10), sp.Rational(1, 5)]
KAP = Fr(2, 3)
# 120-degree pool, vertex e_0:  r_1=(1,-1,0), r_2=(0,1,-1), r_3=(-10,0,10)
# Delta_{q,b} = r_q(0) - r_q(b),  b in {1,2}
D0 = [[Fr(2), Fr(1)],
      [Fr(-1), Fr(1)],
      [Fr(-10), Fr(-20)]]


# ------------------------------------------------------------------ interval arithmetic
class Iv:
    __slots__ = ('lo', 'hi')

    def __init__(self, lo, hi=None):
        if hi is None:
            hi = lo
        self.lo, self.hi = (lo, hi) if lo <= hi else (hi, lo)

    def __add__(self, o):
        o = o if isinstance(o, Iv) else Iv(o)
        return Iv(self.lo + o.lo, self.hi + o.hi)

    __radd__ = __add__

    def __neg__(self):
        return Iv(-self.hi, -self.lo)

    def __sub__(self, o):
        o = o if isinstance(o, Iv) else Iv(o)
        return Iv(self.lo - o.hi, self.hi - o.lo)

    def __rsub__(self, o):
        return Iv(o) - self

    def __mul__(self, o):
        o = o if isinstance(o, Iv) else Iv(o)
        p = (self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi)
        return Iv(min(p), max(p))

    __rmul__ = __mul__

    def inv(self):
        if self.lo <= 0 <= self.hi:
            raise ZeroDivisionError("straddles 0: %s" % (self,))
        return Iv(1 / self.hi, 1 / self.lo)

    def __truediv__(self, o):
        return self * (o if isinstance(o, Iv) else Iv(o)).inv()

    def __rtruediv__(self, o):
        return Iv(o) * self.inv()

    def __pow__(self, k):
        r = Iv(Fr(1))
        for _ in range(k):
            r = r * self
        return r

    def __repr__(self):
        return "[%.12f,%.12f]" % (float(self.lo), float(self.hi))


def sqrt_iv(x, prec=24):
    if x.lo < 0:
        raise ValueError("sqrt of %s" % (x,))

    def lo(q):
        m, n = q.numerator, q.denominator
        return Fr(math.isqrt(m * n * 10 ** (2 * prec)), n * 10 ** prec)

    def hi(q):
        m, n = q.numerator, q.denominator
        return Fr(math.isqrt(m * n * 10 ** (2 * prec)) + 1, n * 10 ** prec)

    return Iv(lo(x.lo), hi(x.hi))


# ------------------------------------------------------------------ A : the closed form
def build():
    e, y = sp.symbols('eps y', positive=True)
    Ds = sp.symbols('d11 d12 d21 d22 d31 d32', real=True)
    base = [(Ds[0], Ds[1]), (Ds[2], Ds[3]), (Ds[4], Ds[5])]
    # e_0 chart: pi = (1-eps, eps*y, eps*(1-y)) ; Delta_{q,1}, Delta_{q,2}
    pi = [1 - e, e * y, e * (1 - y)]
    rv = [[0, -base[q][0], -base[q][1]] for q in range(3)]      # r_q(0)=0 WLOG
    Phi = []
    for c in range(3):
        ex = 0
        for q in range(3):
            m = sum(pi[k] * rv[q][k] for k in range(3))
            sg = sp.sqrt(sp.expand(sum(pi[k] * (rv[q][k] - m) ** 2 for k in range(3))))
            ex += MU_S[q] * (rv[q][c] - m) / sg
        Phi.append(sp.Rational(2, 3) * ex)
    M = sp.expand(sum(pi[c] ** 2 * Phi[c] for c in range(3)))
    dpi0 = sp.expand(pi[0] * (pi[0] * Phi[0] - M))
    lam = sp.simplify(dpi0 / e ** sp.Rational(3, 2))     # -dot eps/eps^{3/2}
    return e, y, Ds, lam


def closed_form(e, y, D):
    """-dot eps / eps^{3/2} in the e_0 chart, as an explicit algebraic expression.

    Derived from  dot pi_0 = pi_0 (pi_0 Phi_0 - <pi^2,Phi>)  with
        sigma_q = sqrt(eps) D_q ,  D_q^2 = w a_q^2 + uv d_q^2  (w = 1-eps, uv = y(1-y))
        a_q = y Delta_{q,1} + (1-y) Delta_{q,2} ,  d_q = Delta_{q,1}-Delta_{q,2},
    giving   dot pi_0 = (1-eps) eps^{3/2} kappa_G sum_q mu_q P_q / D_q ,
        P_q = y(1+y) Delta_{q,1} + (1-y)(2-y) Delta_{q,2} - eps a_q (1 + y^2 + (1-y)^2).
    """
    v = 1 - y
    tot = 0
    for q in range(3):
        d1, d2 = D[q]
        T = y * (1 + y) * d1 + v * (1 + v) * d2
        a = y * d1 + v * d2
        Q = (1 - e) * a * a + y * v * (d1 - d2) ** 2
        tot += sp.Rational(MU_S[q]) * (T - e * a * (1 + y * y + v * v)) / sp.sqrt(Q)
    return (1 - e) * sp.Rational(2, 3) * tot


def sectionA():
    print("=" * 78)
    print("A.  exact closed form of  Lambda_exact = -eps^{-3/2} dot eps   (sympy)")
    e, y, Ds, lam = build()
    cf = closed_form(e, y, [(Ds[0], Ds[1]), (Ds[2], Ds[3]), (Ds[4], Ds[5])])
    print("    closed form minus the definition  =", sp.simplify(lam - cf))
    ok = sp.simplify(lam - cf) == 0
    # numeric cross-check with the symbolic definition at a few points
    lamf = sp.lambdify((e, y, Ds[0], Ds[1], Ds[2], Ds[3], Ds[4], Ds[5]), cf, 'numpy')
    lamd = sp.lambdify((e, y, Ds[0], Ds[1], Ds[2], Ds[3], Ds[4], Ds[5]), lam, 'numpy')
    worst = 0.0
    for ev in (1e-3, 1e-2, 1e-1):
        for yv in (0.2, 0.5, 0.8):
            a = float(lamf(ev, yv, *[float(x) for row in D0 for x in row]))
            b = float(lamd(ev, yv, *[float(x) for row in D0 for x in row]))
            worst = max(worst, abs(a - b) / max(1e-30, abs(b)))
    print("    max relative deviation (closed form vs definition, 9 points) = %.2e" % worst)
    return ok and worst < 1e-10


# ------------------------------------------------------------------ B : the expansion
def sectionB():
    print("-" * 78)
    print("B.  the expansion at the corner  y_2 -> 0  (eps -> 0 first)")
    e, y = sp.symbols('eps y', positive=True)
    D = [(sp.Integer(2), sp.Integer(1)), (sp.Integer(-1), sp.Integer(1)),
         (sp.Integer(-10), sp.Integer(-20))]
    cf = closed_form(e, y, D)
    y2 = sp.symbols('y2', positive=True)
    lam0 = sp.simplify(cf.subs(e, 0).subs(y, 1 - y2))     # corner is y_2 -> 0, i.e. y -> 1
    ser = sp.series(lam0, y2, 0, 3).removeO()
    print("    Lambda_{eps=0} expanded at y_2=0 :", sp.expand(ser))
    c1 = sp.simplify(sp.diff(lam0, y2).subs(y2, 0))
    print("    dLambda/dy_2 at y_2=0 :", c1, "=", float(c1), "   (review says 3/4)")
    val = sp.simplify(lam0.subs(y2, sp.Rational(1, 128)))
    print("    Lambda(y_2=1/128) =", "%.7f" % float(val), "   (review says 0.0057894)")
    # exact radial rate at eps = 1/16 : slope in y_2 at y_2 = 0
    cf2 = sp.simplify(cf.subs(y, 1 - y2))
    slope = sp.simplify(sp.diff(cf2, y2).subs({e: sp.Rational(1, 16), y2: 0}))
    print("    d/dy_2 Lambda_exact(1/16,y_2)|_{y_2=0} = %.8f   (review says 0.72618)"
          % float(slope))
    return (abs(float(c1) - 0.75) < 1e-12 and abs(float(val) - 0.0057894) < 2e-6
            and abs(float(slope) - 0.72618) < 1e-4)


# ------------------------------------------------------------------ C : the certificate
def lam_ex_iv(eps, y2, D):
    """interval enclosure of Lambda_exact at one box; y2 is the box in y_2 = pi_2/eps,
    and internally y = 1 - y_2 (the chart coordinate y = y_1)."""
    y = Iv(Fr(1)) - y2
    one_minus_y = y2
    one_minus_e = Iv(Fr(1)) - eps
    tot = Iv(Fr(0))
    for q in range(3):
        d1, d2 = D[q]
        T = y * (Iv(Fr(1)) + y) * d1 + one_minus_y * (Iv(Fr(1)) + one_minus_y) * d2
        a = y * d1 + one_minus_y * d2
        Q = one_minus_e * a * a + y * one_minus_y * (d1 - d2) ** 2
        tot = tot + MU[q] * ((T - eps * a * (Iv(Fr(1)) + y * y + one_minus_y * one_minus_y))
                             / sqrt_iv(Q))
    return (Iv(Fr(1)) - eps) * KAP * tot


# ---------- C : the rationalised quotient  Lambda_exact / y_2  (no cancellation) ----------
def iv_expr(e, env):
    if e.is_Number:
        return Iv(Fr(int(e.p), int(e.q)))
    if e.is_Symbol:
        return env[e]
    if e.func == sp.Add:
        acc = Iv(Fr(0))
        for a in e.args:
            acc = acc + iv_expr(a, env)
        return acc
    if e.func == sp.Mul:
        acc = Iv(Fr(1))
        for a in e.args:
            acc = acc * iv_expr(a, env)
        return acc
    if e.func == sp.Pow:
        b, ex = e.args
        if ex.is_Integer:
            base = iv_expr(b, env)
            r = Iv(Fr(1))
            for _ in range(abs(int(ex))):
                r = r * base
            return r if ex > 0 else r.inv()
        if ex == sp.Rational(1, 2):
            return sqrt_iv(iv_expr(b, env))
        raise ValueError('pow %s' % ex)
    if e.func == sp.sqrt:
        return sqrt_iv(iv_expr(e.args[0], env))
    raise ValueError('node %s' % e.func)


def quotient_pieces(q):
    """poly_q(y_2; eps) = (P_q^2 - Rt_q^2 Q_q)/y_2  and the pieces, symbolically.

    Rt_q := 2 sqrt(1-eps) sgn(Delta_{q,1}) is the residue (sum_q mu_q Rt_q = 0 because
    sum_q mu_q sgn(Delta_{q,1}) = Sigma_{01} = 0).  Then each bracket
        P_q/D_q - Rt_q  =  (P_q^2 - Rt_q^2 Q_q) / (D_q (P_q + Rt_q D_q))
    vanishes at y_2 = 0, and dividing by y_2 leaves no cancellation."""
    y2, eps = sp.symbols('y2 eps', positive=True)
    d1, d2 = sp.symbols('d1 d2', real=True)
    y = 1 - y2
    P = sp.expand(y * (1 + y) * d1 + y2 * (1 + y2) * d2
                  - eps * (y * d1 + y2 * d2) * (1 + y * y + y2 * y2))
    Q = sp.expand((1 - eps) * (y * d1 + y2 * d2) ** 2 + y * y2 * (d1 - d2) ** 2)
    Rt2 = 4 * (1 - eps)                        # Rt_q^2 = 4(1-eps)
    num = sp.expand(P ** 2 - Rt2 * Q)
    quo, rem = sp.div(sp.Poly(num, y2), sp.Poly(y2, y2))
    assert sp.simplify(rem.as_expr()) == 0, rem
    return sp.expand(quo.as_expr()), (y2, eps, d1, d2), P, Q, Rt2


def sectionC(ny=32, ne=4):
    print("-" * 78)
    print("C.  rationalised certificate   Lambda_exact = y_2 * (Lambda_exact/y_2)")
    print("    Lambda_exact/y_2 = kappa_G (1-eps) sum_q mu_q poly_q / (D_q (P_q + Rt_q D_q))")
    print("    (residue subtracted: Rt_q = 2 sqrt(1-eps) sgn Delta_{q,1}, sum mu_q Rt_q = 0)")
    pieces = [quotient_pieces(q) for q in range(3)]
    D = [[Fr(2), Fr(1)], [Fr(-1), Fr(1)], [Fr(-10), Fr(-20)]]
    y2s_, eps_sym, d1_sym, d2_sym = pieces[0][1]
    for q in range(3):
        pcs = sp.Poly(pieces[q][0], y2s_)
        c0 = sp.simplify(pcs.eval({y2s_: 0}).subs({eps_sym: 0, d1_sym: D[q][0],
                                                   d2_sym: D[q][1]}))
        print("    poly_%d : degree %d in y_2 , %d terms ; value at (eps,y_2)=(0,0) = %s"
              % (q + 1, pcs.degree(), len(pcs.terms()), c0))
    # float sanity check of the quotient identity
    import random
    rng = random.Random(3)
    wors = 0.0
    for _ in range(20):
        ev = rng.uniform(0.0, 1 / 16)
        yv = rng.uniform(0.0, 1 / 128)
        tot = 0.0
        for q in range(3):
            poly, syms, P, Q, Rt2 = pieces[q]
            y2s, epss, d1s, d2s = syms
            sub = {epss: ev, d1s: float(D[q][0]), d2s: float(D[q][1])}
            pel = float(poly.subs(sub).subs(y2s, yv))
            Pel = float(P.subs(sub).subs(y2s, yv))
            Qel = float(Q.subs(sub).subs(y2s, yv))
            Rt = 2 * (1 - ev) ** 0.5 * (1 if D[q][0] > 0 else -1)
            tot += float(MU[q]) * pel / ((Qel ** 0.5) * (Pel + Rt * Qel ** 0.5))
        approx = float(KAP) * (1 - ev) * tot
        Dv = [[Iv(D[q][0]), Iv(D[q][1])] for q in range(3)]
        exact = lam_ex_iv(Iv(Fr(ev).limit_denominator(10 ** 9)),
                          Iv(Fr(yv).limit_denominator(10 ** 9)), Dv)
        if abs(yv) > 1e-12:
            ref = float(exact.lo) / yv
            wors = max(wors, abs(approx - ref) / max(1e-9, abs(ref)))
    print("    quotient identity, max relative deviation (20 points) = %.2e" % wors)
    EMAX, YMAX = Fr(1, 16), Fr(1, 128)
    worst = None
    arg = None
    zero_ok = True
    for i in range(ne):
        e0, e1 = EMAX * Fr(i, ne), EMAX * Fr(i + 1, ne)
        for j in range(ny):
            y0, y1 = YMAX * Fr(j, ny), YMAX * Fr(j + 1, ny)
            epsI = Iv(e0, e1)
            y2I = Iv(y0, y1)
            tot = Iv(Fr(0))
            bad = False
            for q in range(3):
                poly, syms, P, Q, Rt2 = pieces[q]
                y2s, epss, d1s, d2s = syms
                env = {y2s: y2I, epss: epsI, d1s: Iv(D[q][0]), d2s: Iv(D[q][1])}
                polyI = iv_expr(poly, env)
                PI = iv_expr(P, env)
                QI = iv_expr(Q, env)
                DI = sqrt_iv(QI)
                RtI = Iv(Fr(2)) * sqrt_iv(Iv(Fr(1)) - epsI) * (1 if D[q][0] > 0 else -1)
                den = DI * (PI + RtI * DI)
                if not (den.lo > 0 or den.hi < 0):      # the sign may be either; only 0 is bad
                    bad = True
                tot = tot + MU[q] * (polyI / den)
            if bad:
                print("    *** denominator not positive in box eps[%.4f,%.4f] y2[%.2e,%.2e]"
                      % (float(e0), float(e1), float(y0), float(y1)))
                return False
            val = KAP * (Iv(Fr(1)) - epsI) * tot      # = Lambda_exact / y_2
            if worst is None or val.lo < worst:
                worst, arg = val.lo, (e0, e1, y0, y1)
    print("    min over %d x %d boxes of  Lambda_exact/y_2  = %.10f" % (ne, ny, float(worst)))
    print("    at eps in [%.5f,%.5f], y_2 in [%.3e,%.3e]"
          % (float(arg[0]), float(arg[1]), float(arg[2]), float(arg[3])))
    print("    => on the trap box  Lambda_exact >= c y_2 >= 0  with c = %.6f," % float(worst))
    print("       hence  dot eps = -eps^{3/2} Lambda_exact <= -c eps^{3/2} y_2 <= 0  (equality only at y_2=0)")
    return worst is not None and worst > 0


if __name__ == "__main__":
    okA = sectionA()
    okB = sectionB()
    okC = sectionC()
    print("=" * 78)
    print("  A exact closed form : %s" % okA)
    print("  B expansion         : %s" % okB)
    print("  C trap certificate  : %s" % okC)
    print("  (review-r10 said 3/4 = 0.75, Lambda(1/128) = 0.0057894, slope 0.72618)")
    sys.exit(0 if (okA and okB and okC) else 1)
