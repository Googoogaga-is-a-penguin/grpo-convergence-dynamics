#!/usr/bin/env python3
"""R19 / O-5 CLOSURE : no interior equilibrium for every pool in the ball.

    python3 experiments/r19_equilibrium_cert.py      # exits 0 iff everything passes

THE TARGET (Theorem 13.26-full, part (i))
  For every reward pool r with ||r - r_0||_inf <= 1/200 (mu fixed, 120-degree pool)
  the GRPO flow has NO equilibrium in the open simplex int(Delta_3):
      F(theta) = 0  =>  F == 0 on the closure,  i.e. no interior critical point.

WHY NOT "Theta = Lambda_{e_1}/(1-y) <= -c_0"
  * at eps = 0 that statement is TRUE and is proved here (section 3, c_0 = 1/4);
  * but it is NOT sufficient: the EXACT radial exponent at fixed eps > 0 is
        Lambda_ex(eps,u) = (1-eps) kappa_G sum_q mu_q P_q / D_q ,
        P_q = u(1+u)D_{q,0}+v(1+v)D_{q,2}-eps*barD_q(1+u^2+v^2)
    and it CHANGES SIGN:  Lambda_ex(2350/2500, 23/100) = +2.3e-3 > 0  (section 4).
    So "Lambda < 0" cannot be the tool; and indeed the sign change is harmless,
    because an equilibrium needs more than dot eps = 0.

THE TOOL ACTUALLY USED (algebraic, exact, no interval sign guessing)
  e_1-chart:  pi = (eps u, 1-eps, eps v),  u+v=1,  eps = 1-pi_1,  w := 1-eps = pi_1.
  1. F = 0  <=>  Phi_0 = Phi_1 = Phi_2  <=>  A = B = 0,   A := sum mu_q D_{q,0}/D_q,
     B := sum mu_q D_{q,2}/D_q  (D_q = sigma_q/sqrt(eps) > 0).
  2. A = B = 0 are two linear equations for beta_q := 1/D_q > 0, hence
        beta = t * c ,  c := (mu_q D_{q,0}) x (mu_q D_{q,2})   (2-D cross product),
     so  c_q^2 Q_q = lam^2  for all q, with  Q_q = D_q^2 = s_q^2 - eps a_q^2
                                              = w a_q^2 + u v d_q^2 .
  3. Put  t_q := c_q a_q ,  so c_q^2 a_q^2 = t_q^2 and c_q^2 d_q^2 = (c_q d_q)^2.
     The three equations lam^2 = c_q^2 Q_q are LINEAR in (w, u v):
        w A_q + u v B_q = 0 ,  A_q := t_q^2 - t_2^2 ,  B_q := (c_q d_q)^2 - (c_2 d_2)^2 .
  4. GEOMETRY (the whole point).  sum_q mu_q t_q(u) == 0 identically, so {t(u)} is an
     affine line in the plane mu^perp; and mu_1 = mu_2 + mu_3 puts (1,-1,-1) in that
     plane. Hence the line {t(u)} meets R(1,-1,-1) in exactly one u_0, where
        t_1(u_0) = -t_2(u_0) = -t_3(u_0) ,  and then  A_1(u_0) = A_3(u_0) = 0 .
     Consequently  A_1 = (u-u_0) At_1 ,  A_3 = (u-u_0) At_3  with At_q LINEAR.
  5. B_1 < 0 < B_3 on the ball, so a solution needs A_1 > 0 > A_3 and
        G(u) := A_1 |B_3| + A_3 |B_1| = 0 ,  G = (u-u_0) Ghat(u).
     u = u_0 is impossible (A_1 = 0).  The other root u_1 of Ghat gives
        A_1(u_1) = X Y / ghat_1^2 ,  X = -(ghat_0 s_11 - s_10 ghat_1)/s_11 , Y = al_0 ghat_1 - al_1 ghat_0
     and the certificate is the SINGLE POLYNOMIAL INEQUALITY   X Y < 0  on the ball.
  6. (u,eps) in (0,1)^2 is the whole interior of the simplex, so (i) follows.

WHAT THE SCRIPT PRINTS
  section 1  the symbolic identities of steps 1-5 (exact, six free Delta symbols)
  section 2  the rigorous interval certificate for X Y < 0 over the ball
  section 3  the eps = 0 layer:  Theta(u) = Lambda_{e_1}(u)/(1-u) <= -1/4  (proved)
  section 4  the counterexample to "Lambda_ex < 0 everywhere in the chart"
  section 5  cross-checks (numeric residual of (A,B), comparison with the resultant route)
"""

import math
import sys
from fractions import Fraction as Fr

import sympy as sp

# ----------------------------------------------------------------- data
MU = [Fr(1, 2), Fr(3, 10), Fr(1, 5)]
MU_S = [sp.Rational(1, 2), sp.Rational(3, 10), sp.Rational(1, 5)]
KAP = Fr(2, 3)
# r_1=(1,-1,0), r_2=(0,1,-1), r_3=(-10,0,10) ; Delta_{q,b} = r_q(1) - r_q(b), b in {0,2}
D0 = [[Fr(-2), Fr(-1)],
      [Fr(1), Fr(2)],
      [Fr(10), Fr(-10)]]
ETA = Fr(1, 200)
DW = 2 * ETA                     # half-width of every Delta interval
SGN0 = [-1, +1, +1]              # sgn Delta_{q,0}, constant on the ball


# ----------------------------------------------------------------- interval arithmetic
class Iv:
    """outward-rounded rational intervals; sqrt via isqrt."""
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
            raise ZeroDivisionError("straddles 0: [%s,%s]" % (float(self.lo), float(self.hi)))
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
        return "[%.10f,%.10f]" % (float(self.lo), float(self.hi))

    def neg(self):
        return self.hi < 0

    def pos(self):
        return self.lo > 0


def sqrt_iv(x, prec=24):
    """outward-rounded sqrt of a nonneg rational interval."""
    if x.lo < 0:
        raise ValueError("sqrt of interval with negative part: %s" % (x,))

    def lo(q):
        m, n = q.numerator, q.denominator
        return Fr(math.isqrt(m * n * 10 ** (2 * prec)), n * 10 ** prec)

    def hi(q):
        m, n = q.numerator, q.denominator
        return Fr(math.isqrt(m * n * 10 ** (2 * prec)) + 1, n * 10 ** prec)

    return Iv(lo(x.lo), hi(x.hi))


# ----------------------------------------------------------------- section 1 : symbolic
def section1():
    print("=" * 78)
    print("SECTION 1   symbolic identities (exact; six free Delta symbols)")
    u, eps = sp.symbols('u eps', positive=True)
    w = 1 - eps
    v = 1 - u
    Ds = sp.symbols('d10 d12 d20 d22 d30 d32', real=True)
    D = [[Ds[0], Ds[1]], [Ds[2], Ds[3]], [Ds[4], Ds[5]]]
    ok = True

    # -- 1.0  sigma_q^2 = eps Q_q ,  Q_q = w a_q^2 + u v d_q^2
    print("  1.0  sigma_q^2 = eps*(w a_q^2 + u v d_q^2)   [a_q = u D_q0 + v D_q2]")
    for q in range(3):
        d0, d2 = D[q]
        a = u * d0 + v * d2
        s2 = u * d0 ** 2 + v * d2 ** 2
        Q = sp.expand(w * a ** 2 + u * v * (d0 - d2) ** 2)
        d = sp.simplify(s2 - eps * a ** 2 - Q)
        print("       q=%d : s_q^2 - eps a_q^2 - Q_q = %s" % (q + 1, d))
        ok &= (d == 0)
        d2x = sp.simplify(s2 - a ** 2 - u * v * (d0 - d2) ** 2)
        ok &= (d2x == 0)

    # -- 1.1  F = 0  <=>  A = B = 0   (Phi_0-Phi_1 = -kappa A, Phi_2-Phi_1 = -kappa B)
    print("  1.1  Phi_0-Phi_1 = -kappa A ,  Phi_2-Phi_1 = -kappa B")
    pi = [eps * u, 1 - eps, eps * v]
    rv = [[-D[q][0], 0, -D[q][1]] for q in range(3)]     # r_q(1)=0 WLOG
    Phi = []
    for c in range(3):
        ex = 0
        for q in range(3):
            m = sum(pi[k] * rv[q][k] for k in range(3))
            sg = sp.sqrt(sp.expand(sum(pi[k] * (rv[q][k] - m) ** 2 for k in range(3))))
            ex += MU_S[q] * (rv[q][c] - m) / sg
        Phi.append(sp.Rational(2, 3) * ex)
    for (cc, dq) in ((0, 0), (2, 1)):
        # sigma_q = sqrt(eps) D_q  ==>  sqrt(eps)(Phi_c - Phi_1) = -kappa sum_q mu_q D_qb/D_q
        target = -sp.Rational(2, 3) * sum(
            MU_S[q] * D[q][dq] / sp.sqrt(sp.expand(u * D[q][0] ** 2 + v * D[q][1] ** 2
                                                  - eps * (u * D[q][0] + v * D[q][1]) ** 2))
            for q in range(3))
        resid = sp.simplify(sp.expand(sp.sqrt(eps) * (Phi[cc] - Phi[1]) - target))
        print("       c=%d : sqrt(eps)(Phi_c-Phi_1) + kappa*A = %s" % (cc, resid))
        ok &= (resid == 0)

    # -- 1.2  t_q = c_q a_q :  sum mu t = 0 ;  t_1+t_2 = -(mu_3/mu_1)(t_3-t_2)
    print("  1.2  t_q := c_q a_q with c := (mu D_0) x (mu D_2)")
    U = [MU_S[q] * D[q][0] for q in range(3)]
    W = [MU_S[q] * D[q][1] for q in range(3)]
    c = [sp.expand(U[1] * W[2] - U[2] * W[1]),
         sp.expand(U[2] * W[0] - U[0] * W[2]),
         sp.expand(U[0] * W[1] - U[1] * W[0])]
    a = [sp.expand(u * D[q][0] + v * D[q][1]) for q in range(3)]
    t = [sp.expand(c[q] * a[q]) for q in range(3)]
    e1 = sp.simplify(sum(MU_S[q] * t[q] for q in range(3)))
    print("       sum_q mu_q t_q(u) = %s" % e1)
    ok &= (e1 == 0)
    s1 = sp.expand(t[0] + t[1])
    s3 = sp.expand(t[2] - t[1])
    ratio = sp.simplify(s1 / s3)
    expect = -MU_S[2] / MU_S[0]
    print("       (t_1+t_2)/(t_3-t_2) = %s   expected -(mu_3/mu_1) = %s" % (ratio, expect))
    ok &= (sp.simplify(ratio - expect) == 0)

    # -- 1.3  shared root u_0 and the factorisations
    print("  1.3  u_0 = root of (t_1+t_2);  A_1 = (u-u_0) At_1 , A_3 = (u-u_0) At_3")
    n0 = sp.simplify(-sp.Poly(s1, u).coeff_monomial(1))
    d0_ = sp.simplify(sp.Poly(s1, u).coeff_monomial(u))
    u0 = sp.simplify(n0 / d0_)
    A1 = sp.expand(t[0] ** 2 - t[1] ** 2)
    A3 = sp.expand(t[2] ** 2 - t[1] ** 2)
    print("       A_1(u_0) = %s   A_3(u_0) = %s" % (sp.simplify(A1.subs(u, u0)),
                                                   sp.simplify(A3.subs(u, u0))))
    ok &= (sp.simplify(A1.subs(u, u0)) == 0)
    ok &= (sp.simplify(A3.subs(u, u0)) == 0)
    At1 = sp.expand(sp.cancel(A1 / s1)) * d0_          # At_1 = (t_1-t_2) * slope_1
    At3 = sp.expand(sp.cancel(A3 / s3)) * sp.simplify(sp.Poly(s3, u).coeff_monomial(u))
    print("       At_1 = A_1/(u-u_0) = %s" % sp.expand(At1))
    print("       At_3 = A_3/(u-u_0) = %s" % sp.expand(At3))
    ok &= (sp.degree(sp.Poly(At1, u), u) == 1)
    ok &= (sp.degree(sp.Poly(At3, u), u) == 1)
    # cross-check: At_1 = (t_1-t_2)*slope_1
    ok &= (sp.simplify(At1 - (t[0] - t[1]) * d0_) == 0)
    sl3 = sp.simplify(sp.Poly(s3, u).coeff_monomial(u))
    ok &= (sp.simplify(At3 - (t[2] + t[1]) * sl3) == 0)

    # -- 1.4  Q_q = w a_q^2 + u v d_q^2  =>  lam^2 = c_q^2 Q_q  are linear in (w, uv)
    print("  1.4  the three equations lam^2 = c_q^2 Q_q are linear in (w, u v)")
    print("       w A_q + u v B_q = 0 with A_q = t_q^2-t_2^2, B_q = (c_q d_q)^2-(c_2 d_2)^2")
    for q in (0, 2):
        lhs = sp.expand(c[q] ** 2 * (w * a[q] ** 2 + u * v * (D[q][0] - D[q][1]) ** 2)
                        - c[1] ** 2 * (w * a[1] ** 2 + u * v * (D[1][0] - D[1][1]) ** 2))
        rhs = sp.expand(w * (t[q] ** 2 - t[1] ** 2)
                        + u * v * ((c[q] * (D[q][0] - D[q][1])) ** 2 - (c[1] * (D[1][0] - D[1][1])) ** 2))
        print("       q=%d : residual = %s" % (q + 1, sp.simplify(lhs - rhs)))
        ok &= (sp.simplify(lhs - rhs) == 0)

    # -- 1.5  the exact division (T^2 - R^2 s^2)/(1-u) is a polynomial  (R^2 = 4)
    print("  1.5  poly_q := (T_q^2 - 4 s_q^2)/(1-u) is a polynomial  (R_q = 2 sgn D_q0, R_q^2=4)")
    for q in range(3):
        d0, d2 = D[q]
        T = sp.expand(u * (1 + u) * d0 + v * (1 + v) * d2)
        s2 = sp.expand(u * d0 ** 2 + v * d2 ** 2)
        num = sp.expand(T ** 2 - 4 * s2)
        quo, rem = sp.div(sp.Poly(num, u), sp.Poly(1 - u, u))
        print("       q=%d : remainder = %s  quotient = %s" % (q + 1, sp.simplify(rem.as_expr()),
                                                               sp.expand(quo.as_expr())))
        ok &= (sp.simplify(rem.as_expr()) == 0)
    print("  SECTION 1 : %s" % ("ALL IDENTITIES OK" if ok else "*** FAILURE ***"))
    return ok


# ----------------------------------------------------------------- section 2 : certificate
def cert_iv(Div, mu=None):
    """interval enclosure of (c_q, B1, B3, s11, Xi) for one Delta-box."""
    mu = MU if mu is None else mu

    def D(q, b):
        return Div[(q, b)]

    U = [mu[q] * D(q, 0) for q in range(3)]
    W = [mu[q] * D(q, 1) for q in range(3)]
    c = [U[1] * W[2] - U[2] * W[1],
         U[2] * W[0] - U[0] * W[2],
         U[0] * W[1] - U[1] * W[0]]
    d = [D(q, 0) - D(q, 1) for q in range(3)]
    # t_q = c_q * a_q = c_q (D_q1 + u (D_q0-D_q1))  -> coefficients (t_q0, t_q1)
    t0 = [c[q] * D(q, 1) for q in range(3)]
    t1 = [c[q] * d[q] for q in range(3)]
    s10, s11 = t0[0] + t0[1], t1[0] + t1[1]           # t_1 + t_2
    s30, s31 = t0[2] - t0[1], t1[2] - t1[1]           # t_3 - t_2
    At10, At11 = (t0[0] - t0[1]) * s11, (t1[0] - t1[1]) * s11     # At_1
    At30, At31 = (t0[2] + t0[1]) * s31, (t1[2] + t1[1]) * s31     # At_3
    B = [c[q] ** 2 * d[q] ** 2 for q in range(3)]
    B1 = B[0] - B[1]
    B3 = B[2] - B[1]
    gh0 = At10 * B3 - At30 * B1
    gh1 = At11 * B3 - At31 * B1
    Xi = (gh0 * s11 - s10 * gh1) * (At10 * gh1 - At11 * gh0)
    return dict(c=c, B1=B1, B3=B3, s10=s10, s11=s11, gh0=gh0, gh1=gh1,
                At10=At10, At11=At11, At30=At30, At31=At31, Xi=Xi)


def section2(nsub=1):
    print("-" * 78)
    print("SECTION 2   rigorous certificate  X Y < 0  on the ball  (nsub^6 = %d boxes)"
          % nsub ** 6)
    per = [(2 * DW) / nsub]
    boxes = 0
    worst = None
    bad = []
    worstc = None
    worstB1 = None
    worstB3 = None
    worsts11 = None
    for i in range(nsub ** 6):
        idx = []
        k = i
        for _ in range(6):
            idx.append(k % nsub)
            k //= nsub
        Div = {}
        for q in range(3):
            for b, bb in ((0, 0), (1, 1)):
                base = D0[q][0 if bb == 0 else 1]
                lo = base - DW + idx[2 * q + bb] * (2 * DW / nsub)
                Div[(q, 0 if bb == 0 else 1)] = Iv(lo, lo + 2 * DW / nsub)
        r = cert_iv(Div)
        boxes += 1
        worstc = r['c'] if worstc is None else Iv(min(worstc.lo, max(x.hi for x in r['c'])),
                                                  max(max(x.hi for x in r['c']), worstc.hi))
        worstB1 = r['B1'] if worstB1 is None else Iv(min(worstB1.lo, r['B1'].lo), max(worstB1.hi, r['B1'].hi))
        worstB3 = r['B3'] if worstB3 is None else Iv(min(worstB3.lo, r['B3'].lo), max(worstB3.hi, r['B3'].hi))
        worsts11 = r['s11'] if worsts11 is None else Iv(min(worsts11.lo, r['s11'].lo), max(worsts11.hi, r['s11'].hi))
        if worst is None or r['Xi'].lo < worst:
            worst = r['Xi'].lo
        good = (all(x.neg() for x in r['c']) and r['B1'].neg() and r['B3'].pos()
                and r['s11'].pos() and r['Xi'].pos())
        if not good:
            bad.append((i, r))
    print("     boxes                    : %d" % boxes)
    print("     max over boxes of c_q    : %s   (need all < 0)" % worstc)
    print("     B_1 range                : %s   (need < 0)" % worstB1)
    print("     B_3 range                : %s   (need > 0)" % worstB3)
    print("     s_11 range               : %s   (need > 0)" % worsts11)
    print("     min over boxes of Xi     : %.10e   (need > 0;  Xi = -s_11 * X * Y)" % float(worst))
    print("     boxes failing            : %d" % len(bad))
    if bad:
        print("     first failure:", bad[0][0],
              {k: str(v) for k, v in bad[0][1].items() if k in ('c', 'B1', 'B3', 's11', 'Xi')})
    return (len(bad) == 0)


# ----------------------------------------------------------------- section 3 : Theta <= -c0
def poly_of_q(q):
    """poly_q(u) = (T_q^2 - 4 s_q^2)/(1-u) as an expression in u, d0, d2.

    R_q^2 = 4 is the only thing that enters, so the quotient is R-independent."""
    u = sp.symbols('u', positive=True)
    d0, d2 = sp.symbols('d0 d2', real=True)
    v = 1 - u
    T = sp.expand(u * (1 + u) * d0 + v * (1 + v) * d2)
    s2 = sp.expand(u * d0 ** 2 + v * d2 ** 2)
    num = sp.expand(T ** 2 - 4 * s2)
    quo, rem = sp.div(sp.Poly(num, u), sp.Poly(1 - u, u))
    assert sp.simplify(rem.as_expr()) == 0
    return sp.expand(quo.as_expr()), (u, d0, d2)


def ivpoly(expr, u_iv, d0_iv, d2_iv, R, syms):
    u, d0s, d2s = syms
    p = sp.Poly(expr, u)
    acc = Iv(Fr(0))
    for (k,), co in p.terms():
        civ = iv_expr(co, {d0s: d0_iv, d2s: d2_iv})
        acc = acc + civ * (u_iv ** k if k else Iv(Fr(1)))
    return acc


def iv_expr(e, env):
    if e.is_Number:
        return Iv(Fr(int(e.p), int(e.q)))
    if e.is_Symbol:
        return env[e]
    if e.func == sp.Add:
        s = Iv(Fr(0))
        for a in e.args:
            s = s + iv_expr(a, env)
        return s
    if e.func == sp.Mul:
        s = Iv(Fr(1))
        for a in e.args:
            s = s * iv_expr(a, env)
        return s
    if e.func == sp.Pow:
        b, ex = e.args
        if ex.is_Integer:
            base = iv_expr(b, env)
            r = Iv(Fr(1))
            for _ in range(abs(int(ex))):
                r = r * base
            return r if ex > 0 else r.inv()
        raise ValueError('pow %s' % ex)
    raise ValueError('node %s' % e.func)


def theta_iv(u_iv, Div, polys_, mode):
    """enclosure of Theta = Lambda_{e_1}/(1-u) in the rationalised form."""
    w = Iv(Fr(1)) - Iv(Fr(0))          # placeholder to keep style
    one_minus_u = Iv(Fr(1)) - u_iv
    tot = Iv(Fr(0))
    for q in range(3):
        d0, d2 = Div[(q, 0)], Div[(q, 1)]
        R = 2 * SGN0[q]
        T = u_iv * (Iv(Fr(1)) + u_iv) * d0 + one_minus_u * (Iv(Fr(1)) + one_minus_u) * d2
        s2 = u_iv * d0 * d0 + one_minus_u * d2 * d2
        s = sqrt_iv(s2)
        if q < 2:
            poly = ivpoly(polys_[q], u_iv, d0, d2, R, polys_['syms'])
            tot = tot + MU[q] * (poly / (s * (T + Iv(Fr(R)) * s)))
        else:
            if mode == 'direct':
                tot = tot + MU[q] * ((T - Iv(Fr(R)) * s) / (s * one_minus_u))
            else:
                poly = ivpoly(polys_[q], u_iv, d0, d2, R, polys_['syms'])
                tot = tot + MU[q] * (poly / (s * (T + Iv(Fr(R)) * s)))
    return KAP * tot


def poly_coeffs_iv(d0, d2):
    """poly_q = -(d0+d2)^2 u^3 + (-3d0^2+2 d0 d2+5 d2^2) u^2 + (-4d0^2+4 d0 d2-8 d2^2) u."""
    a3 = -(d0 + d2) ** 2
    a2 = -3 * d0 ** 2 + 2 * (d0 * d2) + 5 * d2 ** 2
    a1 = -4 * d0 ** 2 + 4 * (d0 * d2) - 8 * d2 ** 2
    return a1, a2, a3


def section3(nu=64, ns=(8, 8, 2, 2, 2, 2)):
    print("-" * 78)
    print("SECTION 3   eps = 0 layer:  Theta(u) = Lambda_{e_1}(u)/(1-u) <= -c0")
    # symbolic check of the Horner coefficients
    u = sp.symbols('u', positive=True)
    d0, d2 = sp.symbols('d0 d2', real=True)
    e, syms = poly_of_q(0)
    p = sp.Poly(e, u)
    c3, c2, c1 = [p.coeff_monomial(u ** k) for k in (3, 2, 1)]
    chk = sp.simplify(c3 - (-(d0 + d2) ** 2)) + sp.simplify(c2 - (-3 * d0 ** 2 + 2 * d0 * d2 + 5 * d2 ** 2)) \
        + sp.simplify(c1 - (-4 * d0 ** 2 + 4 * d0 * d2 - 8 * d2 ** 2))
    print("     Horner coefficients check (0 = ok): %s" % chk)
    print("     poly_q(u) = -(d0+d2)^2 u^3 + (-3d0^2+2d0d2+5d2^2) u^2 + (-4d0^2+4d0d2-8d2^2) u")
    # per-dimension subdivision of the ball (full Cartesian product)
    import itertools
    boxes = []
    for idx in itertools.product(*[range(n) for n in ns]):
        Div0 = {}
        for q in range(3):
            for b in range(2):
                i = 2 * q + b
                n = ns[i]
                lo = D0[q][b] - DW + idx[i] * (2 * DW / n)
                Div0[(q, b)] = (lo, lo + 2 * DW / n)
        boxes.append(Div0)
    worst = None
    arg = None
    for Div0 in boxes:
        Div = {k: Iv(v[0], v[1]) for k, v in Div0.items()}
        for i in range(nu):
            lo = Fr(i, nu)
            hi = Fr(i + 1, nu)
            u_iv = Iv(lo, hi)
            mode = 'direct' if hi <= Fr(1, 2) else 'rat'
            try:
                th = theta_iv2(u_iv, Div, mode)
            except ZeroDivisionError as ex:
                print("     box %s u=%d : %s" % (Div0, i, ex))
                return False
            if worst is None or th.hi > worst:
                worst, arg = th.hi, (float(lo), float(hi), mode, Div0[(2, 0)])
    print("     boxes: %d Delta-boxes x %d u-boxes = %d" % (len(boxes), nu, len(boxes) * nu))
    print("     max upper bound of Theta : %.8f  at u in (%.4f,%.4f) mode=%s, Delta_30 box %s"
          % (float(worst), arg[0], arg[1], arg[2], arg[3]))
    c0 = Fr(1, 4)
    print("     need <= -c0 with c0 = 1/4 : %s" % (worst <= -c0))
    print("     (largest c0 certifiable  : %.6f )" % (-float(worst)))
    return worst <= -c0


def theta_iv2(u_iv, Div, mode):
    """enclosure of Theta using Horner for poly_q (no dependency blow-up in u)."""
    import sympy as _sp
    one_minus_u = Iv(Fr(1)) - u_iv
    tot = Iv(Fr(0))
    for q in range(3):
        d0, d2 = Div[(q, 0)], Div[(q, 1)]
        R = 2 * SGN0[q]
        T = u_iv * (Iv(Fr(1)) + u_iv) * d0 + one_minus_u * (Iv(Fr(1)) + one_minus_u) * d2
        s2 = u_iv * d0 * d0 + one_minus_u * d2 * d2
        s = sqrt_iv(s2)
        if q < 2 or mode == 'rat':
            a1, a2, a3 = poly_coeffs_iv(d0, d2)
            poly = u_iv * (u_iv * (a3 * u_iv + a2) + a1)
            tot = tot + MU[q] * (poly / (s * (T + Iv(Fr(R)) * s)))
        else:
            tot = tot + MU[q] * ((T - Iv(Fr(R)) * s) / (s * one_minus_u))
    return KAP * tot


# ----------------------------------------------------------------- section 4 : the Lambda_ex sign flip
def lam_ex_f(D, eps, u, kap=KAP, mu=MU):
    v = Fr(1) - u
    tot = Fr(0)
    for q in range(3):
        d0, d2 = D[q]
        T = u * (1 + u) * d0 + v * (1 + v) * d2
        bD = u * d0 + v * d2
        Q = u * d0 * d0 + v * d2 * d2 - eps * bD * bD
        tot += mu[q] * (T - eps * bD * (1 + u * u + v * v)) / sqrt_iv(Iv(Q)).lo
    return (1 - eps) * kap * tot


def section4():
    print("-" * 78)
    print("SECTION 4   the exact radial exponent is NOT negative everywhere")
    D = [[D0[q][0], D0[q][1]] for q in range(3)]
    for (eps, u) in ((Fr(2350, 2500), Fr(23, 100)), (Fr(9, 10), Fr(1, 5)), (Fr(1, 2), Fr(3, 10))):
        val = lam_ex_f(D, eps, u)
        print("     Lambda_ex(eps=%s, u=%s) = %+.8f" % (eps, u, float(val)))
    eps, u = Fr(2350, 2500), Fr(23, 100)
    lo = lam_ex_f(D, eps, u)
    # certified sign at the exact rational point (outward interval arithmetic)
    v = 1 - u
    tot = Iv(Fr(0))
    for q in range(3):
        d0, d2 = Iv(D[q][0]), Iv(D[q][1])
        T = u * (1 + u) * d0 + v * (1 + v) * d2
        bD = u * d0 + v * d2
        Q = u * d0 * d0 + v * d2 * d2 - eps * bD * bD
        tot = tot + MU[q] * ((T - eps * bD * (1 + u * u + v * v)) / sqrt_iv(Q))
    Xi = (1 - eps) * KAP * tot
    print("     certified enclosure at that exact rational point: %s" % Xi)
    print("     => Lambda_ex > 0 there, so 'Theta < 0 everywhere in the chart' is FALSE")
    print("        (the statement is true at eps = 0 -- section 3 -- but the O(eps)")
    print("         correction changes the sign; an equilibrium needs A = B = 0, not just dot eps = 0)")
    return Xi.pos()


# ----------------------------------------------------------------- section 5 : cross-checks
def section5():
    print("-" * 78)
    print("SECTION 5   cross-checks and falsifiability")
    # ---- 5.1 numeric residual of (A,B) over the ball on a grid
    best = 1e9
    arg = None
    import random
    rng = random.Random(5)
    for tr in range(400):
        D = [[float(D0[q][b]) + rng.uniform(-2 * float(ETA), 2 * float(ETA)) for b in range(2)]
             for q in range(3)]
        for i in range(1, 60):
            uu = i / 60.0
            vv = 1 - uu
            for j in range(1, 60):
                eps = j / 60.0
                ww = 1 - eps
                A = B = 0.0
                for q in range(3):
                    d0, d2 = D[q]
                    a = uu * d0 + vv * d2
                    Q = ww * a * a + uu * vv * (d0 - d2) ** 2
                    A += float(MU[q]) * d0 / Q ** 0.5
                    B += float(MU[q]) * d2 / Q ** 0.5
                res = (A * A + B * B) ** 0.5
                if res < best:
                    best, arg = res, (uu, eps, tr)
    print("     5.1 min sqrt(A^2+B^2) over 400 pools x 59x59 grid = %.4e  at (u,eps)=(%.3f,%.3f)"
          % (best, arg[0], arg[1]))

    # ---- 5.2 the base-pool values
    r = cert_iv({(q, b): Iv(D0[q][b]) for q in range(3) for b in range(2)})
    print("     5.2 base-pool witness: u_0 = %.10f (=7/8), At_1 = %+.6f %+.6f u, "
          "At_3 = %+.6f %+.6f u" % (float((-r['s10'] / r['s11']).lo), float(r['At10'].lo),
                                    float(r['At11'].lo), float(r['At30'].lo), float(r['At31'].lo)))
    print("         ghat = %+.6f %+.6f u ;  Xi = %.6e > 0  => X*Y = -Xi/s_11 < 0"
          % (float(r['gh0'].lo), float(r['gh1'].lo), float(r['Xi'].lo)))

    # ---- 5.3 identity cross-check:  A_q = (u-u_0) At_q  and  G = (u-u_0) ghat
    rng = random.Random(17)
    worst = 0.0
    for tr in range(200):
        D = [[float(D0[q][b]) + rng.uniform(-2 * float(ETA), 2 * float(ETA)) for b in range(2)]
             for q in range(3)]
        U = [float(MU[q]) * D[q][0] for q in range(3)]
        W = [float(MU[q]) * D[q][1] for q in range(3)]
        c = [U[1] * W[2] - U[2] * W[1], U[2] * W[0] - U[0] * W[2], U[0] * W[1] - U[1] * W[0]]
        d = [D[q][0] - D[q][1] for q in range(3)]
        t = [[c[q] * D[q][1], c[q] * d[q]] for q in range(3)]
        s10, s11 = t[0][0] + t[1][0], t[0][1] + t[1][1]
        s30, s31 = t[2][0] - t[1][0], t[2][1] - t[1][1]
        u0 = -s10 / s11
        At1 = [(t[0][0] - t[1][0]) * s11, (t[0][1] - t[1][1]) * s11]
        At3 = [(t[2][0] + t[1][0]) * s31, (t[2][1] + t[1][1]) * s31]
        B1 = c[0] ** 2 * d[0] ** 2 - c[1] ** 2 * d[1] ** 2
        B3 = c[2] ** 2 * d[2] ** 2 - c[1] ** 2 * d[1] ** 2
        gh = [At1[0] * B3 - At3[0] * B1, At1[1] * B3 - At3[1] * B1]
        tq = [[t[q][0] + t[q][1] * uu for uu in (0.13, 0.5, 0.91)] for q in range(3)]
        for kk, uu in enumerate((0.13, 0.5, 0.91)):
            A1 = tq[0][kk] ** 2 - tq[1][kk] ** 2
            A3 = tq[2][kk] ** 2 - tq[1][kk] ** 2
            e = max(abs(A1 - (uu - u0) * (At1[0] + At1[1] * uu)),
                    abs(A3 - (uu - u0) * (At3[0] + At3[1] * uu)),
                    abs((A1 * B3 - A3 * B1) - (uu - u0) * (gh[0] + gh[1] * uu)))
            worst = max(worst, e)
    print("     5.3 factorisation residual A_q=(u-u_0)At_q, G=(u-u_0)ghat : %.2e (200 pools x 3 u)"
          % worst)

    # ---- 5.4 non-vacuity: the same certificate on a much larger ball must FAIL
    print("     5.4 non-vacuity: the same four conditions on larger balls")
    for eta in (Fr(1, 200), Fr(1, 50), Fr(1, 10), Fr(3, 10)):
        w = 2 * eta
        Dv = {(q, b): Iv(D0[q][b] - w, D0[q][b] + w) for q in range(3) for b in range(2)}
        rr = cert_iv(Dv)
        good = (all(x.neg() for x in rr['c']) and rr['B1'].neg() and rr['B3'].pos()
                and rr['s11'].pos() and rr['Xi'].pos())
        print("        eta=%-8s Xi_min=%+.6e  all conditions: %s"
              % (str(float(eta)), float(rr['Xi'].lo), good))

    # ---- 5.5 falsifiability: explicit pools that DO have an interior equilibrium
    print("     5.5 falsifiability: three pools with a genuine interior equilibrium;")
    print("         the certificate's hypotheses must fail there")
    tests = [
        ([[-3.8927, 1.0242], [0.1574, -0.8709], [3.5328, 5.2294]],
         [Fr(3413, 10000), Fr(3313, 10000), Fr(3274, 10000)], (0.704645, 0.256245)),
        ([[2.4920, -1.8768], [-5.1113, -0.9578], [2.4195, 3.6507]],
         [Fr(3965, 10000), Fr(3518, 10000), Fr(2517, 10000)], (0.263104, 0.767570)),
        ([[1.6817, 3.1378], [-3.3796, -3.8816], [4.8683, -4.8266]],
         [Fr(4209, 10000), Fr(4595, 10000), Fr(1196, 10000)], (0.767126, 0.183506)),
    ]
    for D, mu, eq in tests:
        Dv = {(q, b): Iv(Fr(int(round(D[q][b] * 10000)), 10000)) for q in range(3) for b in range(2)}
        rr = cert_iv(Dv, mu=mu)
        why = []
        if not all(x.neg() for x in rr['c']):
            why.append('c not all<0')
        if not rr['B1'].neg():
            why.append('B1>=0')
        if not rr['B3'].pos():
            why.append('B3<=0')
        if not rr['s11'].pos():
            why.append('s11<=0')
        if not rr['Xi'].pos():
            why.append('Xi<=0')
        print("        eq at (u,eps)=(%.6f,%.6f) : fails on %s ; Xi=%+.4e"
              % (eq[0], eq[1], why if why else 'NOTHING (would be a bug)', float(rr['Xi'].lo)))
        assert why, "certificate passed on a pool with an interior equilibrium -- BUG"
    return True


if __name__ == "__main__":
    ok1 = section1()
    ok2 = section2()
    ok3 = section3()
    ok4 = section4()
    ok5 = section5()
    print("=" * 78)
    print("  section 1 (symbolic identities) : %s" % ok1)
    print("  section 2 (no interior equilibrium, ball) : %s" % ok2)
    print("  section 3 (Theta <= -1/4 at eps=0, ball)  : %s" % ok3)
    print("  section 4 (Lambda_ex sign flip)           : %s" % ok4)
    print("  => O-5 : (i) closed unconditionally on the ball" if (ok1 and ok2) else "  => FAIL")
    sys.exit(0 if (ok1 and ok2 and ok3 and ok4 and ok5) else 1)
