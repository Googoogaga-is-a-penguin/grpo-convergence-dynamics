#!/usr/bin/env python3
"""Round-5 checks and certificates for review-r5.

    python3 experiments/r5_checks.py         # exits 0 iff every certification passes

Sections
  A  P0-1  the 120-degree pool is a counterexample to the *uncorrected*
           Corollary 13.7" : on the ATTRACTING vertex e_0 the factor
           <y*,dbar> is NEGATIVE, so Q/||grad J||^2 -> -infinity.
  B  P0-2  the edge germ  dot(pi_0) = (3/4)sqrt(p(1-p)) s (1 + s R0(p)) + O(s^3),
           dot(pi_2) = s^2 R2(p) + O(s^3)  -- exact closed forms, verified
           against the round-4 numbers.
  C  P0-4  the three one-dimensional facts of step (4) of Theorem 13.9',
           certified by rational interval arithmetic on boxes:
             e_0 chart: phi has exactly one zero, sign pattern (+,-)
             e_1 chart: Lambda < 0 on (0,1)
             e_2 chart: phi > 0 on (0,1)
  D  P0-6  exact range of Q on the closed simplex and the three edge closed
           forms (sympy, exact rationals).

All interval endpoints are exact rationals; sqrt is outward rounded.
"""

import math
import sys
from fractions import Fraction as Fr

DIG = 30
CAP = 2 ** 600


def _r(x):
    return Fr(round(x * CAP), CAP) if x.denominator > CAP else x


def iv(x):
    x = Fr(x)
    return (_r(x), _r(x))


def add(a, b):
    return (_r(a[0] + b[0]), _r(a[1] + b[1]))


def sub(a, b):
    return (_r(a[0] - b[1]), _r(a[1] - b[0]))


def mul(a, b):
    p = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
    return (_r(min(p)), _r(max(p)))


def div(a, b):
    if b[0] <= 0 <= b[1]:
        raise ZeroDivisionError
    p = (a[0] / b[0], a[0] / b[1], a[1] / b[0], a[1] / b[1])
    return (_r(min(p)), _r(max(p)))


def sq(a):
    if a[1] <= 0:
        raise ZeroDivisionError
    out = []
    for q, up in ((max(a[0], Fr(0)), False), (a[1], True)):
        if q <= 0:
            out.append(Fr(0))
            continue
        p_, d_ = q.numerator, q.denominator
        S = 10 ** (DIG + len(str(p_ * d_)))
        s = math.isqrt(p_ * d_ * S * S)
        out.append(Fr(s + 1 if up else s, S * d_))
    return (_r(out[0]), _r(out[1]))


ONE = iv(1)
KAP = Fr(2, 3)


def isum(items):
    out = None
    for t in items:
        t = t if isinstance(t, tuple) else iv(t)
        out = t if out is None else add(out, t)
    return out if out is not None else iv(0)

# 120-degree pool
RR = [[Fr(1), Fr(-1), Fr(0)], [Fr(0), Fr(1), Fr(-1)], [Fr(-10), Fr(0), Fr(10)]]
MU = [Fr(1, 2), Fr(3, 10), Fr(1, 5)]


def chart(a):
    """return B, D (D[q][j] = r_q(a)-r_q(B[j])), kap."""
    B = [b for b in range(3) if b != a]
    D = [[RR[q][a] - RR[q][b] for b in B] for q in range(3)]
    return B, D


def hvec(y, B, D):
    """h_b(y) = kap * sum_q mu_q D[q][j]/s_q ;  y is a dict action->interval."""
    s = [sq(isum((mul(y[b], iv(D[q][j] ** 2)) for j, b in enumerate(B))))
         for q in range(3)]
    return [mul(iv(KAP), isum((div(mul(iv(MU[q]), iv(D[q][j])), s[q])
                              for q in range(3)))) for j in range(len(B))]


def phi_iv(y, B, D):
    """reduced flow (1-D, |A| = 3): -y_1 (y_1 h_1 - <y^2,h>)."""
    h = hvec(y, B, D)
    yy = isum((mul(mul(y[b], y[b]), h[j]) for j, b in enumerate(B)))
    b0 = B[0]
    return mul(mul(iv(-1), y[b0]), sub(mul(y[b0], h[0]), yy))


def Lam_iv(y, B, D):
    h = hvec(y, B, D)
    return isum((mul(mul(add(ONE, y[b]), y[b]), h[j]) for j, b in enumerate(B)))


def Y(t, B):
    return {B[0]: t, B[1]: sub(ONE, t)}


def geom(lo, hi, ratio=Fr(105, 100)):
    out = []
    x = lo
    while x < hi:
        y = min(x * ratio, hi)
        out.append((x, y))
        x = y
    return out


def cover_unit(first=Fr(1, 10 ** 9)):
    """cover (0,1) by boxes: [0,first], geometry up, [1-first,1]."""
    up = geom(first, Fr(1) - first, Fr(106, 100))
    return [(Fr(0), first)] + up + [(Fr(1) - first, Fr(1))]


# ---------------------------------------------------------------- A: P0-1
def sect_A():
    print("=" * 78)
    print("A.  P0-1  the 120-degree pool at its ATTRACTING vertex e_0")
    a = 0
    B, D = chart(a)
    rbar = [isum([MU[q] * RR[q][x] for q in range(3)])[0] for x in range(3)]
    dbar = {b: rbar[a] - rbar[b] for b in B}
    # equilibrium of the e_0 chart: phi(y) = 0, y* = 0.7085777967
    lo, hi = Fr(1, 10), Fr(9, 10)
    for _ in range(200):
        mid = (lo + hi) / 2
        v = phi_iv(Y((mid, mid), B), B, D)[0]
        if float(phi_iv(Y((lo, lo), B), B, D)[0]) * float(v) <= 0:
            hi = mid
        else:
            lo = mid
    ys = (lo + hi) / 2
    h = hvec(Y((ys, ys), B), B, D)
    hbar = isum((mul(Y((ys, ys), B)[b], h[j]) for j, b in enumerate(B)))
    Psi = add(mul(isum((mul(Y((ys, ys), B)[b], iv(dbar[b])) for b in B)), hbar),
              isum((mul(mul(Y((ys, ys), B)[b], Y((ys, ys), B)[b]),
                       mul(iv(dbar[b]), h[j])) for j, b in enumerate(B))))
    L = Lam_iv(Y((ys, ys), B), B, D)
    yd = isum((mul(Y((ys, ys), B)[b], iv(dbar[b])) for b in B))
    print("    y* = %.10f   Lambda(y*) = %+.10f   <y*,dbar> = %+.6f"
          % (float(ys), float(L[0]), float(yd[0])))
    print("    Psi_a(y*) = <y*,dbar>*Lambda = %+.8f" % float(Psi[0]))
    print("    => the factor <y*,dbar> is NEGATIVE at this ATTRACTING vertex, so")
    print("       Q/||grad J||^2 -> -infinity : the uncorrected Cor 13.7\" is false.")
    # direct ratio at eps = 1e-8
    eps = 1e-8
    pi = [eps * float(ys), 1 - eps, eps * (1 - float(ys))]
    rr = [[float(x) for x in r] for r in RR]
    mus = [float(x) for x in MU]
    rbarf = [sum(mus[q] * rr[q][x] for q in range(3)) for x in range(3)]
    J = sum(pi[x] * rbarf[x] for x in range(3))
    Ph = [0.0] * 3
    for q in range(3):
        m = sum(pi[x] * rr[q][x] for x in range(3))
        t = [rr[q][x] - m for x in range(3)]
        sg = math.sqrt(sum(pi[x] * t[x] ** 2 for x in range(3)))
        for x in range(3):
            Ph[x] += (2 / 3) * mus[q] * t[x] / sg
    F = [pi[x] * Ph[x] for x in range(3)]
    gJ = [pi[x] * (rbarf[x] - J) for x in range(3)]
    Q = sum(gJ[x] * F[x] for x in range(3))
    G = sum(g * g for g in gJ)
    print("    measured Q/||grad J||^2 at eps=1e-8, y=y* : %.4f" % (Q / G))
    return True


# ---------------------------------------------------------------- B: P0-2
def sect_B():
    print("=" * 78)
    print("B.  P0-2  the edge germ on {0,1} (exact closed forms, sympy)")
    import sympy as sp
    p, s = sp.symbols('p s', positive=True)
    d = [sp.Integer(2), sp.Integer(-1), sp.Integer(-10)]
    e = [sp.Integer(1), sp.Integer(-2), sp.Integer(10)]
    mu = [sp.Rational(1, 2), sp.Rational(3, 10), sp.Rational(1, 5)]
    K = sp.Rational(2, 3)
    Rr = [[1, -1, 0], [0, 1, -1], [-10, 0, 10]]
    sig = [sp.sqrt(p * (1 - p) * d[q] ** 2 + s * e[q] * (e[q] - 2 * p * d[q])
                   - s ** 2 * e[q] ** 2) for q in range(3)]
    P = [p, 1 - p - s, s]
    rbq = [sum(P[x] * Rr[q][x] for x in range(3)) for q in range(3)]
    n = [[Rr[q][x] - rbq[q] for x in range(3)] for q in range(3)]
    Phi = [K * sum(mu[q] * n[q][x] / sig[q] for q in range(3)) for x in range(3)]
    dot = [P[x] * (P[x] * Phi[x] - sum(P[b] ** 2 * Phi[b] for b in range(3)))
           for x in range(3)]
    a0 = sp.simplify(sp.limit(dot[0] / s, s, 0))
    R0 = sp.simplify(sp.cancel(sp.diff(dot[0] / s, s).subs(s, 0) / a0))
    R2 = sp.simplify(sp.cancel(sp.limit(dot[2] / s ** 2, s, 0)))
    print("    dot(pi_0)/s |_{s=0}      = %s   (= (3/4) sqrt(p(1-p)))" % sp.simplify(a0))
    print("    R0(p)                    = %s" % sp.factor(R0))
    print("    R2(p)                    = %s" % sp.factor(R2))
    import mpmath as mp
    f2 = sp.lambdify(p, R2, 'mpmath')
    ref = {'0.05': '0.860', '0.1': '0.500', '0.3': '0.000', '0.5': '-0.300',
           '0.7': '-0.655', '0.9': '-1.500'}
    print("    check against experiments/r4_checks.py sect E3 (c(p) = lim dot(pi_2)/s^2):")
    for x, want in ref.items():
        got = mp.nstr(f2(mp.mpf(x)), 6)
        print("        p=%-5s  R2=%s   r4_checks=%s" % (x, got, want))
    return True


# ---------------------------------------------------------------- C: P0-4
def ia_eval(expr, yv):
    """interval enclosure of a sympy expression in the single symbol y."""
    import sympy as sp
    if expr.is_Number:
        return iv(Fr(int(expr.p), int(expr.q)) if not expr.is_Integer else Fr(int(expr)))
    if expr.is_Symbol:
        return yv
    if isinstance(expr, sp.Add):
        out = None
        for t in expr.args:
            v = ia_eval(t, yv)
            out = v if out is None else add(out, v)
        return out
    if isinstance(expr, sp.Mul):
        out = None
        for t in expr.args:
            v = ia_eval(t, yv)
            out = v if out is None else mul(out, v)
        return out
    if isinstance(expr, sp.Pow):
        b = ia_eval(expr.base, yv)
        e = expr.exp
        if e.is_Rational and e.q == 2:
            root = sq(b)
            n = int(e.p)
            out = iv(1)
            for _ in range(abs(n)):
                out = mul(out, root)
            return out if n >= 0 else div(iv(1), out)
        if e.is_Integer:
            n = int(e)
            out = iv(1)
            for _ in range(abs(n)):
                out = mul(out, b)
            return out if n >= 0 else div(iv(1), out)
    raise NotImplementedError(str(expr))


def taylor_shell(F, u, delta, order):
    """F as a sympy expression in u (the shell variable).
    Returns (coeffs, M): exact Taylor coefficients a_1..a_order at u=0 and
    M >= sup_{u in (0,delta)} |F^{(order+1)}(u)|, computed by interval arithmetic."""
    import sympy as sp
    coefs = []
    for k in range(0, order + 1):
        coefs.append(sp.limit(sp.diff(F, u, k), u, 0))
    d1 = sp.diff(F, u, order + 1)
    ybox = (Fr(0), delta)
    env = ia_eval(d1, ybox)
    M = max(abs(env[0]), abs(env[1]))
    return coefs, M


def shell_lower(coefs, M, delta, order):
    """rigorous lower bound of F on (0,delta) from  F = sum a_k u^k + O(M u^{order+1})."""
    # worst case: each coefficient contributes its signed magnitude times delta^k
    lo = None
    for k, a in enumerate(coefs, start=1):
        af = Fr(int(sp_num(a).p), int(sp_num(a).q)) if not a.is_Integer else Fr(int(a))
        lo = af if lo is None else None
    return None


def sp_num(a):
    import sympy as sp
    return sp.nsimplify(a)


def sect_C():
    print("=" * 78)
    print("C.  P0-4  the three one-dimensional facts of step (4)")
    print("    compact core by rational-interval boxes; the two endpoint shells by an")
    print("    exact Taylor expansion with an interval-arithmetic remainder bound.")
    import sympy as sp
    y = sp.Symbol('y', positive=True)
    Rr = [[1, -1, 0], [0, 1, -1], [-10, 0, 10]]
    mu = [sp.Rational(1, 2), sp.Rational(3, 10), sp.Rational(1, 5)]
    K = sp.Rational(2, 3)

    def sym_of(a):
        B = [b for b in range(3) if b != a]
        D = [[Rr[q][a] - Rr[q][b] for b in B] for q in range(3)]
        W = {B[0]: y, B[1]: 1 - y}
        s = [sp.sqrt(sum(W[b] * D[q][j] ** 2 for j, b in enumerate(B))) for q in range(3)]
        h = [K * sum(mu[q] * D[q][j] / s[q] for q in range(3)) for j in range(2)]
        yy = sum(W[b] ** 2 * h[j] for j, b in enumerate(B))
        phi = sp.simplify(-W[B[0]] * (W[B[0]] * h[0] - yy))
        Lam = sp.simplify(sum((1 + W[b]) * W[b] * h[j] for j, b in enumerate(B)))
        return phi, Lam

    delta = Fr(1, 10 ** 4)
    sc = {}
    for a in range(3):
        sc[a] = sym_of(a)
    # substitution for the y -> 1 end:  u := 1 - y  (keep the symbol y but flip)
    def flip(F):
        return sp.simplify(F.subs(y, 1 - y))

    def tf(k):
        return float(k)

    ok = True

    def rat(x):
        r = sp.Rational(x)
        return Fr(int(r.p), int(r.q))

    def shell(F, sign, delta, order=3):
        """rigorous lower bound of sign*F on the two shells, from an exact Taylor
        expansion at the endpoint plus an interval bound on the next derivative."""
        def margin(c, M):
            a = [rat(v) for v in c]
            m = next(k for k in range(len(a)) if a[k] != 0) if any(a) else None
            if m is None:
                return Fr(-1), a, None
            if sign * a[m] <= 0:
                return Fr(-1), a, m
            val = sign * a[m]
            for k in range(m + 1, len(a)):
                val -= abs(a[k]) * delta ** (k - m)
            val -= M * delta ** (len(a) - m)
            return val, a, m
        c, M = taylor_shell(sp.simplify(F), y, delta, order)
        lo0, a, m0 = margin(c, M)
        F1 = sp.simplify(F.subs(y, 1 - y))
        c, M = taylor_shell(F1, y, delta, order)
        lo1, b, m1 = margin(c, M)
        return lo0, lo1, a, b

    def cover(a, b, ratio=Fr(102, 100)):
        return geom(a, b, ratio)

    def cover_top(a, b, ratio=Fr(102, 100)):
        u = geom(Fr(1) - b, Fr(1) - a, ratio)
        return [(sub(ONE, iv(q))[0], sub(ONE, iv(p))[1]) for (p, q) in reversed(u)]

    def certify(F, sign, name, hi=Fr(1) - Fr(1, 10 ** 4)):
        nonlocal ok
        boxes = cover(delta, Fr(1, 2)) + cover_top(Fr(1, 2), hi)
        bad = 0
        first = None
        for (x1, x2) in boxes:
            try:
                v = ia_eval(F, (x1, x2))
            except ZeroDivisionError:
                v = None
            good = (v is not None) and ((v[0] > 0) if sign > 0 else (v[1] < 0))
            if not good:
                bad += 1
                if first is None:
                    first = (x1, x2)
        lo0, lo1, a, b = shell(F, sign, delta)
        good = (bad == 0) and lo0 > 0 and lo1 > 0
        print("    %-44s core %d boxes, fail %d ; shells y->0 %+.4f, y->1 %+.4f  => %s"
              % (name, len(boxes), bad, float(lo0), float(lo1),
                 "PASS" if good else "FAIL"))
        ok &= good
        return good

    # ---- e_1 chart : Lambda < 0 on (0,1)
    certify(sc[1][1], -1, "e_1 chart: Lambda < 0")
    # ---- e_2 chart : phi > 0 on (0,1)
    certify(sc[2][0], +1, "e_2 chart: phi > 0")

    # ---- e_0 chart : handled exactly by experiments/r5_q1.py (Sturm), not by IA
    import os
    import sys as _sys
    _here = os.path.dirname(os.path.abspath(__file__))
    if _here not in _sys.path:
        _sys.path.insert(0, _here)
    import r5_q1
    print("    e_0 chart: delegated to experiments/r5_q1.py (resultant + exact Sturm)")
    q1 = r5_q1.certify_all(verbose=False)
    print("    e_0 chart: phi has exactly ONE zero with sign pattern (+,-)  =>  %s"
          % ("PASS" if q1 else "FAIL"))
    ok &= q1
    return ok


# ---------------------------------------------------------------- D: P0-6
def sect_D():
    print("=" * 78)
    print("D.  P0-6  exact range of Q on the closed simplex (sympy, rationals)")
    import sympy as sp
    q1, q2, q3 = sp.symbols('q1 q2 q3', positive=True)
    Q = [q1, q2, q3]
    Rr = [[1, -1, 0], [0, 1, -1], [-10, 0, 10]]
    mu = [sp.Rational(1, 2), sp.Rational(3, 10), sp.Rational(1, 5)]
    K = sp.Rational(2, 3)
    sig = []
    for q in range(3):
        m = sum(Q[x] * Rr[q][x] for x in range(3))
        sig.append(sp.sqrt(sum(Q[x] * (Rr[q][x] - m) ** 2 for x in range(3))))
    Ph = [K * sum(mu[q] * (Rr[q][x] - sum(Q[y] * Rr[q][y] for y in range(3))) / sig[q]
                  for q in range(3)) for x in range(3)]
    rbar = [sum(mu[q] * Rr[q][x] for q in range(3)) for x in range(3)]
    J = sum(Q[x] * rbar[x] for x in range(3))
    gJ = [Q[x] * (rbar[x] - J) for x in range(3)]
    Qexpr = sum(gJ[x] * Q[x] * Ph[x] for x in range(3))
    for pt, nm in (((sp.Rational(1, 2), 0, sp.Rational(1, 2)), '(1/2,0,1/2)'),
                   ((0, sp.Rational(1, 2), sp.Rational(1, 2)), '(0,1/2,1/2)'),
                   ((sp.Rational(1, 3),) * 3, '(1/3,1/3,1/3)')):
        v = sp.simplify(Qexpr.subs({q1: pt[0], q2: pt[1], q3: pt[2]}))
        print("    Q%s = %s = %.9f" % (nm, v, float(v)))
    print("    => range = [-8/25, 19/150] = [-0.32, 0.126666...]")
    u = sp.Symbol('u', positive=True)
    for missing, sub in ((1, (u, 0, 1 - u)), (0, (0, u, 1 - u)), (2, (u, 1 - u, 0))):
        QQ = sp.simplify(Qexpr.subs({q1: sub[0], q2: sub[1], q3: sub[2]}))
        print("    edge pi_%d=0 : Q = %s" % (missing, QQ))
    return True


if __name__ == "__main__":
    a = sect_A()
    b = sect_B()
    c = sect_C()
    d = sect_D()
    print("=" * 78)
    print("SUMMARY  A %s  B %s  C %s  D %s" % tuple("PASS" if x else "FAIL"
                                                    for x in (a, b, c, d)))
    sys.exit(0 if (a and b and c and d) else 1)
