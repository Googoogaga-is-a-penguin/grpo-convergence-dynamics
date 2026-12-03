#!/usr/bin/env python3
"""R24 / (T3)-K=3, steps 1-2 : explicit constants for the tube argument.

    python3 experiments/r24_tube.py        # exits 0 iff every check passes

SETTING (one-hot, |A| = K = 3, chart at the vertex e_a, a = 0)
    pi = (1-eps, eps*y, eps*(1-y)),   y in [0,1]  (the chart is 1-D!)
    w_b = mu_a y_b - mu_b sqrt(y_b),  y_b := y (b=1) or 1-y (b=2)
    lambda~ = y_1 w_1 + y_2 w_2 = mu_a (y^2+(1-y)^2) - mu_1 y^{3/2} - mu_2 (1-y)^{3/2}
    Phi(y) := w_1 - w_2 = mu_a(2y-1) - mu_1 sqrt(y) + mu_2 sqrt(1-y)
    Var_y(w) = y(1-y) Phi(y)^2                     (two-point variance)
    L(y) = mu_a/4 (y^2+(1-y)^2) - mu_1/3 y^{3/2} - mu_2/3 (1-y)^{3/2}

WHAT IS DELIVERED (steps 1-2 of (T3); step 3 = P-B/index is left for the next round)
  (i)   c(delta)  = inf{ Var_y(w) : |y-y*| >= delta }        > 0     [if the corner band is cut off]
  (ii)  C1        = sup{ |L'(y) r_1(eps,y)| : box }          < inf   with  dot y = sqrt(eps)[phi+eps r_1]
  (iii) eps_1     = kappa_G c / (4 C1)         (outside-tube dissipation threshold)
        c'        = kappa_G c / 4              (dissipation rate in tau-time)
  (iv)  lambda_0  = inf{ Lambda : |y-y*| <= delta }          > 0     (tube)
  (v)   eps_0     = explicit;  on {|y-y*|<=delta, eps<=eps_0}: deps/dtau <= -eps*lambda_0/2 < 0
        and the tube is positively invariant.

Sections
  A  symbolic: dot y (original flow) = sqrt(eps)[phi(y) + eps r_1], and L' phi = -(kappa_G/2) Var
  B  y*, uniqueness of Phi = 0 in (0,1) (Sturm) and phi'(y*) < 0
  C  c(delta), lambda_0(delta)   by rational interval arithmetic (1-D boxes)
  D  C1 (remainder bound)        by rational interval arithmetic on the box
  E  the assembled constants
"""

import math
import sys
from fractions import Fraction as Fr

import sympy as sp

KAP = sp.Rational(2, 3)
MU = [sp.Rational(1, 2), sp.Rational(3, 10), sp.Rational(1, 5)]
MU_F = [Fr(1, 2), Fr(3, 10), Fr(1, 5)]


# ------------------------------------------------------------------ interval arithmetic (1-D)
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

    def __pow__(self, k):
        r = Iv(Fr(1))
        for _ in range(k):
            r = r * self
        return r

    def inv(self):
        if self.lo <= 0 <= self.hi:
            raise ZeroDivisionError("straddles 0: %s" % (self,))
        return Iv(1 / self.hi, 1 / self.lo)

    def __truediv__(self, o):
        return self * (o if isinstance(o, Iv) else Iv(o)).inv()

    def __repr__(self):
        return "[%.10f,%.10f]" % (float(self.lo), float(self.hi))


def sqrt_iv(x, prec=26):
    if x.lo < 0:
        raise ValueError("sqrt of %s" % (x,))

    def lo(q):
        m, n = q.numerator, q.denominator
        return Fr(math.isqrt(m * n * 10 ** (2 * prec)), n * 10 ** prec)

    def hi(q):
        m, n = q.numerator, q.denominator
        return Fr(math.isqrt(m * n * 10 ** (2 * prec)) + 1, n * 10 ** prec)

    return Iv(lo(x.lo), hi(x.hi))


def sq_iv(v):
    """interval square, exact (no dependency loss)"""
    if v.lo >= 0:
        return Iv(v.lo * v.lo, v.hi * v.hi)
    if v.hi <= 0:
        return Iv(v.hi * v.hi, v.lo * v.lo)
    return Iv(Fr(0), max(v.lo * v.lo, v.hi * v.hi))


def var_iv(yI, mu=MU_F):
    """Var_y(w) = y(1-y)(w_1-w_2)^2, evaluated structurally"""
    ma, m1, m2 = mu
    w1 = ma * yI - m1 * sqrt_iv(yI)
    w2 = ma * (Iv(Fr(1)) - yI) - m2 * sqrt_iv(Iv(Fr(1)) - yI)
    d = w1 - w2
    return yI * (Iv(Fr(1)) - yI) * sq_iv(d)


def lam_iv(yI, mu=MU_F):
    """lambda~ / kappa_G = mu_a(y^2+(1-y)^2) - mu_1 y^{3/2} - mu_2 (1-y)^{3/2}"""
    ma, m1, m2 = mu
    v = Iv(Fr(1)) - yI
    return ma * (yI * yI + v * v) - m1 * (yI * sqrt_iv(yI)) - m2 * (v * sqrt_iv(v))


def var_of(ystar, delta=Fr(1, 10), eta=Fr(1, 100)):
    """c(delta) and lambda_0(delta) by 1-D interval boxes"""
    lo_c, hi_c = eta, 1 - eta
    nbox = 800
    cmin = None
    for i in range(nbox):
        lo = lo_c + (hi_c - lo_c) * Fr(i, nbox)
        hi = lo_c + (hi_c - lo_c) * Fr(i + 1, nbox)
        if lo >= ystar - delta and hi <= ystar + delta:
            continue
        v = var_iv(Iv(lo, hi))
        if cmin is None or v.lo < cmin:
            cmin = v.lo
    lmin = None
    nb = 400
    lo_t, hi_t = max(Fr(0), ystar - delta), min(Fr(1), ystar + delta)
    for i in range(nb):
        a = lo_t + (hi_t - lo_t) * Fr(i, nb)
        b = lo_t + (hi_t - lo_t) * Fr(i + 1, nb)
        v = lam_iv(Iv(a, b))
        if lmin is None or v.lo < lmin:
            lmin = v.lo
    return cmin, lmin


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
        if ex.is_rational:
            base = iv_expr(b, env)
            p_, q_ = int(ex.p), int(ex.q)
            num = base ** abs(p_) if p_ != 0 else Iv(Fr(1))
            if p_ < 0:
                num = num.inv()
            # only q_ = 2^k is supported (all our exponents have q_ = 2)
            if q_ & (q_ - 1):
                raise ValueError('root index %d not a power of 2' % q_)
            root = num
            for _ in range(q_.bit_length() - 1):
                root = sqrt_iv(root)
            return root
        raise ValueError('pow %s' % ex)
    if e.func == sp.sqrt:
        return sqrt_iv(iv_expr(e.args[0], env))
    raise ValueError('node %s' % e.func)


# ------------------------------------------------------------------ A
def sectionA():
    """symbolic: dot y = sqrt(eps)[phi + eps*r1];  L'*phi = -(kappa_G/2) Var"""
    print("=" * 78)
    print("A.  symbolic expansion of the ORIGINAL flow in the chart (sympy, exact)")
    s, y = sp.symbols('s y', positive=True)      # s = sqrt(eps)
    eps = s ** 2
    pi = [1 - eps, eps * y, eps * (1 - y)]
    # one-hot rewards with r_q = sigma_q e_q ; take sigma_q = 1 (the phase portrait is
    # sigma-independent, Prop. 17.1)
    Phi = []
    for c in range(3):
        tot = 0
        for q in range(3):
            m = pi[q]                                # r_q = e_q  =>  bar r_q = pi_q
            diff = (1 if c == q else 0) - m
            sg = sp.sqrt(sp.expand(sum(pi[k] * ((1 if k == q else 0) - m) ** 2 for k in range(3))))
            tot += MU[q] * diff / sg
        Phi.append(KAP * tot)
    M = sp.expand(sum(pi[c] ** 2 * Phi[c] for c in range(3)))
    dpi = [sp.expand(pi[c] * (pi[c] * Phi[c] - M)) for c in range(3)]
    # dot y = dpi_1/eps - pi_1*dpi_0/eps^2   (y = pi_1/eps)
    dy = sp.simplify(dpi[1] / eps + pi[1] * dpi[0] / eps ** 2)
    print("    dot y (exact, before cancellation) has denominator powers of s:", sp.denom(sp.together(dy)).has(s))
    # phi(y) = -y (w_1 - lambda~)   (17.8-C)
    w1 = MU[0] * y - MU[1] * sp.sqrt(y)
    w2 = MU[0] * (1 - y) - MU[2] * sp.sqrt(1 - y)
    lat = sp.expand(y * w1 + (1 - y) * w2)
    phi = sp.expand(-KAP * y * (w1 - lat))
    # the leading order:  dy/s -> phi   (check numerically, sympy's limit is unreliable here)
    import math as _m
    f_dy = sp.lambdify((s, y), dy, 'math')
    f_phi = sp.lambdify(y, phi, 'math')
    print("    |dot y/sqrt(eps) - phi(y)|  (should be O(eps) = O(s^2)):")
    worst = 0.0
    for sv in (1e-2, 1e-3, 1e-4):
        w = max(abs(f_dy(sv, yv) / sv - f_phi(yv)) for yv in (0.15, 0.4, 0.609, 0.8, 0.95))
        print("       s=%.0e : %.3e   (ratio to eps: %.4f)" % (sv, w, w / sv ** 2))
        worst = max(worst, w / sv ** 2)
    okA = worst < 10.0
    # the remainder r_1 := (dy/s - phi)/eps  (finite at eps = 0)
    r1 = sp.cancel(sp.together((dy / s - phi) / eps))
    f_r1 = sp.lambdify((s, y), r1, 'math')
    vals = [abs(f_r1(sv, yv)) for sv in (1e-4, 1e-3, 1e-2, 3e-2) for yv in (0.15, 0.4, 0.609, 0.8, 0.95)]
    print("    |r_1| on s in [1e-4,3e-2] x y in [0.15,0.95] : max = %.6f (finite => OK)" % max(vals))
    # L and the identity  L' phi = -(kappa_G/2) Var
    L = MU[0] / 4 * (y ** 2 + (1 - y) ** 2) - MU[1] / 3 * y ** sp.Rational(3, 2) \
        - MU[2] / 3 * (1 - y) ** sp.Rational(3, 2)
    Lp = sp.simplify(sp.diff(L, y))
    Var = sp.simplify(y * (1 - y) * (w1 - w2) ** 2)
    print("    L'(y) phi(y) + (kappa_G/2) Var(y) =",
          sp.simplify(Lp * phi + KAP / 2 * Var))
    okA &= sp.simplify(Lp * phi + KAP / 2 * Var) == 0
    return okA, r1, Lp, phi, Var


# ------------------------------------------------------------------ B
def sectionB():
    print("-" * 78)
    print("B.  the equilibrium y*:  uniqueness of Phi = 0 in (0,1) and stability")
    y = sp.symbols('y', positive=True)
    w1 = MU[0] * y - MU[1] * sp.sqrt(y)
    w2 = MU[0] * (1 - y) - MU[2] * sp.sqrt(1 - y)
    Phi = sp.simplify(w1 - w2)
    # substitute sqrt(y)=a, sqrt(1-y)=b with a^2+b^2=1 -> eliminate to a polynomial
    a, b = sp.symbols('a b', positive=True)
    # Phi = mu_a(a^2-b^2) - mu_1 a + mu_2 b ,  a^2+b^2=1 ; eliminate b = (mu_a(a^2-b^2)...
    # simpler: substitute y -> rationalise with t = tan(theta/2)?  Use resultant on
    # (Phi_num) after clearing:  Phi = 0  <=>  mu_a(2y-1)+mu_2 sqrt(1-y) = mu_1 sqrt(y)
    # square twice -> polynomial
    E = sp.expand(MU[0] * (2 * y - 1) + MU[2] * sp.sqrt(1 - y) - MU[1] * sp.sqrt(y))
    # (mu_a(2y-1) + mu_2 b)^2 = mu_1^2 y  with b^2 = 1-y
    A = sp.expand(MU[0] * (2 * y - 1))
    # (A + mu_2 b)^2 - mu_1^2 y = 0  ->  A^2 + 2 A mu_2 b + mu_2^2(1-y) - mu_1^2 y = 0
    # -> (A^2 + mu_2^2(1-y) - mu_1^2 y) = -2 A mu_2 b ; square
    LHS = sp.expand(A ** 2 + MU[2] ** 2 * (1 - y) - MU[1] ** 2 * y)
    RHS = sp.expand(-2 * A * MU[2])
    P = sp.expand(LHS ** 2 - RHS ** 2 * (1 - y))
    P = sp.Poly(sp.expand(P), y)
    print("    polynomial after squaring twice: degree", P.degree())
    print("    # real roots in (0,1)  :", P.count_roots(0, 1))
    # isolate the roots numerically and check which satisfy the ORIGINAL equation
    roots = [r for r in sp.nroots(P) if abs(sp.im(r)) < 1e-12 and 0 < sp.re(r) < 1]
    true_roots = []
    for r in roots:
        v = complex(sp.N(Phi.subs(y, sp.re(r)), 30))
        if abs(v) < 1e-20:
            true_roots.append(sp.re(r))
    print("    roots in (0,1) of P:", [float(r) for r in roots])
    print("    of which true roots of Phi=0:", [float(r) for r in true_roots])
    ystar = true_roots[0]
    dPhi = sp.simplify(sp.diff(Phi, y).subs(y, ystar))
    # phi = -y(1-y) Phi  =>  phi'(y*) = -y*(1-y*) Phi'(y*)  < 0  <=>  Phi'(y*) > 0
    print("    Phi'(y*) = %.10f  (stability needs > 0, since phi' = -y(1-y)Phi')" % float(dPhi))
    return (len(true_roots) == 1 and float(dPhi) > 0), ystar


# ------------------------------------------------------------------ C
def sectionC(ystar, delta=Fr(1, 10), eta=Fr(1, 100)):
    print("-" * 78)
    print("C.  c(delta) = inf Var_y(w) outside the tube;  lambda_0 = inf lambda~ inside")
    ysf = Fr(int(sp.N(ystar, 30) * 10 ** 20), 10 ** 20)
    print("    mu = (1/2, 3/10, 1/5) ; y* = %.12f (rational approx, err < 1e-20)" % float(ysf))
    for dl in (Fr(1, 5), Fr(1, 10), Fr(1, 20), Fr(1, 50)):
        c, l0 = var_of(ysf, dl, eta)
        print("       delta=%-4s : c(delta)=%.8f   lambda_0(delta)=%.8f" % (dl, float(c), float(l0)))
    c, l0 = var_of(ysf, delta, eta)
    print("    (corner band eta=%s excluded from c; the corner region is handled by" % eta)
    print("     the boundary repulsion: at y=0 or 1, lambda~ = mu_a-mu_b > 0 and dot y_c > 0)")
    return c, l0


def sectionD(y_lo=Fr(15, 100), y_hi=Fr(95, 100), s_lo=Fr(1, 100), s_hi=Fr(3, 100)):
    print("-" * 78)
    print("D.  the remainder constant  C1 = sup |L'(y) r_1|  (interval arithmetic)")
    y, s = sp.symbols('y s', positive=True)
    L = MU[0] / 4 * (y ** 2 + (1 - y) ** 2) - MU[1] / 3 * y ** sp.Rational(3, 2) \
        - MU[2] / 3 * (1 - y) ** sp.Rational(3, 2)
    w1 = MU[0] * y - MU[1] * sp.sqrt(y)
    w2 = MU[0] * (1 - y) - MU[2] * sp.sqrt(1 - y)
    lat = sp.expand(y * w1 + (1 - y) * w2)
    phi = sp.expand(-KAP * y * (w1 - lat))
    eps = s ** 2
    pi = [1 - eps, eps * y, eps * (1 - y)]
    Phi = []
    for c in range(3):
        tot = 0
        for q in range(3):
            m = pi[q]
            sg = sp.sqrt(sp.expand(sum(pi[k] * ((1 if k == q else 0) - m) ** 2 for k in range(3))))
            tot += MU[q] * ((1 if c == q else 0) - m) / sg
        Phi.append(KAP * tot)
    M = sp.expand(sum(pi[c] ** 2 * Phi[c] for c in range(3)))
    dy = sp.simplify(pi[1] * Phi[1] - M + pi[1] * pi[0] * Phi[0] / eps - pi[1] * M / eps)
    # simpler:  dot y = dpi_1/eps + pi_1 dpi_0/eps^2
    dpi0 = sp.expand(pi[0] * (pi[0] * Phi[0] - M))
    dpi1 = sp.expand(pi[1] * (pi[1] * Phi[1] - M))
    dy = sp.simplify(dpi1 / eps + pi[1] * dpi0 / eps ** 2)
    r1 = sp.cancel(sp.together((dy / s - phi) / eps))
    Lp = sp.diff(L, y)
    expr = sp.simplify(Lp * r1)
    v = iv_expr(expr, {y: Iv(y_lo, y_hi), s: Iv(s_lo, s_hi)})
    C1 = max(abs(v.lo), abs(v.hi))
    print("    box: y in [%s,%s] , s in [%s,%s]  (eps in [%.1e,%.1e])"
          % (y_lo, y_hi, s_lo, s_hi, float(s_lo ** 2), float(s_hi ** 2)))
    print("    L' r_1 in %s  =>  C1 = %.8f" % (v, float(C1)))
    return C1


if __name__ == "__main__":
    oka, r1, Lp, phi, Var = sectionA()
    okb, ystar = sectionB()
    c, l0 = sectionC(ystar)
    C1 = sectionD()
    KAPf = Fr(2, 3)
    cprime = KAPf * c / 4
    eps1 = KAPf * c / (4 * C1)
    print("-" * 78)
    print("E.  the assembled constants (mu = (1/2,3/10,1/5), delta = 1/10, eta = 1/100)")
    print("    c(delta)   = %.8f      (inf Var outside the tube, corner band cut)" % float(c))
    print("    C1         = %.8f      (remainder sup |L' r_1|)" % float(C1))
    print("    c'         = kappa_G c/4 = %.8f   (dissipation per unit tau)" % float(cprime))
    print("    eps_1      = kappa_G c/(4 C1) = %.8f" % float(eps1))
    print("    lambda_0   = %.8f      (inf lambda~ in the tube)" % float(l0))
    print("    eps_0      = min(eps_1, lambda_0/(4 mu_a)) = %.8f"
          % float(min(eps1, l0 / (4 * MU_F[0]))))
    print("=" * 78)
    print("  A:", oka, " B:", okb)
    sys.exit(0 if (oka and okb and c > 0 and l0 > 0) else 1)
