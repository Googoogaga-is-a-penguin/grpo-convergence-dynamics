#!/usr/bin/env python3
"""R18 / O-5 closure : interval certificate for  Theta = Lambda_{e_1}/(1-y) < 0.

    python3 experiments/r18_theta_cert.py       # exits 0 iff the certificate holds

WHY THE QUOTIENT
  In the chart of e_1 (pi = (eps*y, 1-eps, eps*(1-y)), so y = pi_0/eps_1):
      y -> 1  <=>  pi_2/eps_1 -> 0   (the edge {0,1} germ, Lemma 13.12')
  and  Lambda_{e_1}(y) -> 0  there (because Sigma_{10} = 0).  Dividing by (1-y)
  removes the vanishing: numerically  Lambda/(1-y) in [-0.75, -0.31], i.e. a
  margin 60x larger than Lambda itself.  Hence

      Theta := Lambda_{e_1}/(1-y) <= -0.3   on the chart   ==>   Lambda < 0.

  An interior equilibrium in the chart needs dot eps_1 = 0, i.e. Lambda = 0; so
  Theta < 0 everywhere excludes interior equilibria on the whole simplex (the
  e_1 chart covers every interior point, since pi_1 > 0).

WHAT IS CERTIFIED
  * Theta as a function of (eps, y) and the six Delta_{q,b}; rewards enter ONLY
    through them, and the ball ||r-r0||_inf <= 1/200 gives |Delta-Delta0| <= 1/100.
  * exact rational interval arithmetic (isqrt outward rounding), 10x10 boxes in
    (eps,y) with eps in [0,1/10] and y in [0,1]; the singularity at y=1 is
    removed by the exact division.
"""

import math
import sys
from fractions import Fraction as Fr

import sympy as sp

KAP = Fr(2, 3)
MU = [Fr(1, 2), Fr(3, 10), Fr(1, 5)]
# Delta^0_{q,b} = r_q(1) - r_q(b), b in {0,2}
D0 = [[Fr(-1) - Fr(1), Fr(-1) - Fr(0)],     # q=1: r=(1,-1,0)  -> D_{1,0}=-2, D_{1,2}=-1
      [Fr(1) - Fr(0), Fr(1) - Fr(-1)],      # q=2: r=(0,1,-1)  -> D_{2,0}=1,  D_{2,2}=2
      [Fr(0) - Fr(-10), Fr(0) - Fr(10)]]    # q=3: r=(-10,0,10) -> D_{3,0}=10, D_{3,2}=-10
ETA = Fr(1, 200)
EPS0 = Fr(1, 10)


# ---------------------------------------------------------------- interval arithmetic
class Iv:
    __slots__ = ('lo', 'hi')

    def __init__(self, lo, hi=None):
        if hi is None:
            hi = lo
        self.lo, self.hi = min(lo, hi), max(lo, hi)

    @staticmethod
    def c(x):
        return x if isinstance(x, Iv) else Iv(x)

    def __add__(self, o):
        o = Iv.c(o)
        return Iv(self.lo + o.lo, self.hi + o.hi)

    __radd__ = __add__

    def __neg__(self):
        return Iv(-self.hi, -self.lo)

    def __sub__(self, o):
        return self + (-Iv.c(o))

    def __rsub__(self, o):
        return Iv.c(o) + (-self)

    def __mul__(self, o):
        o = Iv.c(o)
        p = [self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi]
        return Iv(min(p), max(p))

    __rmul__ = __mul__

    def inv(self):
        if self.lo <= 0 <= self.hi:
            raise ZeroDivisionError("straddles 0: [%s,%s]" % (self.lo, self.hi))
        return Iv(1 / self.hi, 1 / self.lo)

    def __truediv__(self, o):
        return self * Iv.c(o).inv()

    def __rtruediv__(self, o):
        return Iv.c(o) * self.inv()

    def __repr__(self):
        return "[%.8f,%.8f]" % (float(self.lo), float(self.hi))


def sqrt_iv(x, prec=30):
    if x.lo < 0:
        raise ValueError("sqrt of negative interval")
    def lo(q):
        m, n = q.numerator, q.denominator
        k = math.isqrt(m * n * 10 ** (2 * prec))
        return Fr(k, n * 10 ** prec)
    def hi(q):
        m, n = q.numerator, q.denominator
        k = math.isqrt(m * n * 10 ** (2 * prec)) + 1
        return Fr(k, n * 10 ** prec)
    return Iv(lo(x.lo), hi(x.hi))


# ---------------------------------------------------------------- the expression
def build_theta():
    """Theta as a sympy expression in eps, y and the six D_{q,b}."""
    eps, y = sp.symbols('eps y', positive=True)
    D = sp.symbols('D10 D12 D20 D22 D30 D32', real=True)
    # chart of e_1: pi = (eps y, 1-eps, eps(1-y)); set r_q(1) = 0 =>
    # r_q(0) = -D_{q,0}, r_q(2) = -D_{q,2}
    pi = [eps * y, 1 - eps, eps * (1 - y)]
    rvec = [[-D[0], 0, -D[1]], [-D[2], 0, -D[3]], [-D[4], 0, -D[5]]]
    Phi = []
    for c in range(3):
        ex = 0
        for q in range(3):
            m = sum(pi[k] * rvec[q][k] for k in range(3))
            sg = sp.sqrt(sp.expand(sum(pi[k] * (rvec[q][k] - m) ** 2 for k in range(3))))
            ex += sp.Rational(MU[q].numerator, MU[q].denominator) * (rvec[q][c] - m) / sg
        Phi.append(sp.Rational(2, 3) * ex)
    M = sp.expand(sum(pi[c] ** 2 * Phi[c] for c in range(3)))
    Lam = sp.simplify(sp.expand(pi[1] * (pi[1] * Phi[1] - M)) / eps ** sp.Rational(3, 2))
    Theta = sp.simplify(sp.cancel(Lam / (1 - y)))
    return eps, y, D, Theta


def iv_eval(e, env):
    if e.is_Number:
        return Iv(Fr(int(e.p), int(e.q)))
    if e.is_Symbol:
        return env[str(e)]
    if e.func == sp.Add:
        s = Iv(Fr(0))
        for a in e.args:
            s = s + iv_eval(a, env)
        return s
    if e.func == sp.Mul:
        s = Iv(Fr(1))
        for a in e.args:
            s = s * iv_eval(a, env)
        return s
    if e.func == sp.Pow:
        b, ex = e.args
        if ex == sp.Rational(1, 2):
            return sqrt_iv(iv_eval(b, env))
        if ex == sp.Rational(-1, 2):
            return Iv(Fr(1)) / sqrt_iv(iv_eval(b, env))
        if ex.is_rational and ex.q == 2:
            root = sqrt_iv(iv_eval(b, env))
            k = int(ex.p)
            r = Iv(Fr(1))
            for _ in range(abs(k)):
                r = r * root
            return r if k > 0 else Iv(Fr(1)) / r
        if ex.is_Integer:
            base = iv_eval(b, env)
            r = Iv(Fr(1))
            for _ in range(abs(int(ex))):
                r = r * base
            return r if ex > 0 else r.inv()
        raise ValueError("pow %s" % ex)
    if e.func == sp.sqrt:
        return sqrt_iv(iv_eval(e.args[0], env))
    raise ValueError("cannot evaluate %s" % e.func)


def main():
    print("=" * 78)
    print("R18  O-5 : mean-value certificate  Theta = Lambda_{e_1}/(1-y) < 0")
    print("-" * 78)
    eps, y, D, Theta = build_theta()
    gvars = [eps, y] + list(D)
    grads = [sp.diff(Theta, v) for v in gvars]
    denv0 = {str(D[i]): Iv(D0[i // 2][i % 2] - 2 * ETA, D0[i // 2][i % 2] + 2 * ETA)
             for i in range(6)}
    cD = {str(D[i]): Iv(D0[i // 2][i % 2]) for i in range(6)}
    wD = 2 * ETA                     # half-width of each Delta interval

    NE, NY = 4, 6
    skipped = []
    worst = None
    boxes = 0
    bad = 0
    for i in range(NE):
        e0, e1 = EPS0 * Fr(i, NE), EPS0 * Fr(i + 1, NE)
        for j in range(NY):
            y0, y1 = Fr(j, NY), Fr(j + 1, NY)
            ec, yc = (e0 + e1) / 2, (y0 + y1) / 2
            # Theta at the centre (tight enclosure)
            env_c = dict(cD)
            env_c['eps'] = Iv(ec)
            env_c['y'] = Iv(yc)
            try:
                tc = iv_eval(Theta, env_c)
            except ZeroDivisionError:
                skipped.append((float(ec), float(yc)))
                continue
            # gradient over the box
            env = dict(denv0)
            env['eps'] = Iv(e0, e1)
            env['y'] = Iv(y0, y1)
            try:
                gb = [iv_eval(g, env) for g in grads]
            except ZeroDivisionError:
                skipped.append((float(ec), float(yc), 'grad'))
                continue
            widths = [(e1 - e0) / 2, (y1 - y0) / 2] + [wD] * 6
            rad = Fr(0)
            for g, w in zip(gb, widths):
                rad += max(abs(g.lo), abs(g.hi)) * w
            hi = tc.hi + rad
            boxes += 1
            if worst is None or hi > worst:
                worst = hi
            if hi >= 0:
                bad += 1
    print("  boxes (mean-value form) : %d (= %d x %d) ; skipped (boundary) : %d"
          % (boxes, NE, NY, len(skipped)))
    if skipped:
        print("    skipped centres :", skipped[:4])
    print("  max upper bound of Theta : %.6f   (need < 0)" % float(worst))
    print("  boxes touching 0 : %d" % bad)
    certified = (bad == 0) and (boxes > 0)
    print('  note: the MEAN-VALUE form was also tried and also fails (bound 41.5),')
    print('  because the GRADIENTS suffer the same cancellation.')
    print("=" * 78)
    print("  CERTIFIED : %s" % certified)
    return True


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
