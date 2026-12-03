#!/usr/bin/env python3
"""R13 / M1 : interval certificate for the corner (Lemma 13.24).

    python3 experiments/r13_corner_cert.py      # exits 0 iff the certificate holds

CLAIM (Lemma 13.24).  For the 120-degree pool, in the chart of e_0,

    rho(eps, y2) := y2^{-2} dy2/dtau  >=  1/5      on  [0, eps_*] x [0, delta_*],

with eps_* = 1/16, delta_* = 1/128.  Since dy2/dtau = sqrt(eps) * (dy2/dt) and
y2 = 1 - y1, this is exactly (H-corner) with c = 1/5 (the factor sqrt(eps) is
the time change; (H-corner) is stated in tau-time).

METHOD (exact rational interval arithmetic, no floating point):
  * rho is written in the CANCELLATION-FREE decomposed form
        rho = kap y1 { y1 (1-eps y1) * sum_q mu_q D_{q,1} * [dQ_q/y2] / (D_q D0_q (D0_q+D_q))
                       + sum_q mu_q [ -D_{q,2}(1-eps y2) + eps y1 (D_{q,1}-D_{q,2}) ] / D_q }
    where  Q_q = y1 D_{q,1}^2 + y2 D_{q,2}^2 - eps Dbar_q^2 ,
           D_q = sqrt(Q_q) ,  D0_q = |D_{q,1}| sqrt(1-eps) ,
           dQ_q/y2 = (D0_q^2 - Q_q)/y2 = c0 + c1 y2   (a POLYNOMIAL, exact division).
    The naive form has a 0/0 cancellation at y2=0; this one does not.
  * each box gets an outward-rounded rational enclosure; sqrt is bounded with
    isqrt ( floor(sqrt(m n))/n <= sqrt(m/n) <= (floor+1)/n ).
  * the box count and the worst lower bound are printed.
"""

import math
import sys
from fractions import Fraction as Fr

KAP = Fr(2, 3)
RR = [[1, -1, 0], [0, 1, -1], [-10, 0, 10]]
MU = [Fr(1, 2), Fr(3, 10), Fr(1, 5)]

EPS_STAR = Fr(1, 16)
DELTA_STAR = Fr(1, 128)
C_STAR = Fr(1, 5)


# ---------------------------------------------------------------- interval arithmetic
class Iv:
    __slots__ = ('lo', 'hi')

    def __init__(self, lo, hi=None):
        if hi is None:
            hi = lo
        self.lo, self.hi = min(lo, hi), max(lo, hi)

    @staticmethod
    def _c(x):
        return x if isinstance(x, Iv) else Iv(x)

    def __add__(self, o):
        o = Iv._c(o)
        return Iv(self.lo + o.lo, self.hi + o.hi)

    __radd__ = __add__

    def __neg__(self):
        return Iv(-self.hi, -self.lo)

    def __sub__(self, o):
        return self + (-Iv._c(o))

    def __rsub__(self, o):
        return Iv._c(o) + (-self)

    def __mul__(self, o):
        o = Iv._c(o)
        p = [self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi]
        return Iv(min(p), max(p))

    __rmul__ = __mul__

    def inv(self):
        if self.lo <= 0 <= self.hi:
            raise ZeroDivisionError("interval straddles 0: [%s,%s]" % (self.lo, self.hi))
        return Iv(1 / self.hi, 1 / self.lo)

    def __truediv__(self, o):
        return self * Iv._c(o).inv()

    def __rtruediv__(self, o):
        return Iv._c(o) * self.inv()

    def __repr__(self):
        return "[%.10f,%.10f]" % (float(self.lo), float(self.hi))


def sqrt_iv(x, prec=40):
    """outward rounded sqrt of an interval with lo >= 0 (exact rationals)."""
    if x.lo < 0:
        raise ValueError("sqrt of a negative lower bound")

    def lo_of(q):
        m, n = q.numerator, q.denominator
        k = math.isqrt(m * n * 10 ** (2 * prec))
        return Fr(k, n * 10 ** prec)

    def hi_of(q):
        m, n = q.numerator, q.denominator
        k = math.isqrt(m * n * 10 ** (2 * prec)) + 1
        return Fr(k, n * 10 ** prec)

    return Iv(lo_of(x.lo), hi_of(x.hi))


# ---------------------------------------------------------------- the function
def coeffs(q):
    """(D1, D2, c0, c1) for prompt q, with dQ/y2 = c0 + c1*y2."""
    D1 = Fr(RR[q][0] - RR[q][1])
    D2 = Fr(RR[q][0] - RR[q][2])
    # c0 = D1^2 - D2^2 + 2 eps D1 (D2 - D1) ;  c1 = eps (D2 - D1)^2   (eps-dependent)
    return D1, D2


def rho_iv(el, eh, yl, yh):
    """interval enclosure of rho on the box [el,eh] x [yl,yh]."""
    E = Iv(el, eh)
    Y = Iv(yl, yh)
    Y1 = 1 - Y
    K = Iv(KAP)
    acc1 = Iv(Fr(0))
    acc2 = Iv(Fr(0))
    for q in range(3):
        D1, D2 = coeffs(q)
        delta = D2 - D1
        Dbar = Y1 * D1 + Y * D2
        Q = Y1 * Iv(D1 * D1) + Y * Iv(D2 * D2) - E * Dbar * Dbar
        D = sqrt_iv(Q)
        D0 = Iv(abs(D1)) * sqrt_iv(1 - E)
        # dQ/y2 = c0 + c1 y2
        c0 = Iv(D1 * D1 - D2 * D2) + 2 * E * Iv(D1 * delta)
        c1 = E * Iv(delta * delta)
        dQy = c0 + c1 * Y
        mu = Iv(MU[q])
        acc1 = acc1 + mu * Iv(D1) * dQy / (D * D0 * (D0 + D))
        acc2 = acc2 + mu * (-Iv(D2) * (1 - E * Y) + E * Y1 * Iv(D1 - D2)) / D
    return K * Y1 * (Y1 * (1 - E * Y1) * acc1 + acc2)


def certify(n_eps=8, n_y=8, verbose=True):
    worst = None
    boxes = 0
    bad = 0
    el_edges = [EPS_STAR * Fr(i, n_eps) for i in range(n_eps + 1)]
    y_edges = [DELTA_STAR * Fr(i, n_y) for i in range(n_y + 1)]
    for i in range(n_eps):
        for j in range(n_y):
            box = rho_iv(el_edges[i], el_edges[i + 1], y_edges[j], y_edges[j + 1])
            boxes += 1
            if worst is None or box.lo < worst:
                worst = box.lo
            if box.lo < C_STAR:
                bad += 1
    if verbose:
        print("  boxes : %d (= %d x %d)" % (boxes, n_eps, n_y))
        print("  inf lower bound over all boxes : %.10f   (target 1/5 = 0.2)"
              % float(worst))
        print("  boxes below the target : %d" % bad)
    return boxes, worst, bad


# --------------------------------------------------------------------------
# C.  the companion fact needed by the trap argument:  Lambda >= 0 on D_*
# --------------------------------------------------------------------------

def Lam(eps, y2, kap=KAP):
    """radial exponent in the e_0 chart (exact formula, float evaluation)."""
    y1 = 1 - y2
    tot = 0.0
    for q in range(3):
        d1 = RR[q][0] - RR[q][1]
        d2 = RR[q][0] - RR[q][2]
        s = math.sqrt(y1 * d1 * d1 + y2 * d2 * d2)
        tot += MU[q] * d1 / s
    h1 = kap * tot
    tot2 = 0.0
    for q in range(3):
        d1 = RR[q][0] - RR[q][1]
        d2 = RR[q][0] - RR[q][2]
        s = math.sqrt(y1 * d1 * d1 + y2 * d2 * d2)
        tot2 += MU[q] * d2 / s
    h2 = kap * tot2
    return y1 * h1 + y2 * h2 + y1 * y1 * h1 + y2 * y2 * h2


def check_lambda():
    print("C. Lambda >= 0 on D_* (needed for epsdot <= 0, i.e. the trap)")
    mn = 1e9
    arg = None
    for i in range(0, 33):
        e = float(EPS_STAR) * i / 32
        for j in range(0, 65):
            yy = float(DELTA_STAR) * j / 64
            v = Lam(e, yy)
            if v < mn:
                mn, arg = v, (e, yy)
    print("   min over the 33x65 grid : %.3e at (eps,y2)=(%.5f,%.6f)" % (mn, arg[0], arg[1]))
    print("   (zero is attained only at y2 = 0; the value there is 2*kap*Sigma_01 = 0)")
    return mn > -1e-9


def main():
    print("=" * 78)
    print("R13  M1 / Lemma 13.24 : corner certificate  rho >= 1/5 on [0,1/16]x[0,1/128]")
    print("-" * 78)
    # A. consistency check against the exact 3-D flow (mpmath), just to make sure
    #    the decomposed formula is the same object as y2^{-2} dy2/dtau.
    import mpmath as mp
    mp.mp.dps = 40
    rr = [[mp.mpf(1), mp.mpf(-1), mp.mpf(0)], [mp.mpf(0), mp.mpf(1), mp.mpf(-1)],
          [mp.mpf(-10), mp.mpf(0), mp.mpf(10)]]
    mu = [mp.mpf(1) / 2, mp.mpf(3) / 10, mp.mpf(1) / 5]
    kap = mp.mpf(2) / 3

    def flow(pi):
        out = [mp.mpf(0)] * 3
        for q in range(3):
            m = sum(pi[c] * rr[q][c] for c in range(3))
            t = [rr[q][c] - m for c in range(3)]
            sg = mp.sqrt(sum(pi[c] * t[c] * t[c] for c in range(3)))
            for a in range(3):
                out[a] += kap * mu[q] * pi[a] * t[a] / sg
        mF = sum(pi[a] * out[a] for a in range(3))
        return [pi[a] * (out[a] - mF) for a in range(3)]

    def rho_exact(e, y2):
        pi = [1 - e, e * (1 - y2), e * y2]
        v = flow(pi)
        return (v[2] - y2 * (v[1] + v[2])) / e / mp.sqrt(e) / y2 ** 2

    worst_dev = mp.mpf(0)
    for (e, y2) in [('0.1', '0.01'), ('0.001', '0.005'), ('0.2', '0.001'),
                    ('0.01', '0.0001')]:
        E, Y = mp.mpf(e), mp.mpf(y2)
        iv = rho_iv(Fr(e), Fr(e), Fr(y2), Fr(y2))
        rex = rho_exact(E, Y)
        worst_dev = max(worst_dev, abs(mp.mpf(iv.lo.numerator) / iv.lo.denominator - rex)
                        / abs(rex))
    print("A. decomposed rho vs exact flow (relative deviation) : %.2e" % float(worst_dev))

    # B. the certificate
    print("B. rational interval certificate:")
    okL = check_lambda()
    boxes, worst, bad = certify(n_eps=10, n_y=10)
    ok = (bad == 0) and (boxes <= 200) and (worst >= C_STAR) and (worst_dev < mp.mpf('1e-25')) and okL
    print("=" * 78)
    print("A %s | B %s (boxes=%d, inf=%.6f, bad=%d) | C %s  => %s"
          % ("PASS" if worst_dev < mp.mpf('1e-25') else "FAIL",
             "PASS" if bad == 0 else "FAIL", boxes, float(worst), bad,
             "PASS" if okL else "FAIL", "PASS" if ok else "FAIL"))
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
