#!/usr/bin/env python3
"""R17b / M6-1 : an explicit ball around the 120-degree pool (Theorem 13.26).

    python3 experiments/r17_ball.py        # exits 0 iff the radius is certified

WHAT IS CERTIFIED HERE
  A. the three margins at P0 (exact rationals / 40-digit values);
  B. an explicit rational radius eta_* for the two LOCAL conditions
        (ii) y* is hyperbolic and Lambda(y*) > 0,
        (iii) Psi_0(y*) < 0,
     via interval arithmetic on the derivatives over the ball
        B_eta = { |r_{q,a} - r^0_{q,a}| <= eta }   (mu fixed at mu_0).
  C. a numerical (NOT certified) check that (i) "no interior zero" holds on the
     ball; the rigorous version is the remaining piece and is flagged as such.

CONVENTION: everything in the e_0 chart, r_q = (r_q(0), r_q(1), r_q(2)),
Delta_{q,b} = r_q(0) - r_q(b), s_q = sqrt(y Delta_{q,1}^2 + (1-y) Delta_{q,2}^2).
"""

import math
import sys
from fractions import Fraction as Fr

KAP = Fr(2, 3)
MU = [Fr(1, 2), Fr(3, 10), Fr(1, 5)]
R0 = [[Fr(1), Fr(-1), Fr(0)],
      [Fr(0), Fr(1), Fr(-1)],
      [Fr(-10), Fr(0), Fr(10)]]
Y0 = 0.708577796691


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
            raise ZeroDivisionError("interval straddles 0")
        return Iv(1 / self.hi, 1 / self.lo)

    def __truediv__(self, o):
        return self * Iv.c(o).inv()

    def __rtruediv__(self, o):
        return Iv.c(o) * self.inv()

    def __repr__(self):
        return "[%.8f,%.8f]" % (float(self.lo), float(self.hi))


def sqrt_iv(x, prec=30):
    if x.lo < 0:
        raise ValueError("sqrt of negative")
    def lo(q):
        m, n = q.numerator, q.denominator
        k = math.isqrt(m * n * 10 ** (2 * prec))
        return Fr(k, n * 10 ** prec)
    def hi(q):
        m, n = q.numerator, q.denominator
        k = math.isqrt(m * n * 10 ** (2 * prec)) + 1
        return Fr(k, n * 10 ** prec)
    return Iv(lo(x.lo), hi(x.hi))


# ---------------------------------------------------------------- the functions
def deltas(R, q):
    """D_{q,1}, D_{q,2} as intervals (R is a 3x3 list of intervals)."""
    return R[q][0] - R[q][1], R[q][0] - R[q][2]


def phi(y, R, mu=MU, kap=KAP):
    """reduced chart flow (scalar), interval evaluation."""
    y = Iv.c(y)
    tot = Iv(Fr(0))
    for q in range(3):
        d1, d2 = deltas(R, q)
        L = mu[q] * (y * d1 - (1 - y) * d2)
        s = sqrt_iv(y * d1 * d1 + (1 - y) * d2 * d2)
        tot = tot + L / s
    return -(y * (1 - y)) * kap * tot


def Lam(y, R, mu=MU, kap=KAP):
    y = Iv.c(y)
    tot = Iv(Fr(0))
    for b in (1, 2):
        h = Iv(Fr(0))
        for q in range(3):
            d1, d2 = deltas(R, q)
            s = sqrt_iv(y * d1 * d1 + (1 - y) * d2 * d2)
            h = h + mu[q] * (R[q][0] - R[q][b]) / s
        h = kap * h
        w = y if b == 1 else (1 - y)
        tot = tot + w * h + w * w * h
    return tot


def psi0(y, R, mu=MU, kap=KAP):
    y = Iv.c(y)
    rb = [sum(mu[q] * R[q][a] for q in range(3)) for a in range(3)]
    delta1 = rb[0] - rb[1]
    delta2 = rb[0] - rb[2]
    lin = y * delta1 + (1 - y) * delta2
    return lin * Lam(y, R, mu, kap)


def box(R0, eta):
    """interval box for the rewards: each entry +- eta."""
    return [[Iv(R0[q][a] - eta, R0[q][a] + eta) for a in range(3)] for q in range(3)]


def phi_parts(y, R, mu=MU, kap=KAP):
    """returns (phi, dphi/dy, [dphi/dr_{q,a} for q,a in 9]) evaluated as intervals."""
    y = Iv.c(y)
    G = Iv(Fr(0)); Gy = Iv(Fr(0))
    Gr = [Iv(Fr(0)) for _ in range(9)]
    for q in range(3):
        d1, d2 = deltas(R, q)
        s = sqrt_iv(y * d1 * d1 + (1 - y) * d2 * d2)
        L = mu[q] * (y * d1 - (1 - y) * d2)
        G = G + L / s
        dLdy = mu[q] * (d1 + d2)
        dsdy = (d1 * d1 - d2 * d2) / (2 * s)
        Gy = Gy + dLdy / s - L * dsdy / (s * s)
        # reward partials
        for a in range(3):
            if a == 0:
                dd1, dd2 = Iv(1), Iv(0)      # d Delta_{q,1}, d Delta_{q,2}
            elif a == 1:
                dd1, dd2 = Iv(-1), Iv(0)
            else:
                dd1, dd2 = Iv(0), Iv(-1)
            dL = mu[q] * (y * dd1 - (1 - y) * dd2)
            ds = (2 * y * d1 * dd1 + 2 * (1 - y) * d2 * dd2) / (2 * s)
            Gr[3 * q + a] = Gr[3 * q + a] + dL / s - L * ds / (s * s)
    phi = -(y * (1 - y)) * kap * G
    dphi = -(1 - 2 * y) * kap * G - y * (1 - y) * kap * Gy
    dr = [-y * (1 - y) * kap * g for g in Gr]
    return phi, dphi, dr


def Lam_parts(y, R, mu=MU, kap=KAP):
    y = Iv.c(y)
    tot = Iv(Fr(0)); ty = Iv(Fr(0))
    tr = [Iv(Fr(0)) for _ in range(9)]
    for b in (1, 2):
        w = y if b == 1 else (1 - y)
        dw = Iv(1) if b == 1 else Iv(-1)
        h = Iv(Fr(0)); hy = Iv(Fr(0)); hr = [Iv(Fr(0)) for _ in range(9)]
        for q in range(3):
            d1, d2 = deltas(R, q)
            s = sqrt_iv(y * d1 * d1 + (1 - y) * d2 * d2)
            D = R[q][0] - R[q][b]
            h = h + mu[q] * D / s
            dsdy = (d1 * d1 - d2 * d2) / (2 * s)
            hq_y = -mu[q] * D * dsdy / (s * s)
            hy = hy + hq_y
            for a in range(3):
                if a == 0:
                    dD = Iv(1)
                elif a == b:
                    dD = Iv(-1)
                else:
                    dD = Iv(0)
                dd1 = Iv(1) if a == 0 else (Iv(-1) if a == 1 else Iv(0))
                dd2 = Iv(1) if a == 0 else (Iv(-1) if a == 2 else Iv(0))
                ds = (2 * y * d1 * dd1 + 2 * (1 - y) * d2 * dd2) / (2 * s)
                hr[3 * q + a] = hr[3 * q + a] + mu[q] * (dD / s - D * ds / (s * s))
        h = kap * h; hy = kap * hy
        hr = [kap * x for x in hr]
        tot = tot + (w + w * w) * h
        ty = ty + (dw + 2 * w * dw) * h + (w + w * w) * hy
        for i in range(9):
            tr[i] = tr[i] + (w + w * w) * hr[i]
    return tot, ty, tr


def psi_parts(y, R, mu=MU, kap=KAP):
    y = Iv.c(y)
    rb = [sum(mu[q] * R[q][a] for q in range(3)) for a in range(3)]
    dl1, dl2 = rb[0] - rb[1], rb[0] - rb[2]
    lin = y * dl1 + (1 - y) * dl2
    dlin = dl1 - dl2
    Lam, Ly, Lr = Lam_parts(y, R, mu, kap)
    psi = lin * Lam
    py = dlin * Lam + lin * Ly
    pr = []
    for i in range(9):
        q, a = divmod(i, 3)
        if a == 0:
            dlin_r = mu[q]
        elif a == 1:
            dlin_r = -mu[q]
        else:
            dlin_r = -mu[q]
        pr.append(dlin_r * Lam + lin * Lr[i])
    return psi, py, pr


def main():
    print("=" * 78)
    print("R17b  M6-1 : explicit ball around the 120-degree pool")
    print("-" * 78)
    Y = Iv(Fr(708577796691, 10 ** 12))
    R0i = [[Iv(x) for x in row] for row in R0]
    phi0, dphi0, _ = phi_parts(Y, R0i)
    L0, Ly0, _ = Lam_parts(Y, R0i)
    P0, Py0, _ = psi_parts(Y, R0i)
    print("A. margins at P0:")
    print("   phi(y*)    = %s" % phi0)
    print("   phi'(y*)   = %s" % dphi0)
    print("   Lambda(y*) = %s" % L0)
    print("   Psi_0(y*)  = %s" % P0)
    gamma0 = -dphi0.hi
    lam0 = L0.lo
    psi0m = -P0.hi
    print("   margins: gamma0=%.6f  Lambda0=%.6f  -Psi0=%.6f"
          % (float(gamma0), float(lam0), float(psi0m)))

    print()
    print("B. explicit radius (mean-value / interval bounds)")
    eta_ok = None
    for eta in (Fr(1, 100), Fr(1, 200), Fr(1, 1000), Fr(1, 10 ** 4),
                Fr(1, 10 ** 5), Fr(1, 10 ** 6)):
        B = box(R0, eta)
        # the window must stay inside the basin of y* (phi' < 0): shrink until monotone
        rho = None
        for cand in (Fr(1, 100), Fr(1, 1000), Fr(1, 10**4), Fr(1, 10**5)):
            Yw = Iv(Y.lo - cand, Y.hi + cand)
            _, dw, _ = phi_parts(Yw, B)
            if dw.hi < 0:
                rho = cand
                break
        if rho is None:
            continue
        Ywin = Iv(Y.lo - rho, Y.hi + rho)
        # gamma = inf(-dphi/dy) over window x box
        _, dphi_w, dphi_r_w = phi_parts(Ywin, B)
        gamma = -dphi_w.hi
        A1 = max(max(abs(x.lo), abs(x.hi)) for x in dphi_r_w)
        if gamma <= 0:
            print("   eta=%-8s : phi not monotone on the window" % str(float(eta)))
            continue
        drift = eta * A1 / gamma
        # variation of Lambda and Psi over y in the window and r in the box
        Lw, Lyw, Lrw = Lam_parts(Ywin, B)
        Pw, Pyw, Prw = psi_parts(Ywin, B)
        Ly_max = max(abs(Lyw.lo), abs(Lyw.hi))
        Lr_max = max(max(abs(x.lo), abs(x.hi)) for x in Lrw)
        Py_max = max(abs(Pyw.lo), abs(Pyw.hi))
        Pr_max = max(max(abs(x.lo), abs(x.hi)) for x in Prw)
        lam_new = lam0 - (Ly_max * drift + Lr_max * eta)
        psi_new = psi0m - (Py_max * drift + Pr_max * eta)
        # also the range of Lambda/Psi over the window (weaker but direct)
        lam_worst = min(Lw.lo, lam0) - (Ly_max * drift + Lr_max * eta)
        print("   eta=%-8s gamma=%.4f A1=%.4f drift=%.2e | Ly=%.2f Lr=%.2f| "
              "Lambda_min=%.4f  -Psi_min=%.4f"
              % (str(float(eta)), float(gamma), float(A1), float(drift),
                 float(Ly_max), float(Lr_max), float(lam_new), float(psi_new)))
        if lam_new > 0 and psi_new > 0 and drift <= rho:
            eta_ok = eta
            break
    print("   => certified eta for (ii)+(iii) : %s" % eta_ok)

    print()
    print("C. (i) 'no interior zero' on the ball : certified ELSEWHERE (see below)")
    import random
    random.seed(2)
    worst = 1e9
    for _ in range(120):
        Rr = [[float(R0[q][a]) + random.uniform(-0.02, 0.02) for a in range(3)]
              for q in range(3)]
        best = 1e9
        for i in range(1, 50):
            for j in range(1, 50 - i):
                pi = [i / 50, j / 50, (50 - i - j) / 50]
                F = [0.0, 0.0, 0.0]
                for q in range(3):
                    m = sum(pi[c] * Rr[q][c] for c in range(3))
                    t = [Rr[q][c] - m for c in range(3)]
                    sg = math.sqrt(sum(pi[c] * t[c] ** 2 for c in range(3)))
                    for a in range(3):
                        F[a] += float(KAP) * float(MU[q]) * pi[a] * t[a] / sg
                best = min(best, max(abs(x) for x in F))
        worst = min(worst, best)
    print("   min over 120 pools (eta=0.02) of the grid residual : %.3e" % worst)
    print("   NOTE (round 26+): (i) is NOT certified in this script any more.")
    print("        The certificate is experiments/r19_equilibrium_cert.py: no interior")
    print("        equilibrium for EVERY pool in the ball (Xi >= 7.1568e7).  What stays")
    print("        numerical here is only the sanity grid above.")
    print("=" * 78)
    print("A margins ; B certified radius %s ; C (i) certified in r19_equilibrium_cert.py" % eta_ok)
    return eta_ok is not None


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
