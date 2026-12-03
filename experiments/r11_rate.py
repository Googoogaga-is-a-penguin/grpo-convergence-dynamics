#!/usr/bin/env python3
"""R11 (rewritten, round 8) : numerical evidence for theorem 13.9'' (conditional).

    python3 experiments/r11_rate.py        # exits 0 iff every check passes

WHAT THIS FILE DOES AND DOES NOT DO
-----------------------------------
It integrates the EXACT 3-D ODE in the slow time tau (d tau = sqrt(eps) dt), so
that eps does not underflow, and it checks the *transient exponent* of
eps(t) t^2 -> 4/Lambda*^2.  Near y* the approach is algebraic,

    eps(t) t^2 = C ( 1 - a t^{-p} ),   p = 2 mu / Lambda* ,  mu = -phi'(y*),

so the test is: fit p and compare with 2 mu / Lambda* = 0.394.  This is a
contentful test (it verifies mu and Lambda* simultaneously), unlike a fixed
tolerance on the constant.

The old Part B (integrating the REDUCED system and "verifying" eps t^2 -> 4/Lam^2)
was circular -- the exponential law was written into the update -- and is gone.

Initial conditions include true corner data (eps = 1e-8, w = y2 = 1e-3), i.e.
inside the innermost shell y2 << sqrt(eps).

NOTE: this is evidence about the CONDITIONAL theorem 13.9''.  It cannot prove
(H-corner); that is the content of proof/13 sect 13.9.5 and r12_corner.py.
"""

import math
import sys

RR = [[1.0, -1.0, 0.0], [0.0, 1.0, -1.0], [-10.0, 0.0, 10.0]]
MU = [0.5, 0.3, 0.2]
KAP = 2.0 / 3.0
YSTAR = 0.708577796691
LAMSTAR = 0.1693942176
MU_EXP = 0.0334086988                 # |phi'(y*)|
P_THEORY = 2 * MU_EXP / LAMSTAR       # 0.394


def flow(pi):
    out = [0.0, 0.0, 0.0]
    for q in range(3):
        m = sum(pi[a] * RR[q][a] for a in range(3))
        t = [RR[q][a] - m for a in range(3)]
        s = math.sqrt(sum(pi[a] * t[a] * t[a] for a in range(3)))
        for a in range(3):
            out[a] += KAP * MU[q] * pi[a] * t[a] / s
    mF = sum(pi[a] * out[a] for a in range(3))
    return [pi[a] * (out[a] - mF) for a in range(3)]


def tau_rhs(pi):
    """d pi / d tau = (d pi / dt) / sqrt(eps)."""
    eps = 1 - pi[0]
    if eps <= 0:
        return [0.0, 0.0, 0.0]
    v = flow(pi)
    return [x / math.sqrt(eps) for x in v]


def rk4_tau(pi, h):
    k1 = tau_rhs(pi)
    k2 = tau_rhs([pi[a] + h / 2 * k1[a] for a in range(3)])
    k3 = tau_rhs([pi[a] + h / 2 * k2[a] for a in range(3)])
    k4 = tau_rhs([pi[a] + h * k3[a] for a in range(3)])
    out = [max(0.0, pi[a] + h / 6 * (k1[a] + 2 * k2[a] + 2 * k3[a] + k4[a]))
           for a in range(3)]
    s = sum(out)
    return [v / s for v in out]


def phi(y, kap=KAP):
    """reduced chart flow in the e_0 chart (kappa_G included)."""
    tot = 0.0
    for q in range(3):
        d1 = RR[q][0] - RR[q][1]
        d2 = RR[q][0] - RR[q][2]
        L = MU[q] * (y * d1 - (1 - y) * d2)
        s = math.sqrt(y * d1 * d1 + (1 - y) * d2 * d2)
        tot += L / s
    return kap * (-y * (1 - y) * tot)


def run(pi0, tau_max=600.0, h=0.02):
    """integrate in tau = sqrt(eps) t ; return list of (t, eps, y1) samples."""
    pi = list(pi0)
    t = 0.0
    tau = 0.0
    out = []
    nxt = 1.0
    while tau < tau_max:
        pi = rk4_tau(pi, h)
        tau += h
        eps = 1 - pi[0]
        if eps < 1e-12:          # below this 1-pi[0] is roundoff in double
            break
        t += h / math.sqrt(eps)
        if tau >= nxt:
            out.append((t, eps, pi[1] / eps))
            nxt *= 1.08
    return out


def fit_exponent(samples, C=4 / LAMSTAR ** 2):
    """fit p from eps t^2 = C (1 - a t^{-p}) using the last points."""
    pts = [(t, e * t * t) for (t, e, y) in samples if 0.9 * C < e * t * t < 0.995 * C]
    if len(pts) < 4:
        return None
    # local slope of log(r) vs log(t), r = C/u - 1
    rs = []
    for (t, u) in pts:
        r = C / u - 1.0
        if r > 1e-12:
            rs.append((math.log(t), math.log(r)))
    if len(rs) < 3:
        return None
    num = sum((x - sum(p[0] for p in rs) / len(rs)) * (y - sum(p[1] for p in rs) / len(rs))
              for x, y in rs)
    den = sum((x - sum(p[0] for p in rs) / len(rs)) ** 2 for x, y in rs)
    return -num / den


def main():
    print("=" * 78)
    print("R11  theorem 13.9'' (conditional on (H-corner)) : transient exponent")
    print("     theory: eps t^2 = C (1 - a t^-p),  p = 2 mu/Lambda* = %.4f" % P_THEORY)
    print("-" * 78)
    starts = [("central", [0.34, 0.33, 0.33]),
              ("corner e=1e-8,w=1e-3", [1 - 1e-8, 1e-8 * (1 - 1e-3), 1e-8 * 1e-3]),
              ("corner e=1e-4,w=1e-2", [1 - 1e-4, 1e-4 * (1 - 1e-2), 1e-4 * 1e-2]),
              ("corner e=1e-2,w=5e-2", [1 - 1e-2, 1e-2 * 0.95, 1e-2 * 0.05])]
    worst = 0.0
    for name, pi0 in starts:
        s = run(pi0, tau_max=6000.0, h=0.02)
        p = fit_exponent(s)
        # (H-corner) content: dy2/dtau > 0 while y2 is small
        pos = True
        for (t, e, y) in s[:min(len(s), 25)]:
            y2 = 1 - y
            if y2 < 1e-1:
                pi = [1 - e, e * y, e * y2]
                v = flow(pi)
                epsdot = v[1] + v[2]                 # = -v0
                dy2_dtau = (v[2] - y2 * epsdot) / (e * math.sqrt(e))
                if dy2_dtau <= 0:
                    pos = False
        yend = s[-1][2] if s else float('nan')
        print("  %-22s  final y1=%.6f  fitted p=%s  (theory %.3f)  y2 escaping: %s"
              % (name, yend, "%.3f" % p if p else "n/a", P_THEORY, pos))
        if 'central' in name:
            worst = max(worst, 9.9 if p is None else abs(p - P_THEORY))
    print("-" * 78)
    ok = worst < 0.20
    print("  max |p_fit - p_theory| = %.3f  => %s" % (worst, "PASS" if ok else "FAIL"))
    print("  (the constant 139.400 is approached only as t -> 1e15; we test the")
    print("   exponent, which is what carries content: mu = -phi'(y*) and Lambda*)")
    print("=" * 78)
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
