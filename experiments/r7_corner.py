#!/usr/bin/env python3
"""U1: the corner at y_2 -> 0 in the e_0 chart of the 120-degree pool.

    python3 experiments/r7_corner.py       # exits 0 iff every check passes

SETTING.  Chart of the vertex e_0 :  eps = 1 - pi_0 ,  y_b = pi_b/eps  (b = 1,2),
y_1 + y_2 = 1.  The corner in question is y_2 -> 0  ( i.e. pi_2 << pi_1 ), which
is exactly where the e_0 chart overlaps the EDGE {0,1}.

    h_b = kap * sum_q mu_q Delta_{q,b} / s_q ,   s_q = sqrt(y_1 D_{q,1}^2 + y_2 D_{q,2}^2)
    Delta_{q,b} = r_q(0) - r_q(b) ,              kap = 2/3
    ydot_2 = -y_2 ( y_2 h_2 - <y^2,h> )  + O(eps)    (tau-time, Prop 13.2(4))

WHAT IS COMPUTED HERE (exactly, sympy)

  (1)  h_1|_{y_2=0} = kap * sum_q mu_q sgn(Delta_{q,1}) = kap * Sigma_{01} = 0 ,
       because the edge {0,1} is the DEGENERATE edge of this pool.  Hence
       <y^2,h>|_{y_2=0} = y_1^2 h_1 + y_2^2 h_2 = 0   ->  the O(y_2) term vanishes.

  (2)  the first-order coefficients, giving

           ydot_2 = -Xi * y_2^2 + O(y_2^3) ,     Xi = -0.225  (120-degree pool)

       i.e. the corner REPELS quadratically with coefficient 0.225 > 0.

  (3)  numerical confirmation against the full ODE.

  (4)  the size of the O(eps) remainder: the quadratic term dominates once
       y_2 >> sqrt(eps), which is the third blow-up w = y_2/sqrt(eps).
"""

import math
import sys

import mpmath as mp
import sympy as sp

mp.mp.dps = 40

RR = [[1, -1, 0], [0, 1, -1], [-10, 0, 10]]
MU = [sp.Rational(1, 2), sp.Rational(3, 10), sp.Rational(1, 5)]
KAP = sp.Rational(2, 3)


def derive():
    y2 = sp.Symbol('y2', positive=True)
    y1 = 1 - y2
    D = [[RR[q][0] - RR[q][1], RR[q][0] - RR[q][2]] for q in range(3)]
    s = [sp.sqrt(y1 * D[q][0] ** 2 + y2 * D[q][1] ** 2) for q in range(3)]
    h = [sp.simplify(KAP * sum(MU[q] * D[q][j] / s[q] for q in range(3))) for j in range(2)]
    hbar2 = sp.simplify(y1 ** 2 * h[0] + y2 ** 2 * h[1])          # <y^2,h>
    return y2, D, h, hbar2


def main():
    print("=" * 78)
    print("U1  corner y_2 -> 0 in the e_0 chart (120-degree pool)")
    y2, D, h, hbar2 = derive()
    print("    Delta_{q,1}, Delta_{q,2} :", D)
    # (1) h_1 at the corner
    h1_0 = sp.simplify(sp.limit(h[0], y2, 0))
    h2_0 = sp.simplify(sp.limit(h[1], y2, 0))
    print("    h_1 (y_2 -> 0) = %s   = kap * Sigma_{01} = 0  (degenerate edge)" % h1_0)
    print("    h_2 (y_2 -> 0) = %s  (finite)" % sp.nsimplify(h2_0))
    print("    <y^2,h> (y_2 -> 0) = %s" % sp.simplify(sp.limit(hbar2, y2, 0)))
    # (2) coefficients
    c1 = sp.simplify(sp.limit(sp.diff(hbar2, y2), y2, 0))         # <y^2,h> = c1*y2 + O(y2^2)
    print("    <y^2,h> = (%.10f) y_2 + O(y_2^2)" % float(c1))
    Xi = sp.simplify(h2_0 - c1)                                   # ydot_2 = -Xi y_2^2 + ...
    print("    Xi := h_2|_0 - [y_2]-coeff of <y^2,h> = %.10f" % float(Xi))
    print("    =>  ydot_2 = %+.10f * y_2^2 + O(y_2^3)   (tau-time)" % float(-Xi))
    rep = -Xi > 0
    print("    corner is %s" % ("REPELLING (quadratic)" if rep else "ATTRACTING"))
    # (3) numeric confirmation from the full ODE
    rr = [[float(x) for x in r] for r in RR]
    mus = [float(x) for x in MU]

    def flow(pi):
        A = 3
        Phi = [0.0] * A
        for q in range(3):
            m = sum(pi[a] * rr[q][a] for a in range(A))
            t = [rr[q][a] - m for a in range(A)]
            s = math.sqrt(sum(pi[a] * t[a] ** 2 for a in range(A)))
            for a in range(A):
                Phi[a] += (2 / 3) * mus[q] * t[a] / s
        m2 = sum(pi[a] ** 2 * Phi[a] for a in range(A))
        return [pi[a] * (pi[a] * Phi[a] - m2) for a in range(A)]

    print("    numeric check (full ODE, tau = eps^{1/2} t):")
    print("      %-10s %-12s %-14s %-14s" % ("eps", "y_2", "ydot_2/y_2^2", "predicted"))
    worst = 0.0
    for eps in (1e-3, 1e-5, 1e-7):
        for yv in (1e-2, 1e-3, 1e-4):
            pi = [1 - eps, eps * (1 - yv), eps * yv]
            v = flow(pi)
            #  dy_2/dtau = (pidot_2 - y_2 epsdot)/eps / sqrt(eps)
            epsdot = -v[0]
            dy2dt = (v[2] - yv * epsdot) / eps
            dy2dtau = dy2dt / math.sqrt(eps)
            num = dy2dtau / yv ** 2
            pred = float(-Xi)
            if yv >= 1e-3:
                worst = max(worst, abs(num - pred))
            print("      %-10.0e %-12.0e %-14.6f %-14.6f" % (eps, yv, num, pred))
    print("    max deviation (y_2 >= 1e-3): %.4f  (expected small; O(y_2) correction)" % worst)
    # (4) where the quadratic term dominates the O(eps) remainder
    print()
    print("    the O(eps) remainder in the tau-equation is beaten by the quadratic")
    print("    term once  %.3f*y_2^2 >> eps ,  i.e.  y_2 >> %.2f*sqrt(eps)."
          % (float(-Xi), math.sqrt(1.0 / float(-Xi))))
    ok = (sp.simplify(h1_0) == 0) and rep and worst < 0.05
    print("=" * 78)
    print("SUMMARY  U1 %s" % ("PASS" if ok else "FAIL"))
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
