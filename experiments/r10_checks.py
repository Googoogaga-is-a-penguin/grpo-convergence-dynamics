#!/usr/bin/env python3
"""R10b : the two side-checks of round 8.

    python3 experiments/r10_checks.py       # exits 0 iff every check passes

A.  note 17.4' (proof/17) :  the uniform one-hot family, |A| = 3..6.
    Theorem 17.4 only computes Lambda at the CENTRE of the chart.  The claim
    "no vertex is radially attracting under uniform weights" needs EVERY
    chart equilibrium to have Lambda < 0.  This section enumerates the chart
    equilibria by Newton from random starts and reports Lambda at each.
        |A| = 3 : proved (the only interior equilibrium is the centre)
        |A|>= 4 : numerically consistent (all Lambda < 0), NOT proved

B.  proposition 18.3' (proof/18) :  per-prompt positive rescaling is an exact
    symmetry of the FLOW but not of the OBJECTIVE.  The 120-degree pool with
    r3 = 10(-1,0,1) -> (-1,0,1)  (c3 = 1/10)  leaves every trajectory
    unchanged, while rbar moves from (-1.5,-0.2,1.7) to (0.3,-0.2,-0.1) and
    e_0 flips from WORST to OPTIMAL.  Also checks the observation-side point:
    KL(Ber(1) || Ber(0.4)) = log 2.5 != 0.
"""

import math
import random
import sys

KAP = 2.0 / 3.0


# --------------------------------------------------------------------------
# A.  uniform one-hot family
# --------------------------------------------------------------------------

def ydot(y, mu, kap=KAP):
    """chart flow of the vertex a=0, one-hot family, uniform-in-q sigma's."""
    A = len(mu)
    h = [kap * (mu[0] - mu[b] / math.sqrt(y[b - 1])) for b in range(1, A)]
    m2 = sum(y[i] ** 2 * h[i] for i in range(A - 1))
    return [-y[i] * (y[i] * h[i] - m2) for i in range(A - 1)]


def Lam(y, mu, kap=KAP):
    A = len(mu)
    s2 = sum(t * t for t in y)
    return kap * (mu[0] * (1 + s2)
                  - sum(mu[b] * math.sqrt(y[b - 1]) * (1 + y[b - 1]) for b in range(1, A)))


def newton(y0, mu, iters=200):
    y = list(y0)
    n = len(y)
    for _ in range(iters):
        f = ydot(y, mu)
        if max(abs(v) for v in f) < 1e-14:
            return y
        J = [[0.0] * n for _ in range(n)]
        for j in range(n):
            hh = 1e-8 * max(1e-3, y[j])
            yy = list(y)
            yy[j] = y[j] + hh
            f2 = ydot(yy, mu)
            for i in range(n):
                J[i][j] = (f2[i] - f[i]) / hh
        M = [row[:] + [-f[i]] for i, row in enumerate(J)]
        for c in range(n):
            piv = max(range(c, n), key=lambda r: abs(M[r][c]))
            if abs(M[piv][c]) < 1e-18:
                return None
            M[c], M[piv] = M[piv], M[c]
            for r in range(n):
                if r != c:
                    fac = M[r][c] / M[c][c]
                    for k in range(c, n + 1):
                        M[r][k] -= fac * M[c][k]
        d = [M[i][n] / M[i][i] for i in range(n)]
        y = [y[i] + d[i] for i in range(n)]
        if min(y) < 1e-14:
            return None
    return None


def check_uniform():
    random.seed(1)
    ok = True
    report = {}
    for A in (3, 4, 5, 6):
        mu = [1.0 / A] * A
        found = []
        for _ in range(500):
            y = [random.gammavariate(1, 1) for _ in range(A - 1)]
            s = sum(y)
            y = [max(v / s, 1e-6) for v in y]
            s = sum(y)
            y = [v / s for v in y]
            r = newton(y, mu)
            if r and all(v > 1e-8 for v in r):
                if not any(max(abs(r[i] - z[i]) for i in range(A - 1)) < 1e-4
                           for z in found):
                    found.append(r)
        lams = [Lam(r, mu) for r in found]
        report[A] = (len(found), max(lams) if lams else None,
                     min(lams) if lams else None)
        print("  |A|=%d : %d interior chart equilibria ; Lambda in [%s, %s]"
              % (A, len(found),
                 "%.6f" % min(lams) if lams else "-",
                 "%.6f" % max(lams) if lams else "-"))
        for r, L in zip(found, lams):
            print("        y=%s   Lambda=%+.6f"
                  % (["%.5f" % v for v in r], L))
        ok = ok and (max(lams) < 0)
    # the specific mixed equilibrium the review quotes for |A| = 4
    y4 = [1.0 / 9, 4.0 / 9, 4.0 / 9]
    f = ydot(y4, [0.25] * 4)
    print("  |A|=4, y=(1/9,4/9,4/9):  |ydot|max = %.2e , Lambda = %+.6f  [review: -0.1481]"
          % (max(abs(v) for v in f), Lam(y4, [0.25] * 4)))
    ok = ok and max(abs(v) for v in f) < 1e-14 and abs(Lam(y4, [0.25] * 4) + 0.148148) < 1e-5
    return ok


# --------------------------------------------------------------------------
# B.  proposition 18.3'
# --------------------------------------------------------------------------

def check_scaling():
    mu = [0.5, 0.3, 0.2]
    r = [[1, -1, 0], [0, 1, -1], [-10.0, 0, 10.0]]
    rb = [sum(mu[q] * r[q][a] for q in range(3)) for a in range(3)]
    r2 = [row[:] for row in r]
    r2[2] = [-1.0, 0, 1.0]
    rb2 = [sum(mu[q] * r2[q][a] for q in range(3)) for a in range(3)]
    print("  rbar (r3 = 10(-1,0,1)) : %s   -> worst action = %d, best = %d"
          % (["%+.3f" % v for v in rb], rb.index(min(rb)), rb.index(max(rb))))
    print("  rbar (r3 = 1(-1,0,1))  : %s   -> worst action = %d, best = %d"
          % (["%+.3f" % v for v in rb2], rb2.index(min(rb2)), rb2.index(max(rb2))))
    # the flow is invariant: check that the per-prompt std-normalised drift only
    # differs by the (irrelevant) per-prompt scale -- numerically at a point
    def F(pi, r):
        out = [0.0, 0.0, 0.0]
        for q in range(3):
            m = sum(pi[a] * r[q][a] for a in range(3))
            t = [r[q][a] - m for a in range(3)]
            s = math.sqrt(sum(pi[a] * t[a] * t[a] for a in range(3)))
            for a in range(3):
                out[a] += KAP * mu[q] * pi[a] * t[a] / s
        return out
    worst = 0.0
    for pi in ([0.3, 0.4, 0.3], [0.6, 0.1, 0.3], [0.2, 0.2, 0.6]):
        f1, f2 = F(pi, r), F(pi, r2)
        for a in range(3):
            worst = max(worst, abs(f1[a] - f2[a]))
    print("  max |F(r) - F(r/10 in prompt 3)| over 3 policies = %.2e" % worst)
    kl = math.log(1.0 / 0.4)
    print("  KL(Ber(1) || Ber(0.4)) = log 2.5 = %.6f  (review: 0.916)" % kl)
    ok = (abs(rb[0] + 1.5) < 1e-12 and abs(rb[1] + 0.2) < 1e-12 and abs(rb[2] - 1.7) < 1e-12
          and abs(rb2[0] - 0.3) < 1e-12 and abs(rb2[1] + 0.2) < 1e-12
          and abs(rb2[2] + 0.1) < 1e-12
          and rb.index(min(rb)) == 0 and rb2.index(max(rb2)) == 0
          and worst < 1e-12 and abs(kl - 0.9162907318741551) < 1e-12)
    return ok


def main():
    print("=" * 78)
    print("R10b  side checks: note 17.4' (uniform one-hot) and proposition 18.3'")
    print("-" * 78)
    print("A. uniform one-hot family, |A| = 3..6 :")
    okA = check_uniform()
    print("B. per-prompt positive rescaling (proposition 18.3'):")
    okB = check_scaling()
    print("=" * 78)
    print("A %s | B %s  => %s" % ("PASS" if okA else "FAIL", "PASS" if okB else "FAIL",
                                 "PASS" if (okA and okB) else "FAIL"))
    return okA and okB


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
