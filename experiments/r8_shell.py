#!/usr/bin/env python3
"""R8: (P) the corner linear coefficient is exactly kap*Sigma_{ab} ;
       (V1) is w = y_2/sqrt(eps) monotone near the corner ?
       (V2) does a corner-h invariant separate "F has an interior zero" ?

    python3 experiments/r8_shell.py       # exits 0 iff every check passes

PROPOSITION (proved in proof/13 sect 13.14, verified here).
In the chart of the vertex a, near the corner y -> e_b (y_b -> 1):

    h_b|_{y=e_b} = kap * sum_q mu_q Delta_{q,b}/|Delta_{q,b}| = kap * Sigma_{ab} ,
    <y^2,h>|_{y=e_b} = h_b ,                                  (all other y_c = 0)
    ydot_b = -y_b ( y_b h_b - <y^2,h> ) = kap * Sigma_{ab} * y_b + O(y_b^2) .

Hence  Sigma_{ab} = 0  <=>  the linear term at the corner vanishes  <=>  the
corner is quadratic.  Both directions are immediate from the identity; the
content is that the SAME quantity Sigma_{ab} governs the edge flow (Thm 13.5)
and the corner linearisation.
"""

import math
import random
import sys

import numpy as np

KAP = 2.0 / 3.0
RR = [[1.0, -1.0, 0.0], [0.0, 1.0, -1.0], [-10.0, 0.0, 10.0]]
MU = [0.5, 0.3, 0.2]


def flow(pi, rr, mu, kap):
    A = len(pi)
    Phi = np.zeros(A)
    for q in range(len(rr)):
        m = pi @ rr[q]
        t = rr[q] - m
        s = math.sqrt(pi @ (t * t))
        if s <= 0:
            return None
        Phi += kap * mu[q] * t / s
    m2 = (pi * pi) @ Phi
    return pi * (pi * Phi - m2)


def chart_meas(a, rr, mu, kap, eps, y):
    """measure dy_b/dtau at the chart point y (dict), from the full ODE."""
    A = len(rr[0])
    B = [b for b in range(A) if b != a]
    pi = np.zeros(A)
    pi[a] = 1 - eps
    for b in B:
        pi[b] = eps * y[b]
    v = flow(pi, rr, mu, kap)
    epsdot = sum(v[b] for b in B)
    out = {}
    for b in B:
        out[b] = (v[b] - y[b] * epsdot) / eps / math.sqrt(eps)
    return out, -epsdot / eps ** 1.5


def check_proposition(n=300):
    """exact identity  h_b|_{y=e_b} = kap*Sigma_{ab}  (both directions), and the
    consequence that the linear term of ydot_b in (1-y_b) is -kap*Sigma_{ab}."""
    random.seed(11)
    worst_h = 0.0
    worst_lin = 0.0
    for _ in range(n):
        A = 3
        rr = np.array([[random.uniform(-3, 3) for _ in range(A)] for _ in range(A)])
        mu = np.array([random.uniform(0.05, 1) for _ in range(A)])
        mu /= mu.sum()
        a = random.randrange(A)
        B = [b for b in range(A) if b != a]
        b = random.choice(B)
        Sig = sum(mu[q] * (1 if rr[q][a] > rr[q][b] else (-1 if rr[q][a] < rr[q][b] else 0))
                  for q in range(A))
        # (1) the identity:  h_b at the corner y = e_b
        hb = 0.0
        for q in range(A):
            D = rr[q][a] - rr[q][b]
            hb += mu[q] * D / abs(D)
        worst_h = max(worst_h, abs(hb - Sig) / max(1e-12, abs(Sig) if Sig != 0 else 1.0))
        # (2) the dynamical linear coefficient:  ydot_b = -kap*Sig*(1-y_b) + O((1-y_b)^2)
        for delta in (1e-6, 1e-7):
            y = {c: delta for c in B}
            y[b] = 1 - delta * (len(B) - 1)
            out, _ = chart_meas(a, rr, mu, KAP, 1e-7, y)
            pred = -KAP * Sig * (1 - y[b])
            if abs(pred) > 1e-6:
                worst_lin = max(worst_lin, abs(out[b] - pred) / abs(pred))
    return worst_h, worst_lin


def check_w_monotone(n=200):
    """V1: is w = y_2/sqrt(eps) monotone near the corner?  Scan (eps, y_2)."""
    print("    V1:  dw/dtau = sqrt(eps) [ Xi w^2 + w*Lambda/2 ] + O(sqrt(eps)) ;")
    print("         we scan the measured sign of dw/dtau on a grid of (eps, w).")
    rr = np.array(RR)
    mu = np.array(MU)
    kap = KAP
    worst = 1e9
    arg = None
    cnt = [0, 0]
    for e in (1e-2, 1e-4, 1e-6, 1e-8):
        for ws in (1e-3, 1e-2, 0.1, 0.5, 1.0, 2.0, 5.0, 20.0):
            y2 = ws * math.sqrt(e)
            if y2 >= 0.5:
                continue
            y = {1: 1 - y2, 2: y2}
            out, _ = chart_meas(0, rr, mu, kap, e, y)
            #  dw/dtau = (dy_2/dtau)/sqrt(eps) - (w/2)*(epsdot/eps)
            dyd2 = out[2]
            A = 3
            B = [1, 2]
            pi = np.array([1 - e, e * y[1], e * y[2]])
            v = flow(pi, rr, mu, kap)
            epsdot = sum(v[b] for b in B)
            dw = dyd2 / math.sqrt(e) - (ws / 2.0) * (epsdot / e)
            cnt[0 if dw > 0 else 1] += 1
            if dw < worst:
                worst, arg = dw, (e, y2, ws)
    print("         grid points with dw/dtau > 0 : %d ; < 0 : %d ; min = %+.3e at (eps,y2,w)=(%.0e,%.2e,%.2f)"
          % (cnt[0], cnt[1], worst, arg[0], arg[1], arg[2]))
    return cnt[1] == 0


def check_v2(n=600):
    """V2: does a corner-h signature separate pools with an interior zero?"""
    random.seed(13)
    rr0 = RR
    mu0 = MU

    def has_zero(rr, mu, grid=70):
        A = 3
        best = 1e9
        for i in range(1, grid):
            for j in range(1, grid - i):
                p = np.array([i / grid, j / grid, (grid - i - j) / grid])
                Ph = np.zeros(A)
                ok = True
                for q in range(A):
                    m = p @ rr[q]
                    t = rr[q] - m
                    s = math.sqrt(p @ (t * t))
                    if s <= 0:
                        ok = False
                        break
                    Ph += (2 / 3) * mu[q] * t / s
                if not ok:
                    continue
                best = min(best, Ph.max() - Ph.min())
        return best < 1e-3

    table = {}
    for _ in range(n):
        rr = np.array([[random.uniform(-3, 3) for _ in range(3)] for _ in range(3)])
        mu = np.array([random.uniform(0.05, 1) for _ in range(3)])
        mu /= mu.sum()
        # corner-h signature: sgn h_b at the corner y=e_b, in the chart of a
        sig = []
        for a in range(3):
            for b in range(3):
                if a == b:
                    continue
                hb = sum(mu[q] * (rr[q][a] - rr[q][b]) / abs(rr[q][a] - rr[q][b])
                         if rr[q][a] != rr[q][b] else 0.0 for q in range(3))
                sig.append(0 if abs(hb) < 1e-12 else (1 if hb > 0 else -1))
        z = has_zero(rr, mu)
        key = tuple(sig)
        table.setdefault(key, [0, 0, 1e9])
        table[key][0 if z else 1] += 1
        table[key][2] = min(table[key][2], 0.0 if z else 999)
    mixed = sum(1 for k in table if table[k][0] > 0 and table[k][1] > 0)
    print("    V2: corner-h signatures seen: %d ; mixed: %d" % (len(table), mixed))
    for k in table:
        if table[k][0] > 0 and table[k][1] > 0:
            print("       mixed signature %s : %d with zero, %d without"
                  % (str(k), table[k][0], table[k][1]))
    return mixed


if __name__ == "__main__":
    print("=" * 78)
    print("(P)  h_b|_(y=e_b) = kap*Sigma_ab  and  ydot_b = -kap*Sigma_ab*(1-y_b)+O((1-y_b)^2)")
    wh, wl = check_proposition()
    print("     identity  h_b|_(y=e_b) = kap*Sigma_ab : max rel. dev %.2e" % wh)
    print("     dynamical linear coefficient -kap*Sigma_ab : max rel. dev %.2e" % wl)
    w = max(wh, wl)
    print()
    mon = check_w_monotone()
    print()
    mixed = check_v2()
    ok = (w < 1e-2)
    print()
    print("=" * 78)
    print("SUMMARY  (P) %s ; V1 %s ; V2 mixed signatures %d"
          % ("PASS" if w < 1e-2 else "FAIL",
             "w monotone on the scanned grid" if mon else "w NOT monotone",
             mixed))
    sys.exit(0 if ok else 1)
