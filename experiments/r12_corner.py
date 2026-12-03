#!/usr/bin/env python3
"""R12 : the corner -- exact identity for dy2/dtau and the closed-form quadratic term.

    python3 experiments/r12_corner.py        # exits 0 iff every check passes

WHAT IS PROVED HERE (symbolically, exact rationals)
---------------------------------------------------
Chart of e_0:  eps = 1 - pi_0,  y_b = pi_b/eps,  y_1 + y_2 = 1,
    s_q^2 = sum_b y_b D_{q,b}^2 ,  Dbar_q = sum_b y_b D_{q,b} ,
    D_q   = sqrt(s_q^2 - eps Dbar_q^2)          (so sigma_q = sqrt(eps) D_q, EXACT).

A.  PROPOSITION 13.21 (exact identity, tau-time):
        dy2/dtau = kappa_G y_1 y_2 sum_q mu_q [ b_q + eps e_q ] / D_q ,
        b_q = y_1 D_{q,1} - y_2 D_{q,2} ,   e_q = (y_2 - y_1) Dbar_q .

B.  THEOREM 13.22 (closed-form quadratic coefficient):
        lim_{y2->0} (1/y2^2) dy2/dtau = 9 / (40 sqrt(1-eps)) ,
    with the two auxiliary limits
        lim Sigma_1(y2)/y2 = 39/(80 sqrt(1-eps)) ,  lim Sigma_2(y2) = 3/(20 sqrt(1-eps)).

C.  a numerical table of the remainder  rho = [dy2/dtau]/y2^2 - 9/(40 sqrt(1-eps))
    divided by y2 on a deterministic grid.  THIS IS A CHECK, NOT A PROOF: the
    explicit constant C in Corollary 13.22b still needs a 2-D interval
    certificate (see the paper, sect 13.9.5, "current status").
"""

import sys

import sympy as sp

KAP = sp.Rational(2, 3)
RR = [[1, -1, 0], [0, 1, -1], [-10, 0, 10]]
MU = [sp.Rational(1, 2), sp.Rational(3, 10), sp.Rational(1, 5)]


def chart():
    eps, y2 = sp.symbols('eps y2', positive=True)
    y1 = 1 - y2
    pi = [1 - eps, eps * y1, eps * y2]
    Phi = []
    for a in range(3):
        ex = 0
        for q in range(3):
            m = sum(pi[c] * RR[q][c] for c in range(3))
            t = RR[q][a] - m
            sg = sp.sqrt(sp.expand(sum(pi[c] * (RR[q][c] - m) ** 2 for c in range(3))))
            ex += MU[q] * t / sg
        Phi.append(KAP * ex)
    m2 = sum(pi[a] ** 2 * Phi[a] for a in range(3))
    v = [pi[a] * (pi[a] * Phi[a] - m2) for a in range(3)]
    # CORRECT chart identity:  eps = 1 - pi0  =>  epsdot = -v0 = v1+v2
    G = sp.simplify((v[2] - y2 * (v[1] + v[2])) / eps / sp.sqrt(eps))
    return eps, y2, y1, G


def closed_form(eps, y2):
    y1 = 1 - y2
    tot = 0
    for q in range(3):
        D1 = sp.Integer(RR[q][0] - RR[q][1])
        D2 = sp.Integer(RR[q][0] - RR[q][2])
        b = y1 * D1 - y2 * D2
        e = (y2 - y1) * (y1 * D1 + y2 * D2)
        Q = sp.expand(y1 * D1 ** 2 + y2 * D2 ** 2 - eps * (y1 * D1 + y2 * D2) ** 2)
        tot += MU[q] * (b + eps * e) / sp.sqrt(Q)
    return KAP * y1 * y2 * tot


def main():
    print("=" * 78)
    print("R12  the corner: exact identity and closed-form quadratic term")
    print("-" * 78)
    eps, y2, y1, G = chart()
    CF = closed_form(eps, y2)
    dev = sp.simplify(sp.expand(G - CF))
    print("A. Proposition 13.21 : |G - closed form| = %s  => %s"
          % (dev, "PASS" if dev == 0 else "FAIL"))

    lim = sp.simplify(sp.limit(G / y2 ** 2, y2, 0))
    target = sp.Rational(9, 40) / sp.sqrt(1 - eps)
    d = sp.simplify(lim - target)
    print("B. Theorem 13.22 : lim G/y2^2 = %s ; deviation = %s  => %s"
          % (lim, d, "PASS" if d == 0 else "FAIL"))

    # auxiliary limits, from the Sigma_1 / Sigma_2 decomposition
    S1 = 0
    S2 = 0
    for q in range(3):
        D1 = sp.Integer(RR[q][0] - RR[q][1])
        D2 = sp.Integer(RR[q][0] - RR[q][2])
        Dbar = y1 * D1 + y2 * D2
        Q = sp.expand(y1 * D1 ** 2 + y2 * D2 ** 2 - eps * Dbar ** 2)
        S1 += MU[q] * (D1 - eps * Dbar) / sp.sqrt(Q)
        S2 += MU[q] * (D2 - eps * Dbar) / sp.sqrt(Q)
    L1 = sp.simplify(sp.limit(S1 / y2, y2, 0))
    L2 = sp.simplify(sp.limit(S2, y2, 0))
    t1 = sp.Rational(39, 80) / sp.sqrt(1 - eps)
    t2 = sp.Rational(3, 20) / sp.sqrt(1 - eps)
    d1 = sp.simplify(L1 - t1)
    d2 = sp.simplify(L2 - t2)
    print("   lim Sigma_1/y2 = %s (dev %s) ; lim Sigma_2 = %s (dev %s)"
          % (L1, d1, L2, d2))

    # C. numerical table of rho (a check, not a proof)
    print("C. remainder rho = (dy2/dtau / y2^2 - 9/(40 sqrt(1-eps))) / y2   [check only]")
    import mpmath as mp
    mp.mp.dps = 40
    Gn = sp.lambdify((eps, y2), G, 'mpmath')
    worst = mp.mpf(0)
    for e in ('0', '1e-4', '1e-2'):
        row = []
        for yy in ('1e-4', '1e-3', '1e-2', '5e-2'):
            E = mp.mpf(e)
            Y = mp.mpf(yy)
            val = Gn(E, Y) / Y ** 2 - mp.mpf(9) / (40 * mp.sqrt(1 - E))
            rho = val / Y
            row.append(mp.nstr(rho, 6))
            worst = max(worst, abs(rho))
        print("   eps=%-5s  " % e, "  ".join("y2=%s:%s" % (yy, r) for yy, r in
              zip(('1e-4', '1e-3', '1e-2', '5e-2'), row)))
    print("   max |rho| on the scanned grid = %s  (rho(0,0) = -891/640 = %.6f)"
          % (mp.nstr(worst, 6), -891.0 / 640))

    ok = (dev == 0) and (d == 0) and (d1 == 0) and (d2 == 0)
    print("=" * 78)
    print("A %s | B %s | rho bounded : %s  => %s"
          % ("PASS" if dev == 0 else "FAIL", "PASS" if d == 0 else "FAIL",
             "yes" if worst < 3 else "no", "PASS" if ok else "FAIL"))
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
