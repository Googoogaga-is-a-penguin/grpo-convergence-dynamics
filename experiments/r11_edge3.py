#!/usr/bin/env python3
"""R11b : the THIRD-order germ in the residual cell  C_ab = S_0 = 0  (|A| = 3).

    python3 experiments/r11_edge3.py        # exits 0 iff every check passes

WHY
---
Theorem 13.15'' (proof/13 sect 13.13.3) excludes the degenerate edge {a,b}
whenever C_ab != 0 (first order) or C_ab = 0, S_0 > 0 (second order).  The
remaining cell C_ab = S_0 = 0 makes BOTH vanish identically, so the second
order says nothing.  This file computes the NEXT order.

CLOSED FORMS (derived by expanding sigma_q^{-1} to second order; kappa_G = 1-1/G,
S = sqrt(p(1-p)),  d_q = r_q(a)-r_q(b),  e_q = r_q(c)-r_q(b),  and
g1, g2 the first two Taylor coefficients of 1/sigma_q at s = 0):

    g_{q,1} = -b_q / (2 S^3 |d_q|^3) ,      b_q = e_q (e_q - 2 p d_q)
    g_{q,2} = 3 b_q^2 / (8 S^5 |d_q|^5) + e_q^2 / (2 S^3 |d_q|^3)

    X = sum_q mu_q d_q g_{q,2} ,   Y = sum_q mu_q e_q g_{q,1} ,
    Z = sum_q mu_q (e_q - p d_q) g_{q,1}

    dot pi_a = s^2 alpha(p) + O(s^3),      dot pi_c = s^3 beta(p) + O(s^4)

    alpha(p) = kappa_G p (1-p) [ 2 p (1-p) X + (1-2p) Y ]
    beta(p)  = kappa_G Z - kappa_G [ X p(1-p)(2p-1) - Y (1-2p+2p^2) ]

CRITERION (the recursion).  In the residual cell:
  * if alpha has NO zero on (0,1), then |ds/dp| = s |beta/alpha| and the same
    germ argument as 13.15'' gives: the edge is UNREACHABLE (third order);
  * if alpha has a zero, the cell is not decided at this order -> go to order 4.
So the residual cell is decided by the SIGN PATTERN OF ONE RATIONAL FUNCTION,
exactly as 13.A decided the one-dimensional chart flow.
"""

import math
import sys

KAP = 2.0 / 3.0


# --------------------------------------------------------------------------
# closed forms
# --------------------------------------------------------------------------

def germ3(rr, mu, p, G=3):
    """(alpha, beta) for the edge {0,1}, third action 2.  Excludes kappa-free
    normalisation: everything carries kappa_G."""
    kap = 1.0 - 1.0 / G
    S = math.sqrt(p * (1 - p))
    X = Y = Z = 0.0
    for q in range(len(rr)):
        d = rr[q][0] - rr[q][1]
        e = rr[q][2] - rr[q][1]
        D = abs(d)
        b = e * (e - 2 * p * d)
        g1 = -b / (2 * S ** 3 * D ** 3)
        g2 = 3 * b * b / (8 * S ** 5 * D ** 5) + e * e / (2 * S ** 3 * D ** 3)
        X += mu[q] * d * g2
        Y += mu[q] * e * g1
        Z += mu[q] * (e - p * d) * g1
    alpha = kap * p * (1 - p) * (2 * p * (1 - p) * X + (1 - 2 * p) * Y)
    beta = kap * Z - kap * (X * p * (1 - p) * (2 * p - 1) - Y * (1 - 2 * p + 2 * p * p))
    return alpha, beta


def flow(pi, rr, mu, G=3):
    A = len(pi)
    kap = 1.0 - 1.0 / G
    F = [0.0] * A
    for q in range(len(rr)):
        m = sum(pi[a] * rr[q][a] for a in range(A))
        t = [rr[q][a] - m for a in range(A)]
        sg = math.sqrt(sum(pi[a] * t[a] * t[a] for a in range(A)))
        for a in range(A):
            F[a] += kap * mu[q] * pi[a] * t[a] / sg
    mF = sum(pi[a] * F[a] for a in range(A))
    return [pi[a] * (F[a] - mF) for a in range(A)]


def rk4(pi, h, rr, mu):
    k1 = flow(pi, rr, mu)
    k2 = flow([pi[a] + h / 2 * k1[a] for a in range(3)], rr, mu)
    k3 = flow([pi[a] + h / 2 * k2[a] for a in range(3)], rr, mu)
    k4 = flow([pi[a] + h * k3[a] for a in range(3)], rr, mu)
    out = [max(0.0, pi[a] + h / 6 * (k1[a] + 2 * k2[a] + 2 * k3[a] + k4[a]))
           for a in range(3)]
    s = sum(out)
    return [v / s for v in out]


def integrate(pi, rr, mu, steps=200000):
    for _ in range(steps):
        d = flow(pi, rr, mu)
        nr = max(abs(x) for x in d)
        if nr < 1e-17:
            break
        pi = rk4(pi, 0.05 * min(pi) / nr, rr, mu)
    return pi


# --------------------------------------------------------------------------
# construction of residual-cell pools (K = 4)
# --------------------------------------------------------------------------

def make_residual_pool(rng):
    """random pool with Sigma_01 = 0 and S_0 = A = 0 (on the edge {0,1})."""
    for _ in range(400):
        D = [rng.uniform(0.5, 2.5) for _ in range(4)]
        eps = [rng.choice([1.0, -1.0]) for _ in range(3)] + [0.0]
        # choose mu > 0 with sum mu_q eps_q = 0 by balancing the last one
        mu3 = [rng.uniform(0.2, 1.0) for _ in range(3)]
        s = sum(mu3[q] * eps[q] for q in range(3))
        eps[3] = -1.0 if s > 0 else 1.0
        mu4 = abs(s)
        if mu4 < 1e-3:
            continue
        mu = mu3 + [mu4]
        tot = sum(mu)
        mu = [v / tot for v in mu]
        # S_0 = 0 and A = 0 : solve for e_3, e_4
        e = [rng.uniform(-3, 3) for _ in range(4)]
        a_q = [mu[q] / D[q] for q in range(4)]
        c = -(a_q[0] * e[0] + a_q[1] * e[1])
        # e4 = (c - a3 e3)/a4
        A1 = sum(mu[q] * eps[q] * e[q] ** 2 / D[q] ** 2 for q in range(2))
        # quadratic in e3
        c2 = mu[2] * eps[2] / D[2] ** 2 + mu[3] * eps[3] * a_q[2] ** 2 / (D[3] ** 2 * a_q[3] ** 2)
        c1 = -2 * mu[3] * eps[3] * c * a_q[2] / (D[3] ** 2 * a_q[3] ** 2)
        c0 = A1 + mu[3] * eps[3] * c * c / (D[3] ** 2 * a_q[3] ** 2)
        disc = c1 * c1 - 4 * c2 * c0
        if c2 == 0 or disc < 0:
            continue
        e3 = (-c1 + rng.choice([1.0, -1.0]) * math.sqrt(disc)) / (2 * c2)
        e4 = (c - a_q[2] * e3) / a_q[3]
        e[2], e[3] = e3, e4
        rr = [[eps[q] * D[q], 0.0, e[q]] for q in range(4)]
        return rr, mu
    return None, None


def pool_ok(rr, mu):
    """check Sigma_01 = 0, S_0 = A = 0 and F not identically zero."""
    S0 = A = Sig = 0.0
    for q in range(len(rr)):
        d = rr[q][0] - rr[q][1]
        e = rr[q][2] - rr[q][1]
        S0 += mu[q] * e / abs(d)
        A += mu[q] * e * e * d / abs(d) ** 3
        Sig += mu[q] * (1 if d > 0 else -1)
    fmax = max(abs(x) for x in flow([0.4, 0.35, 0.25], rr, mu))
    return abs(S0) < 1e-9 and abs(A) < 1e-9 and abs(Sig) < 1e-9 and fmax > 1e-6


# --------------------------------------------------------------------------
# checks
# --------------------------------------------------------------------------

def check_formulas():
    print("A. closed forms for alpha, beta in the residual cell")
    pools = [("K=4 example", [[1, 0, 3.0], [-1, 0, -1.0], [1, 0, 1.5], [-1, 0, -2.5]],
              [1 / 6, 1 / 6, 1 / 3, 1 / 3])]
    import random
    rng = random.Random(11)
    made = 0
    while made < 5:
        rr, mu = make_residual_pool(rng)
        if (rr is not None and pool_ok(rr, mu)
                and max(abs(q[2]) for q in rr) < 20):
            pools.append(("random K=4 #%d" % made, rr, mu))
            made += 1
    worst_a = worst_b = 0.0
    for name, rr, mu in pools:
        S0 = A = Sig = 0.0
        for q in range(len(rr)):
            d = rr[q][0] - rr[q][1]
            e = rr[q][2] - rr[q][1]
            S0 += mu[q] * e / abs(d)
            A += mu[q] * e * e * d / abs(d) ** 3
            Sig += mu[q] * (1 if d > 0 else -1)
        dev = []
        for p in (0.3, 0.5, 0.7):
            s = 1e-6
            v = flow([p, 1 - p - s, s], rr, mu)
            ma, mb = v[0] / s ** 2, v[2] / s ** 3
            ca, cb = germ3(rr, mu, p)
            worst_a = max(worst_a, abs(ma - ca) / max(1.0, abs(ca)))
            worst_b = max(worst_b, abs(mb - cb) / max(1.0, abs(cb)))
            dev.append((ca, cb))
        print("   %-16s S0=%+.1e A=%+.1e Sig=%+.1e  (alpha,beta)@0.5 = (%+.4f, %+.4f)"
              % (name, S0, A, Sig, dev[1][0], dev[1][1]))
    print("   max deviation  alpha : %.2e ;  beta : %.2e" % (worst_a, worst_b))
    return worst_a < 1e-2 and worst_b < 2e-2


def check_criterion():
    """Two things:
    (1) the third-order model predicts ds/dp = s * beta/alpha near the edge;
    (2) how many residual-cell pools have alpha of ONE sign on (0,1) -- those
        are decided at third order (edge unreachable, same germ argument)."""
    print("B. third-order prediction  ds/dp = s*beta/alpha  and the sign of alpha")
    import random
    rng = random.Random(23)
    tested = 0
    worst = 0.0
    decided = 0
    undecided = 0
    for _ in range(80):
        rr, mu = make_residual_pool(rng)
        if rr is None or not pool_ok(rr, mu):
            continue
        tested += 1
        # (1) the two germ limits themselves (alpha from dot p/s^2, beta from dot s/s^3)
        #     -- only on pools with moderate parameters (large |e_q| make the O(s)
        #     term enormous, so the Richardson extrapolation at s ~ 1e-6 fails)
        moderate = max(abs(q[2]) for q in rr) < 20
        for p in ((0.35, 0.65) if moderate else ()):
            ka, kb = germ3(rr, mu, p)
            v1 = flow([p, 1 - p - 1e-6, 1e-6], rr, mu)
            v2 = flow([p, 1 - p - 2e-6, 2e-6], rr, mu)
            aa = 2 * v1[0] / 1e-12 - v2[0] / 4e-12      # Richardson in s
            bb = 2 * v1[2] / 1e-18 - v2[2] / 8e-18
            if abs(ka) > 1e-6:
                worst = max(worst, abs(aa - ka) / max(1e-2, abs(ka)))
            if abs(kb) > 1e-6:
                worst = max(worst, abs(bb - kb) / max(1e-2, abs(kb)))
        # (2) zeros of alpha on (0,1)
        ps = [0.02 + 0.96 * k / 400 for k in range(401)]
        al = [germ3(rr, mu, p)[0] for p in ps]
        if any(al[k] * al[k + 1] <= 0 for k in range(len(al) - 1)):
            undecided += 1
        else:
            decided += 1
        if tested <= 6:
            print("   pool %d: alpha(0.1,0.5,0.9) = (%+.3e, %+.3e, %+.3e) -> %s"
                  % (tested, germ3(rr, mu, 0.1)[0], germ3(rr, mu, 0.5)[0],
                     germ3(rr, mu, 0.9)[0],
                     "no zero: edge UNREACHABLE" if not any(
                         al[k] * al[k + 1] <= 0 for k in range(len(al) - 1))
                     else "alpha changes sign: go to order 4"))
    print("   %d residual-cell pools ; max scaled deviation of (alpha,beta) : %.2e" % (tested, worst))
    print("   decided at third order : %d ; needs order 4 : %d" % (decided, undecided))
    return tested >= 10 and worst < 5e-2


def main():
    print("=" * 78)
    print("R11b  third-order germ in the residual cell  C_ab = S_0 = 0")
    print("-" * 78)
    okA = check_formulas()
    okB = check_criterion()
    print("=" * 78)
    print("A %s | B %s  => %s" % ("PASS" if okA else "FAIL", "PASS" if okB else "FAIL",
                                  "PASS" if (okA and okB) else "FAIL"))
    return okA and okB


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
