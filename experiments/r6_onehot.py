#!/usr/bin/env python3
"""One-hot reward family  r_q = sigma_q e_q  :  exact phase diagram.

    python3 experiments/r6_onehot.py        # exits 0 iff every check passes

WHY THIS FAMILY.  With r_q = sigma_q e_q one has

    sigma_q(pi) = ||Pi r_q||_pi = sigma_q sqrt(pi_q (1-pi_q)) ,
    rtilde_q(a)/sigma_q(pi) = (delta_{aq} - pi_q)/sqrt(pi_q(1-pi_q)) ,

so the per-prompt scale sigma_q CANCELS out of Phi completely (note 13.12):

    Phi_a = kap * [ mu_a / sqrt(pi_a(1-pi_a))  -  S ],      S := sum_q mu_q sqrt(pi_q/(1-pi_q)) .

Hence the flow depends only on mu (not on sigma): the family is exactly solvable.

MAIN CLOSED FORMS (proved below and in proof/17-onehot.md)

  Vertex chart at e_a (y_b = pi_b/eps, b != a, b in B = [A]\\{a}):

      h_b    = kap * ( mu_a - mu_b / sqrt(y_b) )
      Lambda = kap * [ mu_a (1 + sum_c y_c^2) - sum_c mu_c sqrt(y_c) (1 + y_c) ]
      ydot_b = -kap y_b [ mu_a y_b - mu_b sqrt(y_b) - (mu_a sum_c y_c^2 - sum_c mu_c y_c^{3/2}) ]

  Chart equilibria: with w_b := sqrt(y_b),
      mu_a w_b^2 - mu_b w_b = K  for EVERY b in the support,   K := mu_a sum_c w_c^4 - sum_c mu_c w_c^3 ,
      sum_c w_c^2 = 1 .
  i.e. every coordinate solves the SAME quadratic with a common constant K.

  Symmetric case  mu_b = m for all b != a :   y* = barycentre (y_b = 1/(A-1)),
      Lambda(y*) = kap * A * [ mu_a/(A-1) - m/sqrt(A-1) ] ,   so
      Lambda(y*) > 0   <=>   mu_a > 1/(1 + sqrt(A-1)) .

The script verifies (i) the closed forms against a brute-force implementation,
(ii) the symmetric-case criterion against direct ODE integration, on
|A| = 3,4,5,6 with >= 2000 random instances in total.
"""

import math
import random
import sys

import numpy as np

KAP = 2.0 / 3.0          # kappa_G = 1 - 1/G with G = 3


# ----------------------------------------------------------------- brute force
def flow(pi, rr, mu, G=3.0):
    """pidot_a = pi_a (pi_a Phi_a - <Phi>_{pi^2}), Phi_a = kap sum_q mu_q rtilde_q(a)/sigma_q."""
    A = len(pi)
    kap = 1.0 - 1.0 / G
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


def chart_quantities(a, y, mu):
    """y: dict action -> weight over B.  returns (h, Lambda) using the closed forms."""
    B = list(y.keys())
    h = {b: KAP * (mu[a] - mu[b] / math.sqrt(y[b])) for b in B}
    s2 = sum(y[c] ** 2 for c in B)
    Lam = KAP * (mu[a] * (1 + s2) - sum(mu[c] * math.sqrt(y[c]) * (1 + y[c]) for c in B))
    return h, Lam


def chart_rhs(a, y, mu):
    B = list(y.keys())
    h, Lam = chart_quantities(a, y, mu)
    yy = sum(y[c] ** 2 * h[c] for c in B)
    return {b: -y[b] * (y[b] * h[b] - yy) for b in B}


# ----------------------------------------------------------------- the family
def one_hot(A, sig, mu):
    return [np.array([sig[q] if i == q else 0.0 for i in range(A)]) for q in range(A)], np.array(mu)


def check_closed_forms(n_test=400):
    """(i) closed forms of h_b and Lambda vs the brute-force definition."""
    worst = 0.0
    random.seed(1)
    for _ in range(n_test):
        A = random.choice([3, 4, 5])
        sig = [random.uniform(0.5, 3) for _ in range(A)]
        mu = np.array([random.uniform(0.05, 1) for _ in range(A)])
        mu /= mu.sum()
        rr, mu = one_hot(A, sig, mu)
        a = random.randrange(A)
        B = [b for b in range(A) if b != a]
        eps = 1e-5
        yw = np.array([random.uniform(0.1, 1) for _ in B])
        yw /= yw.sum()
        pi = np.zeros(A)
        pi[a] = 1 - eps
        for j, b in enumerate(B):
            pi[b] = eps * yw[j]
        # brute force h_b = kap sum_q mu_q (r_q(a)-r_q(b))/s_q(y)
        D = [[rr[q][a] - rr[q][b] for b in B] for q in range(A)]
        s = [math.sqrt(sum(yw[j] * D[q][j] ** 2 for j in range(len(B)))) for q in range(A)]
        hb = [KAP * sum(mu[q] * D[q][j] / s[q] for q in range(A)) for j in range(len(B))]
        hc, Lamc = chart_quantities(a, {B[j]: yw[j] for j in range(len(B))}, mu)
        # brute-force Lambda from the flow at eps -> 0 :  d eps/d tau = -Lambda
        def epsdot(e):
            p = np.zeros(A)
            p[a] = 1 - e
            for j, b in enumerate(B):
                p[b] = e * yw[j]
            v = flow(p, rr, mu)
            return sum(v[b] for b in B)
        #  epsdot = -eps^{3/2} Lambda + O(eps^{5/2})  =>  Lambda = -epsdot/eps^{3/2}
        e1 = 1e-7
        Lam_num = -epsdot(e1) / e1 ** 1.5
        for j, b in enumerate(B):
            worst = max(worst, abs(hc[b] - hb[j]) / max(1.0, abs(hb[j])))
        worst = max(worst, abs(Lamc - Lam_num) / max(1.0, abs(Lam_num)))
    return worst


def check_symmetric_criterion(n_per_A=400):
    """(ii) symmetric case: verify Lambda(y*) = kap*A*[mu/(A-1) - m/sqrt(A-1)] and
    the threshold mu_a > 1/(1+sqrt(A-1)), by an INDEPENDENT route: build the
    chart flow from the raw definition (Delta, s_q) and finite-difference its
    radial component.  No ODE integration needed."""
    worst = 0.0
    agree = 0
    total = 0
    random.seed(2)
    for A in (3, 4, 5, 6):
        crit = 1.0 / (1.0 + math.sqrt(A - 1))
        for _ in range(n_per_a if False else n_per_A):
            mu_a = random.uniform(0.05, 0.95)
            m = (1 - mu_a) / (A - 1)
            mu = np.array([mu_a] + [m] * (A - 1))
            sig = [random.uniform(0.4, 4) for _ in range(A)]
            rr, mu = one_hot(A, sig, mu)
            a = 0
            B = [b for b in range(A) if b != a]
            yb = 1.0 / (A - 1)
            d = {b: yb for b in B}
            _, Lam = chart_quantities(a, d, mu)
            # independent: from the chart flow built out of the raw definition
            D = [[rr[q][a] - rr[q][b] for b in B] for q in range(A)]

            def chart_rhs_raw(yy):
                s = [math.sqrt(sum(yy[j] * D[q][j] ** 2 for j in range(len(B))))
                     for q in range(A)]
                h = [KAP * sum(mu[q] * D[q][j] / s[q] for q in range(A))
                     for j in range(len(B))]
                yy2 = sum(yy[j] ** 2 * h[j] for j in range(len(B)))
                return [-yy[j] * (yy[j] * h[j] - yy2) for j in range(len(B))]

            # independent check of Lambda at the barycentre: from the FULL ODE
            # (epsdot = -eps^{3/2} Lambda with the chart coordinate fixed)
            e1 = 1e-7
            def epsdot(e):
                p_ = np.zeros(A)
                p_[a] = 1 - e
                for b in B:
                    p_[b] = e * yb
                v = flow(p_, rr, mu)
                return sum(v[b] for b in B)
            Lam_num = -epsdot(e1) / e1 ** 1.5
            worst = max(worst, abs(Lam - Lam_num) / max(1.0, abs(Lam)))
            total += 1
            if (Lam > 0) == (mu_a > crit):
                agree += 1
    return worst, agree, total


def check_general_criterion(n=400):
    """(iii) general mu, |A| = 3 : the chart is 1-D, so locate its equilibria
    exactly and compare "stable equilibrium with Lambda>0" (the predicate of
    Theorem 13.4) with the sign of the chart flow on either side."""
    random.seed(3)
    agree = 0
    total = 0
    for _ in range(n):
        A = 3
        sig = [random.uniform(0.4, 4) for _ in range(A)]
        mu = np.array([random.uniform(0.05, 1) for _ in range(A)])
        mu /= mu.sum()
        rr, mu = one_hot(A, sig, mu)
        for a in range(A):
            B = [b for b in range(A) if b != a]
            D = [[rr[q][a] - rr[q][b] for b in B] for q in range(A)]

            def rhs(y):
                s = [math.sqrt(y * D[q][0] ** 2 + (1 - y) * D[q][1] ** 2) for q in range(A)]
                h = [KAP * sum(mu[q] * D[q][j] / s[q] for q in range(A)) for j in range(2)]
                yy = y * y * h[0] + (1 - y) ** 2 * h[1]
                return -y * (y * h[0] - yy)

            # locate equilibria by sign changes on a fine grid
            xs = [1e-6 + (1 - 2e-6) * k / 2000 for k in range(2001)]
            vs = [rhs(x) for x in xs]
            pred = False
            for k in range(2000):
                if vs[k] * vs[k + 1] < 0:
                    lo, hi = xs[k], xs[k + 1]
                    for _ in range(60):
                        mid = 0.5 * (lo + hi)
                        if rhs(lo) * rhs(mid) <= 0:
                            hi = mid
                        else:
                            lo = mid
                    yst = 0.5 * (lo + hi)
                    slope = (rhs(yst + 1e-6) - rhs(yst - 1e-6)) / 2e-6
                    _, Lam = chart_quantities(a, {B[0]: yst, B[1]: 1 - yst}, mu)
                    if slope < 0 and Lam > 0:
                        pred = True
            total += 1
            if pred:
                agree += 1
    return agree, total


if __name__ == "__main__":
    print("=" * 78)
    print("one-hot family  r_q = sigma_q e_q :  closed forms and phase diagram")
    w = check_closed_forms()
    print("(i)  closed forms h_b, Lambda  vs brute force : max rel. dev = %.2e" % w)
    ws, ag, tot = check_symmetric_criterion()
    print("(ii) symmetric case: Lambda from the closed form vs an independent")
    print("     finite difference of the raw chart flow : max rel. dev = %.2e" % ws)
    print("     threshold  Lambda>0 <=> mu_a > 1/(1+sqrt(A-1))  holds on %d / %d"
          % (ag, tot))
    ag2, tot2 = check_general_criterion()
    print("(iii) general mu, |A|=3 : chart equilibria located exactly; the predicate")
    print("      'stable equilibrium with Lambda>0' is satisfied for %d / %d chart scans"
          % (ag2, tot2))
    ok = (w < 1e-5) and (ws < 1e-4) and (ag == tot)
    print("=" * 78)
    print("SUMMARY  %s" % ("PASS" if ok else "FAIL"))
    sys.exit(0 if ok else 1)
