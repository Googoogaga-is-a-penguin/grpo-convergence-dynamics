#!/usr/bin/env python3
"""R14 : (A) the Lyapunov gap of the exact flow ; (B) the corner criterion (M2).

    python3 experiments/r14_lyap_gap_m2.py      # exits 0 iff every check passes

A.  PROPOSITION 17.9.  Under the EXACT one-hot flow, in the chart of e_a,
        dPhi/dt = sqrt(eps) [ -kap_G/2 * Var_y(w) + O(eps) ],
    where Phi = sum_b (mu_a y_b^2/4 - mu_b y_b^{3/2}/3) and
    Var_y(w) = sum_b y_b w_b^2 - (sum_b y_b w_b)^2,  w_b = mu_a y_b - mu_b sqrt(y_b).
    Here we measure the ratio  (dPhi/dt) / ( sqrt(eps) * (-kap/2) Var )
    and show it -> 1 like 1 + O(eps).

B.  THEOREM 13.25 (corner criterion).  On the chart of e_a,
        Lambda(y) -> 2 kappa_G Sigma_{ab}   as y -> e_b ,
    and  Psi_a(y) = <y,bar_delta> Lambda(y)  ->  bar_delta_b * Lambda(e_b).
    Hence:  if Psi_a >= 0 on the whole chart and Sigma_{ab} > 0, then
    bar_delta_b >= 0.  If this holds for every b, e_a is optimal.
    Conversely, if some Sigma_{ab} < 0, the implication FAILS: we build a pool
    with Psi_a >= 0 everywhere on the chart while e_a is NOT optimal.
"""

import math
import sys

KAP = 2.0 / 3.0


# --------------------------------------------------------------------------
# A.  the Lyapunov gap
# --------------------------------------------------------------------------

def flow_onehot(pi, mu):
    A = len(pi)
    F = [0.0] * A
    for q in range(A):
        s = math.sqrt(pi[q] * (1.0 - pi[q]))
        for c in range(A):
            F[c] += KAP * mu[q] * pi[c] * ((1.0 if c == q else 0.0) - pi[q]) / s
    mF = sum(pi[c] * F[c] for c in range(A))
    return [pi[c] * (F[c] - mF) for c in range(A)]


def dPhi_exact(eps, y, mu, a):
    B = [b for b in range(len(mu)) if b != a]
    pi = [1 - eps] + [eps * t for t in y]
    # careful: pi[a] is at index a; for a=0 this ordering is right
    v = flow_onehot(pi, mu)
    epsdot = -v[a]
    dy = [(v[b] - y[i] * epsdot) / eps for i, b in enumerate(B)]
    grad = [mu[a] / 2 * y[i] - mu[b] / 2 * math.sqrt(y[i]) for i, b in enumerate(B)]
    return sum(g * d for g, d in zip(grad, dy))


def Var_y(y, mu, a):
    B = [b for b in range(len(mu)) if b != a]
    w = [mu[a] * y[i] - mu[b] * math.sqrt(y[i]) for i, b in enumerate(B)]
    lam = sum(y[i] * w[i] for i in range(len(B)))
    return sum(y[i] * w[i] ** 2 for i in range(len(B))) - lam ** 2


def check_gap():
    print("A. Proposition 17.9 : dPhi/dt / [sqrt(eps) * (-kap/2) Var] -> 1")
    mu = [0.45, 0.30, 0.25]
    a = 0
    ok = True
    for y in ([0.5, 0.5], [0.2, 0.8], [0.75, 0.25]):
        var = Var_y(y, mu, a)
        row = []
        for eps in (1e-2, 1e-4, 1e-6):
            d = dPhi_exact(eps, y, mu, a)
            row.append(d / math.sqrt(eps) / (-KAP / 2 * var))
        print("   y=%-14s ratios at eps=1e-2,1e-4,1e-6 : %s"
              % (str(y), "  ".join("%.6f" % r for r in row)))
        ok = ok and abs(row[-1] - 1.0) < 1e-4 and abs(row[0] - 1.0) < 1e-2
    return ok


# --------------------------------------------------------------------------
# B.  the corner criterion, and the mixed-sign counterexample
# --------------------------------------------------------------------------

def Lam_chart(y, mu, a):
    B = [b for b in range(len(mu)) if b != a]
    h = [KAP * (mu[a] - mu[b] / math.sqrt(y[i])) for i, b in enumerate(B)]
    m2 = sum(y[i] ** 2 * h[i] for i in range(len(B)))
    return sum(y[i] * h[i] for i in range(len(B))) + m2


def Sigma(mu, a, b):
    """one-hot: Sigma_{ab} = mu_a - mu_b."""
    return mu[a] - mu[b]


def check_corner_limit():
    print("B1. Lambda(e_b) = 2 kappa_G Sigma_{ab}   (limit y -> e_b)")
    ok = True
    for mu, a in [([0.45, 0.30, 0.25], 0), ([0.30, 0.25, 0.45], 0), ([0.2, 0.5, 0.3], 1)]:
        B = [b for b in range(len(mu)) if b != a]
        for i, b in enumerate(B):
            y = [0.0] * len(B)
            y[i] = 1.0 - 1e-10
            for j in range(len(B)):
                if j != i:
                    y[j] = (1.0 - 1e-10) * 0.0 + 1e-10 / (len(B) - 1)
            lam = Lam_chart(y, mu, a)
            pred = 2 * KAP * Sigma(mu, a, b)
            if abs(lam - pred) > 1e-5:
                ok = False
            print("   mu=%s a=%d corner e_%d : Lambda=%.6f  predicted %.6f"
                  % (str(mu), a, b, lam, pred))
    return ok


def find_mixed_counterexample():
    """|A|=3, mu=(0.30,0.25,0.45): Sigma_01>0>Sigma_02.  Choose sigma so that
    bar_delta_1 > 0 > bar_delta_2 and the zero of <y,bar_delta> coincides with
    the zero of Lambda -- then Psi_a >= 0 on the whole chart while e_0 is NOT
    optimal (bar r(0) < bar r(2))."""
    mu = [0.30, 0.25, 0.45]
    a = 0
    B = [1, 2]

    def Lam(y1):
        return Lam_chart([y1, 1 - y1], mu, a)

    # zero of Lambda on the chart
    lo, hi = 1e-9, 1 - 1e-9
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if Lam(mid) > 0:
            hi = mid
        else:
            lo = mid
    y0 = 0.5 * (lo + hi)
    # choose bar_delta with <y0,delta>=0, delta_1>0>delta_2
    d1 = 0.5
    d2 = -d1 * y0 / (1 - y0)
    delta = [d1, d2]
    # realize bar_delta by sigma: bar r(b) = mu_b sigma_b ; bar_delta_b = bar r(a)-bar r(b)
    # set bar r(a) = mu_a sigma_a = C, then bar r(b) = C - delta_b
    C = 1.0
    sig = [C / mu[a]] + [(C - delta[i]) / mu[B[i]] for i in range(2)]
    rbar = [mu[0] * sig[0], mu[1] * sig[1], mu[2] * sig[2]]
    worst = 1e9
    for k in range(1, 1000):
        y1 = k / 1000.0
        psi = (delta[0] * y1 + delta[1] * (1 - y1)) * Lam(y1)
        worst = min(worst, psi)
    print("B2. mixed-sign counterexample : mu=(0.30,0.25,0.45), a=0")
    print("    Sigma_01=%+.2f>0 , Sigma_02=%+.2f<0 ; Lambda zero at y1=%.6f"
          % (Sigma(mu, 0, 1), Sigma(mu, 0, 2), y0))
    print("    all sigma > 0 : %s" % all(t > 0 for t in sig))
    print("    chosen sigma = %s  =>  bar r = (%s)"
          % (["%.4f" % t for t in sig], ["%.4f" % t for t in rbar]))
    print("    bar_delta = (%+.4f, %+.4f)  (so e_0 is NOT optimal: bar r(0)<bar r(2))"
          % (delta[0], delta[1]))
    print("    min over the chart of Psi_0 = %.3e  (should be >= 0)" % worst)
    not_optimal = rbar[0] < max(rbar[1], rbar[2])
    return worst >= -1e-9 and not_optimal and all(t > 0 for t in sig)


def main():
    print("=" * 78)
    print("R14  (A) Lyapunov gap ; (B) corner criterion and mixed-sign counterexample")
    print("-" * 78)
    okA = check_gap()
    okB1 = check_corner_limit()
    okB2 = find_mixed_counterexample()
    print("=" * 78)
    print("A %s | B1 %s | B2 %s  => %s"
          % ("PASS" if okA else "FAIL", "PASS" if okB1 else "FAIL",
             "PASS" if okB2 else "FAIL", "PASS" if (okA and okB1 and okB2) else "FAIL"))
    return okA and okB1 and okB2


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
