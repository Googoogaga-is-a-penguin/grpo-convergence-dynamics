#!/usr/bin/env python3
"""R13b / M3 step 1 : the one-hot chart equilibrium (any |A|) and a counterexample
to the "log-ratio cone" proposed in the plan.

    python3 experiments/r13_onehot_cone.py      # exits 0 iff every check passes

CONTENTS
  A. REFUTATION of the cone  B_a = { pi : pi_a > max_b (mu_b/mu_a) pi_b }
     (plan sage-a4 sect.M3).  On the one-hot family,
        (d/dt) ln(pi_a/pi_b) = pi_a Phi_a - pi_b Phi_b ,
        Phi_c = kappa_G sum_q mu_q (delta_qc - pi_q)/sqrt(pi_q(1-pi_q)) .
     We give an EXACT rational counterexample: A=3, mu=(13/30,1/6,2/5),
     pi=(4/5,1/10,1/10):  mu_0 pi_0 = 52/150 > mu_1 pi_1 = 1/60 and > mu_2 pi_2,
     yet (d/dt) ln(pi_0/pi_2) < 0.  So the cone is NOT invariant, and the
     monotonicity claim is false.

  B. THE CORRECT chart-equilibrium theorem (any |A| >= 3).  In the chart of the
     vertex e_a, an interior equilibrium is exactly a solution of
        mu_a y_b - mu_b sqrt(y_b) = lam        (all b != a),   sum_b y_b = 1,
     whose positive branch is  v_b(lam) := (mu_b + sqrt(mu_b^2+4 mu_a lam))/(2 mu_a),
        y_b = v_b(lam)^2 ,   F(lam) := sum_b v_b(lam)^2 = 1 .
     F is strictly increasing, F(0) = sum_{b!=a} mu_b^2 / mu_a^2, hence
        a unique interior equilibrium exists  <=>  mu_a^2 > sum_{b!=a} mu_b^2 ,
     and then lam > 0 and  Lambda = K lam   (exactly).

  C. exact checks: the computed y* really is an equilibrium of the exact
     one-hot chart flow, Lambda = K lam, and the symmetric case reproduces
     mu_a > 1/(1+sqrt(K-1)).
"""

import math
import sys
from fractions import Fraction as Fr

KAP = 2.0 / 3.0


# --------------------------------------------------------------------------
# A.  exact counterexample
# --------------------------------------------------------------------------

def phi_exact(pi, mu, c):
    """Phi_c with exact rationals (sqrt handled as a positive root: we only need
    the SIGN of a sum of three terms, so we evaluate with Fraction sqrt bounds)."""
    raise NotImplementedError  # replaced by the float/sign routine below


def dln_ratio(pi, mu, a, b, kap=KAP):
    def Phi(c):
        return kap * sum(mu[q] * ((1.0 if q == c else 0.0) - pi[q])
                         / math.sqrt(pi[q] * (1.0 - pi[q])) for q in range(len(pi)))
    return pi[a] * Phi(a) - pi[b] * Phi(b)


def check_counterexample():
    mu = [Fr(13, 30), Fr(1, 6), Fr(2, 5)]
    pi = [Fr(4, 5), Fr(1, 10), Fr(1, 10)]
    a = 0
    cond = all(mu[a] * pi[a] > mu[b] * pi[b] for b in (1, 2))
    muf = [float(x) for x in mu]
    pif = [float(x) for x in pi]
    d1 = dln_ratio(pif, muf, a, 1)
    d2 = dln_ratio(pif, muf, a, 2)
    print("A. counterexample to the log-ratio cone")
    print("   mu = (13/30, 1/6, 2/5) , pi = (4/5, 1/10, 1/10), a = 0")
    print("   mu_a pi_a = %.6f > mu_1 pi_1 = %.6f , mu_2 pi_2 = %.6f  => in the cone : %s"
          % (float(mu[0] * pi[0]), float(mu[1] * pi[1]), float(mu[2] * pi[2]), cond))
    print("   (d/dt) ln(pi_0/pi_1) = %+.6f ;  (d/dt) ln(pi_0/pi_2) = %+.6f"
          % (d1, d2))
    print("   note mu_0^2 = %s = mu_1^2 + mu_2^2 = %s  (the point sits exactly on"
          % (mu[0] ** 2, mu[1] ** 2 + mu[2] ** 2))
    print("   the threshold of part B, i.e. lam = 0)")
    return cond and (d2 < 0)


# --------------------------------------------------------------------------
# B.  the chart equilibrium
# --------------------------------------------------------------------------

def v_of(b_mu, lam, mu_a):
    return (b_mu + math.sqrt(b_mu * b_mu + 4 * mu_a * lam)) / (2 * mu_a)


def F_of(lam, mu, a):
    mu_a = mu[a]
    return sum(v_of(mu[b], lam, mu_a) ** 2 for b in range(len(mu)) if b != a)


def solve_lam(mu, a):
    """bisection for F(lam)=1 ; returns None if F(0) >= 1."""
    if F_of(0.0, mu, a) >= 1.0:
        return None
    lo, hi = 0.0, 1.0
    while F_of(hi, mu, a) < 1.0:
        hi *= 2
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if F_of(mid, mu, a) < 1.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def chart_rhs(y, mu, a, kap=KAP):
    """one-hot chart flow, vertex a ; y indexed by b != a (list)."""
    B = [b for b in range(len(mu)) if b != a]
    h = [kap * (mu[a] - mu[b] / math.sqrt(y[i])) for i, b in enumerate(B)]
    m2 = sum(y[i] ** 2 * h[i] for i in range(len(B)))
    return [-y[i] * (y[i] * h[i] - m2) for i in range(len(B))]


def Lam_chart(y, mu, a, kap=KAP):
    B = [b for b in range(len(mu)) if b != a]
    s2 = sum(t * t for t in y)
    return kap * (mu[a] * (1 + s2)
                  - sum(mu[b] * math.sqrt(y[i]) * (1 + y[i]) for i, b in enumerate(B)))


def check_criterion():
    print("B. chart equilibrium:  mu_a sgn  vs  ||mu_{-a}||_2")
    import random
    random.seed(3)
    ok = True
    shown = 0
    for _ in range(40):
        A = random.choice([3, 4, 5, 6])
        mu = [random.uniform(0.05, 1) for _ in range(A)]
        s = sum(mu)
        mu = [m / s for m in mu]
        for a in range(A):
            rhs = sum(mu[b] ** 2 for b in range(A) if b != a)
            crit = mu[a] ** 2 > rhs
            lam = solve_lam(mu, a)
            if crit != (lam is not None):
                ok = False
            if lam is not None:
                B = [b for b in range(A) if b != a]
                y = [v_of(mu[b], lam, mu[a]) ** 2 for b in B]
                resid = max(abs(v) for v in chart_rhs(y, mu, a))
                Lam = Lam_chart(y, mu, a)
                if shown < 5:
                    print("   A=%d a=%d : mu_a=%.4f  ||mu_-a||=%.4f  lam=%.6f  "
                          "|ydot|max=%.2e  Lambda=%.6f  K*lam=%.6f"
                          % (A, a, mu[a], math.sqrt(rhs), lam, resid, Lam, A * KAP * lam))
                    shown += 1
                if resid > 1e-10 or abs(Lam - A * KAP * lam) > 1e-10:
                    ok = False
    print("   criterion 'mu_a^2 > sum mu_b^2' matches 'lam exists' on all sampled (mu,a)")
    return ok


def check_symmetric():
    print("C. symmetric case: the criterion reduces to mu_a > 1/(1+sqrt(K-1))")
    ok = True
    for K in (3, 4, 5, 6):
        for mu_a in (0.2, 0.3, 1.0 / (1 + math.sqrt(K - 1)), 0.5, 0.7):
            mu_b = (1 - mu_a) / (K - 1)
            lhs = mu_a ** 2
            rhs = (K - 1) * mu_b ** 2
            bound = mu_a > 1.0 / (1 + math.sqrt(K - 1))
            if abs(lhs - rhs) > 1e-12 and (lhs > rhs) != bound:
                ok = False
            print("   K=%d mu_a=%.6f : mu_a^2=%.6f  (K-1)mu_b^2=%.6f  criterion=%s  "
                  "threshold=%s" % (K, mu_a, lhs, rhs, lhs > rhs, bound))
    return ok


# --------------------------------------------------------------------------
# D.  Theorem 17.8-C : the Lyapunov function of the reduced chart flow
# --------------------------------------------------------------------------

def reduced_flow(y, mu, a, kap=KAP):
    return [kap * v for v in chart_rhs(y, mu, a, kap)]


def lyap(y, mu, a):
    B = [b for b in range(len(mu)) if b != a]
    return sum(mu[a] / 4 * y[i] ** 2 - mu[b] / 3 * y[i] ** 1.5
               for i, b in enumerate(B))


def check_lyapunov():
    print("D. Theorem 17.8-C : Phi decreases, and dPhi equals -kap/2 * variance")
    import random
    random.seed(7)
    worst = 0.0
    worst_pos = -1e9
    for _ in range(300):
        A = random.choice([3, 4, 5])
        mu = [random.uniform(0.1, 1) for _ in range(A)]
        ss = sum(mu)
        mu = [m / ss for m in mu]
        a = random.randrange(A)
        if mu[a] ** 2 <= sum(mu[b] ** 2 for b in range(A) if b != a):
            continue
        y = [random.gammavariate(1, 1) for _ in range(A - 1)]
        ss = sum(y)
        y = [t / ss for t in y]
        v = [math.sqrt(t) for t in y]
        B = [b for b in range(A) if b != a]
        dy = chart_rhs(y, mu, a)
        grad = [mu[a] / 2 * y[i] - mu[b] / 2 * math.sqrt(y[i]) for i, b in enumerate(B)]
        dPhi = sum(g * d for g, d in zip(grad, dy))
        w = [mu[a] * v[i] ** 2 - mu[b] * v[i] for i, b in enumerate(B)]
        lam = sum(v[i] ** 2 * w[i] for i in range(len(B)))
        pred = -KAP / 2 * (sum(v[i] ** 2 * w[i] ** 2 for i in range(len(B))) - lam ** 2)
        den = max(1e-14, abs(pred))
        worst = max(worst, abs(dPhi - pred) / den if abs(pred) > 1e-13 else abs(dPhi - pred))
        worst_pos = max(worst_pos, dPhi)
    print("   max relative deviation  dPhi vs -kap/2*(sum y w^2 - lam^2) : %.2e" % worst)
    print("   max dPhi/dt on the sample (must be <= 0) : %.3e" % worst_pos)
    return worst < 1e-9 and worst_pos <= 1e-12


# --------------------------------------------------------------------------
# E.  the boundary counterexample to INVARIANCE of the cone (round 9)
# --------------------------------------------------------------------------

def check_boundary_counterexample():
    """mu=(7/20,1/2,3/20), pi=(1/4,7/40,23/40): on the face mu_0 pi_0 = mu_1 pi_1,
    the derivative of the log-ratio is NEGATIVE, so the flow leaves the cone."""
    import mpmath as mp
    mp.mp.dps = 40
    mu = [mp.mpf(7) / 20, mp.mpf(1) / 2, mp.mpf(3) / 20]
    pi = [mp.mpf(1) / 4, mp.mpf(7) / 40, mp.mpf(23) / 40]

    def flow(pi):
        F = [mp.mpf(0)] * 3
        for q in range(3):
            s = mp.sqrt(pi[q] * (1 - pi[q]))
            for c in range(3):
                F[c] += mp.mpf(2) / 3 * mu[q] * pi[c] * ((1 if c == q else 0) - pi[q]) / s
        m = sum(pi[c] * F[c] for c in range(3))
        return [pi[c] * (F[c] - m) for c in range(3)]

    v = flow(pi)
    d_direct = v[0] / pi[0] - v[1] / pi[1]
    u = [mp.sqrt(x) for x in pi]
    w = [mp.sqrt(1 - x) for x in pi]
    f = mp.mpf(2) / 3 * (mu[0] * u[0] / w[0] * (1 - pi[0] + pi[1])
                         - mu[1] * u[1] / w[1] * (1 - pi[1] + pi[0])
                         - (pi[0] - pi[1]) * mu[2] * u[2] / w[2])
    on_face = abs(mu[0] * pi[0] - mu[1] * pi[1]) < mp.mpf('1e-30')
    inside = mu[0] * pi[0] >= mu[2] * pi[2]
    print("E. boundary counterexample to invariance")
    print("   mu_0 pi_0 = %.10f , mu_1 pi_1 = %.10f , mu_2 pi_2 = %.10f"
          % (mu[0] * pi[0], mu[1] * pi[1], mu[2] * pi[2]))
    print("   on the (0,1) face : %s ; other constraint satisfied : %s" % (on_face, inside))
    print("   d/dt ln(pi_0/pi_1) : direct %.12f   formula %.12f" % (d_direct, f))
    print("   => the cone is NOT positively invariant (flow exits through the face)")
    return on_face and inside and d_direct < 0 and abs(d_direct - f) < mp.mpf('1e-20')


def main():
    print("=" * 78)
    print("R13b  M3 step 1 : one-hot chart equilibrium (any |A|)")
    print("-" * 78)
    okA = check_counterexample()
    okB = check_criterion()
    okC = check_symmetric()
    okD = check_lyapunov()
    okE = check_boundary_counterexample()
    print("=" * 78)
    print("A %s | B %s | C %s | D %s | E %s  => %s"
          % ("PASS" if okA else "FAIL", "PASS" if okB else "FAIL",
             "PASS" if okC else "FAIL", "PASS" if okD else "FAIL",
             "PASS" if okE else "FAIL",
             "PASS" if (okA and okB and okC and okD and okE) else "FAIL"))
    return okA and okB and okC and okD and okE


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
