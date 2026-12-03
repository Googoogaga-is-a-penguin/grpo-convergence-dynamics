#!/usr/bin/env python3
"""Numerical check for report.md Theorem 1.1 / proof/11-sign-law.md.

NOT part of the proof.  The theorems are proved analytically; this script
(a) guards against algebra slips, (b) reproduces / refutes the numbers quoted
in reviews/review-r1.md section 7, (c) reports the finite-G and smoothed values.

Conventions (identical to proof/11):
  tabular softmax, logits theta in R^A, pi = softmax(theta), D = diag(pi),
  Pi = D - pi pi^T.  For a reward vector r:  rbar = pi^T r, tilde r = r - rbar 1,
  sigma = ||tilde r||_pi = sqrt(sum_a pi_a tilde r_a^2)   (the standard deviation),
  v = tilde r / sigma  (so ||v||_pi = 1),
  Xi(x,y) = sum_a pi_a^2 x_a y_a.
  Population per-prompt std weights w_q = 1/sigma_q, so
     E[g] = (1-1/G) sum_q mu_q D v_q ,   grad J = sum_q mu_q Pi r_q ,
     dJ/dH = grad J . E[g] = (1-1/G) sum_{q,r} mu_q mu_r sigma_q Xi(v_q,v_r).
"""
import random
from fractions import Fraction as F
from math import factorial, sqrt
import mpmath as mp

mp.mp.dps = 50


# ------------------------------------------------------------------ utilities
def Pi(pi):
    A = len(pi)
    return [[(pi[a] if a == b else 0) - pi[a] * pi[b] for b in range(A)] for a in range(A)]


def mv(M, x):
    return [sum(M[a][b] * x[b] for b in range(len(x))) for a in range(len(M))]


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def Xi(x, y, pi):
    return sum(pi[a] ** 2 * x[a] * y[a] for a in range(len(x)))


def std_pi(r, pi):
    m = sum(pi[a] * r[a] for a in range(len(r)))
    return mp.sqrt(sum(pi[a] * (r[a] - m) ** 2 for a in range(len(r)))), [r[a] - m for a in range(len(r))]


def softmax(th):
    m = max(th)
    e = [mp.e ** (x - m) for x in th]
    s = sum(e)
    return [x / s for x in e]


def compositions(n, k):
    if k == 1:
        yield (n,)
        return
    for i in range(n + 1):
        for rest in compositions(n - i, k - 1):
            yield (i,) + rest


# ------------------------------------------------------------------ the 120 deg example
def example_data():
    """pi uniform on A=3, v_1,v_2,v_3 pairwise <v_q,v_r>_pi = -1/2 (Gram rational).

    Realisation: r_q(a) = sigma'_q v_q(a)/pi_a  gives Pi r_q = sigma'_q v_q and
    std(r_q) = |A| sigma'_q.  With sigma' = (1,1,10) the stds are (3,3,30) and
    dJ/dH = -29/100 exactly (population, 1-1/G = 1).
    """
    R3 = mp.sqrt(3)
    e1 = [1 / mp.sqrt(2), -1 / mp.sqrt(2), 0]
    e2 = [1 / mp.sqrt(6), 1 / mp.sqrt(6), -2 / mp.sqrt(6)]
    v = []
    for k in range(3):
        ang = 2 * mp.pi * k / 3
        v.append([R3 * (mp.cos(ang) * e1[a] + mp.sin(ang) * e2[a]) for a in range(3)])
    pi = [mp.mpf(1) / 3] * 3
    sig_prime = [mp.mpf(1), mp.mpf(1), mp.mpf(10)]        # = std/|A|
    r = [[sig_prime[q] * v[q][a] / pi[a] for a in range(3)] for q in range(3)]
    mu = [mp.mpf(1) / 2, mp.mpf(3) / 10, mp.mpf(1) / 5]
    return pi, v, r, mu


def sect_A_identities():
    print("=" * 80)
    print("A. random checks of the analytic identities (3000 instances, |A| in 2..5, K in 2..4)")
    random.seed(11)
    w_id = w_eq = w_k2 = mp.mpf(0)
    bad_k2 = 0
    for _ in range(3000):
        A = random.choice([2, 3, 4, 5])
        K = random.choice([2, 3, 4])
        pi = [random.uniform(0.05, 1) for _ in range(A)]
        s = sum(pi)
        pi = [x / s for x in pi]
        r = [[random.uniform(-4, 4) for _ in range(A)] for _ in range(K)]
        mu = [random.uniform(0.1, 1) for _ in range(K)]
        s = sum(mu)
        mu = [x / s for x in mu]
        P = Pi(pi)
        G = random.choice([2, 3, 8])
        sd, til = zip(*[std_pi(r[q], pi) for q in range(K)])
        if min(sd) < 1e-12:
            continue
        v = [[til[q][a] / sd[q] for a in range(A)] for q in range(K)]
        rbar = [sum(mu[q] * r[q][a] for q in range(K)) for a in range(A)]
        gJ = mv(P, rbar)
        F_ = [(1 - mp.mpf(1) / G) * sum(mu[q] * pi[a] * v[q][a] for q in range(K)) for a in range(A)]
        dJ = dot(gJ, F_)
        Qf = (1 - mp.mpf(1) / G) * sum(mu[q] * mu[s] * sd[q] * Xi(v[q], v[s], pi)
                                       for q in range(K) for s in range(K))
        w_id = max(w_id, abs(dJ - Qf))
        if max(sd) - min(sd) < 1e-12:
            w_eq = max(w_eq, abs(dJ - sd[0] * dot(F_, F_) / (1 - mp.mpf(1) / G)))
        if K == 2:
            m = [Xi(v[q], v[q], pi) for q in range(2)]
            Qk = (1 - mp.mpf(1) / G) * (mu[0] ** 2 * sd[0] * m[0] + mu[1] ** 2 * sd[1] * m[1]
                                        + mu[0] * mu[1] * (sd[0] + sd[1]) * Xi(v[0], v[1], pi))
            w_k2 = max(w_k2, abs(dJ - Qk))
            a = [mu[q] * sd[q] * mp.sqrt(m[q]) for q in range(2)]
            anti = (a[0] - a[1]) * (a[0] * sd[1] - a[1] * sd[0]) < 0
            T = (mu[0] ** 2 * sd[0] * m[0] + mu[1] ** 2 * sd[1] * m[1]) / (mu[0] * mu[1] * (sd[0] + sd[1]))
            pred = anti and (Xi(v[0], v[1], pi) < -T)
            if pred != (dJ < 0):
                bad_k2 += 1
    print(f"   max |dJ/dH - (1-1/G) sum mu mu sigma Xi|        = {mp.nstr(w_id,4)}")
    print(f"   max |dJ/dH - sigma ||E[g]||^2/(1-1/G)| (equal s) = {mp.nstr(w_eq,4)}")
    print(f"   max |dJ/dH - K=2 closed form|                    = {mp.nstr(w_k2,4)}")
    print(f"   K=2 sign criterion mismatches                    = {bad_k2}")


def sect_B_example():
    print("=" * 80)
    print("B. the 3-action / 3-prompt example (pi uniform, Gram -1/2 off diagonal,")
    print("   sigma' = (1,1,10) i.e. std = (3,3,30), mu = (0.5,0.3,0.2), population std)")
    pi, v, r, mu = example_data()
    P = Pi(pi)
    G = 1  # population: treat 1-1/G = 1
    sd = [std_pi(r[q], pi)[0] for q in range(3)]
    rbar = [sum(mu[q] * r[q][a] for q in range(3)) for a in range(3)]
    gJ = mv(P, rbar)
    E_g = [sum(mu[q] * pi[a] * std_pi(r[q], pi)[1][a] / sd[q] for q in range(3)) for a in range(3)]
    print("   std                =", [mp.nstr(x, 10) for x in sd])
    print("   grad J             =", [mp.nstr(x, 8) for x in gJ])
    print("   E[g]               =", [mp.nstr(x, 8) for x in E_g])
    dJ = dot(gJ, E_g)
    print("   dJ/dH = gradJ . E[g] =", mp.nstr(dJ, 12), "  exact rational -29/100 =", mp.nstr(mp.mpf(-29) / 100, 12))
    Qf = sum(mu[q] * mu[s] * sd[q] * Xi([std_pi(r[q], pi)[1][a] / sd[q] for a in range(3)],
                                        [std_pi(r[s], pi)[1][a] / sd[s] for a in range(3)], pi)
             for q in range(3) for s in range(3))
    print("   quadratic form (Xi) =", mp.nstr(Qf, 12))
    n1 = mp.sqrt(sum(pi[a] * gJ[a] ** 2 for a in range(3)))
    n2 = mp.sqrt(sum(pi[a] * E_g[a] ** 2 for a in range(3)))
    ip = sum(pi[a] * gJ[a] * E_g[a] for a in range(3))      # <gradJ,E[g]>_pi
    cos = ip / (n1 * n2)
    print(f"   ||gradJ||_pi = {mp.nstr(n1,8)}  ||E[g]||_pi = {mp.nstr(n2,8)}")
    print(f"   <gradJ,E[g]>_pi = {mp.nstr(ip,10)}   cos_pi = {mp.nstr(cos,8)}"
          f"   angle = {mp.nstr(mp.degrees(mp.acos(cos)),8)} deg")
    print(f"   (for uniform pi the pi- and Xi-metrics are proportional, so the angle is")
    print(f"    the same in both; for uniform pi, <.,.>_pi = |A| * Xi(.,.))")
    print("   rbar =", [mp.nstr(x, 8) for x in rbar], " J* =", mp.nstr(max(rbar), 8),
          " J_min =", mp.nstr(min(rbar), 8))
    return pi, v, r, mu, sd, gJ, E_g


def group_drift(r, G, pi, delta=0, mode="none"):
    """E[g_q] for ONE prompt with sample std (1/G population std) and smoothing.
    Exact enumeration over count vectors (no Monte Carlo)."""
    A = len(r)
    out = [mp.mpf(0)] * A
    tot = A ** G
    for counts in compositions(G, A):
        w = F(factorial(G))
        for c in counts:
            w /= F(factorial(c))
        w /= F(tot)
        Rbar = sum(counts[a] * r[a] for a in range(A)) / G
        m2 = sum(counts[a] * (r[a] - Rbar) ** 2 for a in range(A)) / G
        if abs(m2) == 0:
            continue                      # degenerate group -> advantage 0
        s = mp.sqrt(m2)
        if mode == "add":
            wq = 1 / (s + delta)
        elif mode == "quad":
            wq = 1 / mp.sqrt(s ** 2 + delta ** 2)
        elif mode == "none":
            wq = 1 / s
        else:
            wq = 1.0
        for a in range(A):
            acc = mp.mpf(0)
            for b in range(A):
                acc += counts[b] * (r[b] - Rbar) * ((1 if b == a else 0) - pi[a])
            out[a] += mp.mpf(w.numerator) / w.denominator * wq * acc / G
    return out


def sect_C_finite_G(pi, r, mu, gJ):
    print("=" * 80)
    print("C. exact finite-G enumeration with the SAMPLE std (delta=0), degenerate group -> 0")
    print("   (1-1/G factor is built in; the population value is dJ/dH = -0.29 * (1-1/G))")
    n1 = mp.sqrt(sum(pi[a] * gJ[a] ** 2 for a in range(3)))
    for G in (2, 4, 6, 8, 10):
        Eg = [mp.mpf(0)] * 3
        for q in range(3):
            gq = group_drift(r[q], G, pi)
            for a in range(3):
                Eg[a] += mu[q] * gq[a]
        Q = dot(gJ, Eg)
        ip = sum(pi[a] * gJ[a] * Eg[a] for a in range(3))
        n2 = mp.sqrt(sum(pi[a] * Eg[a] ** 2 for a in range(3)))
        print(f"   G={G:2d}   dJ/dH = {mp.nstr(Q,10):>16}   <.,.>_pi = {mp.nstr(ip,10):>14}"
              f"   cos_pi = {mp.nstr(ip/(n1*n2),8)}")
    print("   population reference: -0.29 (1-1/G=1),  -0.261 (G=10),  -0.145 (G=2)")


def sect_D_smoothed(pi, r, mu, gJ):
    print("=" * 80)
    print("D. smoothing delta > 0, exact enumeration")
    for mode in ("add", "quad"):
        for G in (2, 10):
            row = []
            for delta in (1e-2, 1e-3):
                Eg = [mp.mpf(0)] * 3
                for q in range(3):
                    gq = group_drift(r[q], G, pi, delta, mode)
                    for a in range(3):
                        Eg[a] += mu[q] * gq[a]
                row.append(dot(gJ, Eg))
            print(f"   {mode:4s} G={G:2d}:  delta=1e-2 -> {mp.nstr(row[0],9):>14}"
                  f"    delta=1e-3 -> {mp.nstr(row[1],9):>14}")


def sect_E_ode(pi, r, mu, sd):
    print("=" * 80)
    print("E. population ODE  theta' = (1-1/G) sum mu_q D v_q(theta),  J = <pi, rbar>")
    rbar = [sum(mu[q] * r[q][a] for q in range(3)) for a in range(3)]

    def drift(th):
        P = Pi(softmax(th))
        Fv = [mp.mpf(0)] * 3
        for q in range(3):
            t, _ = std_pi(r[q], softmax(th))
            if t == 0:
                continue
            u = mv(P, r[q])
            for a in range(3):
                Fv[a] += mu[q] * u[a] / t
        return Fv

    th = [mp.mpf(0)] * 3
    dt = mp.mpf("0.01")
    Js = []
    for _ in range(6000):
        P = softmax(th)
        Js.append(dot(P, rbar))
        Fv = drift(th)
        th = [th[a] + dt * Fv[a] for a in range(3)]
    P = softmax(th)
    print("   J(0) =", mp.nstr(Js[0], 8), " J(60) =", mp.nstr(Js[-1], 8),
          " J* =", mp.nstr(max(rbar), 8), " (argmin rbar =", min(range(3), key=lambda a: rbar[a]), ")")
    print("   monotone decreasing over all 6000 steps:", all(Js[i + 1] <= Js[i] + 1e-15 for i in range(len(Js) - 1)))
    print("   pi(60) =", [mp.nstr(x, 6) for x in P])
    P0 = softmax([0, 0, 0])
    Fv = drift([0, 0, 0])
    print("   dJ/dt at theta=0 =", mp.nstr(dot(mv(Pi(P0), rbar), Fv), 10))


def sect_F_open(pi, v, mu):
    print("=" * 80)
    print("F. the negative set is open in mu (Gram form, 1-1/G = 1)")
    M = [[F(1) if q == s else F(-1, 2) for s in range(3)] for q in range(3)]
    sigp = [F(1), F(1), F(10)]
    base = [F(1, 2), F(3, 10), F(1, 5)]

    def Q(mm):
        return sum(mm[q] * mm[s] * sigp[q] * M[q][s] for q in range(3) for s in range(3))

    print("   mu = (1/2,3/10,1/5):  Q =", Q(base))
    for eps in (F(1, 100), F(1, 50), F(1, 20), F(1, 10)):
        vals = []
        for d1 in (-eps, 0, eps):
            for d2 in (-eps, 0, eps):
                mm = [base[0] + d1, base[1] + d2, base[2] - d1 - d2]
                if min(mm) > 0:
                    vals.append(Q(mm))
        print(f"   |dmu|_inf <= {str(eps):>5}:  Q in [{float(min(vals)):+.4f}, {float(max(vals)):+.4f}]"
              f"   all negative: {max(vals) < 0}")


if __name__ == "__main__":
    sect_A_identities()
    pi, v, r, mu, sd, gJ, E_g = sect_B_example()
    sect_C_finite_G(pi, r, mu, gJ)
    sect_D_smoothed(pi, r, mu, gJ)
    sect_E_ode(pi, r, mu, sd)
    sect_F_open(pi, v, mu)
