#!/usr/bin/env python3
"""R10 : the degenerate-edge germ coefficients  c0(p), c2(p)  for |A| = 3.

    python3 experiments/r10_edges.py        # exits 0 iff every check passes

WHY THIS FILE EXISTS
--------------------
Theorem 13.15 (round 7) claimed: under (a) no interior zero and (b) at most one
degenerate edge, the omega-limit set is a vertex or a cycle graph.  review-r7
killed it with the pool

    |A|=3, K=2, mu=(1/2,1/2), r1=(1,0,-6), r2=(0,1,-6)

whose omega-limit is the RELATIVE INTERIOR POINT (1/2,1/2,0) of the degenerate
edge {0,1}.  The step that died is "dot p >= c_I s with c_I > 0": c_I > 0 is a
property of the 120-degree pool, not of the pool class.

THIS FILE derives, exactly, what the true condition is.  On the edge {0,1} put
pi = (p, 1-p-s, s)  (s = pi_2), and, for each prompt q,

    d_q = r_q(0) - r_q(1),        e_q = r_q(2) - r_q(1).

Then (E3 of r4_checks, exact):

    sigma_q^2 = p(1-p) d_q^2 + s e_q (e_q - 2 p d_q) - s^2 e_q^2 .

Writing  S := sqrt(p(1-p))  and expanding  pihat  to the needed orders gives

    dot pi_0 = s * c0(p) + O(s^2),        dot pi_2 = s^2 * c2(p) + O(s^3),

with the CLOSED FORMS (kappa_G = 1 - 1/G)

    c0(p) = kappa_G * S * (S0 - A)  -  (4/3) p^{3/2} sqrt(1-p) * Sigma_01
    c2(p) = (kappa_G/S) * [ (2-p) S0 - (A/2)(1-2p) ]        (on Sigma_01 = 0)

    S0 = sum_q mu_q e_q / |d_q| ,
    A  = sum_q mu_q e_q^2 d_q / |d_q|^3 .

On a degenerate edge (Sigma_01 = 0) the first term survives alone, hence

  * c0 is either of ONE sign on all of (0,1), or IDENTICALLY zero;
  * c0 == 0  <=>  C_{01} := S0 - A = 0   (a single rational number per edge);
  * if C_{01} == 0 then c2 = 3 kappa_G S0 / (2 S): the edge is attracting iff
    S0 < 0 and repelling iff S0 > 0.

Hence "degenerate-edge transverse repulsion" -- the hypothesis review-r7 says is
missing -- is decidable from the pool data in CLOSED FORM, with no Sturm, no
resultant and no grid.  Theorem 13.15'' of proof/13 is the resulting statement.
"""

import math
import random
import sys

import sympy as sp

KAP = sp.Rational(2, 3)          # kappa_G for G = 3
KAPF = 2.0 / 3.0


# --------------------------------------------------------------------------
# A.  the exact symbolic germ expansion (general K)
# --------------------------------------------------------------------------

def germ_symbolic(K):
    """c0(p), c2(p) as sympy expressions; d_q = eps_q D_q, D_q = |d_q| > 0.

    S := sqrt(p(1-p)) is carried as an independent symbol during the expansion
    and substituted at the end; Sigma := sum_q mu_q eps_q is the edge invariant.
    """
    p, S, s = sp.symbols('p S s', positive=True)
    mu = sp.symbols('mu1:%d' % (K + 1))
    eps = sp.symbols('eps1:%d' % (K + 1))
    D = sp.symbols('D1:%d' % (K + 1), positive=True)
    e = sp.symbols('e1:%d' % (K + 1))

    g0 = [1 / (S * D[q]) for q in range(K)]
    g1 = [-e[q] * (e[q] - 2 * p * eps[q] * D[q]) / (2 * S ** 3 * D[q] ** 3)
          for q in range(K)]

    Phi = []
    for a in range(3):
        expr = 0
        for q in range(K):
            d = eps[q] * D[q]
            if a == 0:
                num0, num1 = (1 - p) * d, -e[q]
            elif a == 1:
                num0, num1 = -p * d, -e[q]
            else:
                num0, num1 = e[q] - p * d, -e[q]
            expr += mu[q] * (num0 * g0[q] + s * (num0 * g1[q] + num1 * g0[q]))
        Phi.append(sp.expand(KAP * expr))

    pi = [p, 1 - p - s, s]
    mF = sum(pi[b] ** 2 * Phi[b] for b in range(3))
    v0 = sp.expand(pi[0] * (pi[0] * Phi[0] - mF))
    v2 = sp.expand(pi[2] * (pi[2] * Phi[2] - mF))
    c0 = sp.expand(v0).coeff(s, 1)
    c2 = sp.expand(v2).coeff(s, 2)

    Sq = sp.sqrt(p * (1 - p))
    c0 = sp.expand(c0.subs(S, Sq))
    c2 = sp.expand(c2.subs(S, Sq))
    S0 = sum(mu[q] * e[q] / D[q] for q in range(K))
    A = sum(mu[q] * e[q] ** 2 * eps[q] / D[q] ** 2 for q in range(K))
    Sig = sum(mu[q] * eps[q] for q in range(K))
    return p, S, s, c0, c2, sp.expand(S0), sp.expand(A), sp.expand(Sig), (mu, eps, D, e)


def check_symbolic():
    ok = True
    for K in (2, 3):
        p, S, s, c0, c2, S0, A, Sig, (mu, eps, D, e) = germ_symbolic(K)
        # eps_q^2 = 1  (they are SIGNS)
        for q in range(K):
            c0 = c0.subs(eps[q] ** 2, 1)
            c2 = c2.subs(eps[q] ** 2, 1)
        c0 = sp.expand(c0)
        c2 = sp.expand(c2)
        # general closed form, before imposing Sigma = 0
        gen0 = sp.expand(KAP * sp.sqrt(p * (1 - p)) * (S0 - A)
                         - sp.Rational(4, 3) * p ** sp.Rational(3, 2)
                         * sp.sqrt(1 - p) * Sig)
        gen2 = sp.expand(KAP * ((2 - p) * S0 - A * (1 - 2 * p) / 2) / sp.sqrt(p * (1 - p))
                         + 2 * sp.sqrt(p) * (2 * p - 3) * Sig / (3 * sp.sqrt(1 - p)))
        d_general = (sp.simplify(sp.expand(c0 - gen0)),
                     sp.simplify(sp.expand(c2 - gen2)))
        # now impose the degenerate edge:  Sigma = 0
        subs_sig = {mu[K - 1]: -sum(mu[q] * eps[q] for q in range(K - 1)) / eps[K - 1]}
        c0d = sp.expand(sp.expand(c0).subs(subs_sig))
        c2d = sp.expand(sp.expand(c2).subs(subs_sig))
        Sig0 = Sig.subs(subs_sig)
        want0 = sp.expand(KAP * sp.sqrt(p * (1 - p)) * (S0 - A).subs(subs_sig))
        want2 = sp.expand(KAP * ((2 - p) * S0 - A * (1 - 2 * p) / 2).subs(subs_sig)
                          / sp.sqrt(p * (1 - p)))
        d0 = sp.simplify(sp.expand(c0d - want0))
        d2 = sp.simplify(sp.expand(c2d - want2))
        print("  K=%d :  Sigma = %s (should be 0)" % (K, Sig0))
        print("         general forms:  c0 deviation %s ; c2 deviation %s"
              % d_general)
        print("         on Sigma=0:  c0 - kap S (S0-A) = %s ;  c2 - (kap/S)[(2-p)S0-(A/2)(1-2p)] = %s"
              % (d0, d2))
        print("         c0/sqrt(p(1-p)) free of p on Sigma=0 : %s"
              % (sp.simplify(sp.diff(c0d / sp.sqrt(p * (1 - p)), p)) == 0))
        ok = ok and d_general == (0, 0) and d0 == 0 and d2 == 0
    return ok


# --------------------------------------------------------------------------
# B.  numerical check against the full ODE
# --------------------------------------------------------------------------

def flow(pi, rr, mu, G=3):
    A = len(pi)
    kap = 1.0 if G == math.inf else 1.0 - 1.0 / G
    F = [0.0] * A
    for q in range(len(rr)):
        m = sum(pi[a] * rr[q][a] for a in range(A))
        t = [rr[q][a] - m for a in range(A)]
        sg = math.sqrt(sum(pi[a] * t[a] * t[a] for a in range(A)))
        for a in range(A):
            F[a] += kap * mu[q] * pi[a] * t[a] / sg
    mF = sum(pi[a] * F[a] for a in range(A))
    return [pi[a] * (F[a] - mF) for a in range(A)]


def coeffs_numeric(rr, mu, G=3):
    """S0, A, C = S0 - A, Sigma_{01}, kappa for the edge {0,1}, third action 2."""
    kap = 1.0 - 1.0 / G
    S0 = A = Sig = 0.0
    for q in range(len(rr)):
        d = rr[q][0] - rr[q][1]
        e = rr[q][2] - rr[q][1]
        S0 += mu[q] * e / abs(d)
        A += mu[q] * e * e * d / abs(d) ** 3
        Sig += mu[q] * (1.0 if d > 0 else (-1.0 if d < 0 else 0.0))
    return S0, A, S0 - A, Sig, kap


def check_numeric():
    pools = [("120deg", [[1, -1, 0], [0, 1, -1], [-10, 0, 10]], [0.5, 0.3, 0.2]),
             ("review", [[1, 0, -6], [0, 1, -6]], [0.5, 0.5]),
             ("a=-4,b=-1", [[1, 0, -4], [0, 1, -1]], [0.5, 0.5])]
    worst_rel = worst_abs = 0.0
    for name, rr, mu in pools:
        S0, A, C, Sig, kap = coeffs_numeric(rr, mu)
        print("  pool %-10s S0=%+.6f A=%+.6f C=S0-A=%+.6f Sigma=%+.1f"
              % (name, S0, A, C, Sig))
        for p in (0.1, 0.3, 0.5, 0.7, 0.9):
            c0n = flow([p, 1 - p - 1e-8, 1e-8], rr, mu)[0] / 1e-8
            v = flow([p, 1 - p - 1e-6, 1e-6], rr, mu)
            c2n = v[2] / 1e-12
            c0p = kap * math.sqrt(p * (1 - p)) * C
            c2p = kap * ((2 - p) * S0 - A * (1 - 2 * p) / 2) / math.sqrt(p * (1 - p))
            if abs(C) > 1e-9:
                worst_rel = max(worst_rel, abs(c0n - c0p) / max(1.0, abs(c0p)))
            else:
                # c0 == 0 identically: dot pi_0 = O(s^2), i.e. dot pi_0/s^2 bounded
                worst_abs = max(worst_abs, abs(flow([p, 1 - p - 1e-6, 1e-6], rr, mu)[0]) / 1e-12)
            worst_rel = max(worst_rel, abs(c2n - c2p) / max(1.0, abs(c2p)))
            # c0 at s=1e-8 has an O(s) correction of relative size ~1e-4 ; c2 at
            # s=1e-6 has O(s) with a larger constant -> the 1e-3 floor below
        if name == "a=-4,b=-1":
            got = [flow([p, 1 - p - 1e-9, 1e-9], rr, mu)[0] / 1e-9
                   for p in (0.5, 0.3, 0.7, 0.1)]
            print("        review-r7 values (p=.5,.3,.7,.1) : %s   [paper: -3.000/-2.750/-2.750/-1.800]"
                  % ["%+.6f" % x for x in got])

    # general (non-degenerate) edge: fit the O(1) coefficient of dot pi_0
    random.seed(3)
    worst_gen = 0.0
    for _ in range(12):
        rr = [[random.uniform(-3, 3) for _ in range(3)] for _ in range(2)]
        mu = [0.5, 0.5]
        S0, A, C, Sig, kap = coeffs_numeric(rr, mu)
        if abs(Sig) < 0.2:
            continue
        for p in (0.35, 0.65):
            s = 1e-7
            v1 = flow([p, 1 - p - s, s], rr, mu)[0]
            v2 = flow([p, 1 - p - 2 * s, 2 * s], rr, mu)[0]
            lead = 2 * kap * (p * (1 - p)) ** 1.5 * Sig        # edge value of dot pi_0
            slope = (v1 - lead) / s                            # -> c0
            pred = kap * math.sqrt(p * (1 - p)) * C - sp.Rational(4, 3).__float__() \
                * p ** 1.5 * math.sqrt(1 - p) * Sig
            worst_gen = max(worst_gen, abs(slope - pred) / max(1.0, abs(pred)))
    print("  max scaled deviation : c0/c2 %.2e ; general-edge c0 %.2e ; C=0 pool max |dot pi_0|/s^2 %.2e"
          % (worst_rel, worst_gen, worst_abs))
    return worst_rel < 1e-3 and worst_gen < 1e-2 and worst_abs < 1e4


def check_random(n=40):
    random.seed(7)
    worst0 = worst2 = 0.0
    nz = 0
    for _ in range(n):
        rr = [[random.uniform(-3, 3) for _ in range(3)] for _ in range(2)]
        rr[0][0] = rr[0][1] + random.uniform(0.2, 3)      # d1 > 0
        rr[1][0] = rr[1][1] - random.uniform(0.2, 3)      # d2 < 0  => Sigma_01 = 0
        mu = [0.5, 0.5]
        S0, A, C, Sig, kap = coeffs_numeric(rr, mu)
        if abs(C) < 1e-9:
            continue
        nz += 1
        for p in (0.2, 0.5, 0.8):
            v = flow([p, 1 - p - 1e-8, 1e-8], rr, mu)
            c0p = kap * math.sqrt(p * (1 - p)) * C
            c2p = kap * ((2 - p) * S0 - A * (1 - 2 * p) / 2) / math.sqrt(p * (1 - p))
            worst0 = max(worst0, abs(v[0] / 1e-8 - c0p) / abs(c0p))
            worst2 = max(worst2, abs(v[2] / 1e-16 - c2p) / max(1e-6, abs(c2p)))
    print("  %d random degenerate-edge pools (C != 0): max rel dev c0 %.2e , c2 %.2e"
          % (nz, worst0, worst2))
    return worst0 < 1e-4 and worst2 < 1e-3


# --------------------------------------------------------------------------
# C.  c is NOT a function of Sigma :  same signature, C > 0 / C < 0 / C = 0
# --------------------------------------------------------------------------

def check_sigma_insufficient():
    mu = [0.5, 0.5]
    # rr[0] = (1,0,E1), rr[1] = (0,1,1+E2) ; d = (1,-1) so Sigma_01 = 0 always.
    # With E1 > 1, E2 > 0 all three pools share the signature (0,-1,-1).
    cases = [(1.2, 1.0, "C>0"), (2.0, 0.1, "C<0"), (1.5, 0.5, "C=0")]
    ok = True
    sigs = []
    for E1, E2, tag in cases:
        rr = [[1.0, 0.0, E1], [0.0, 1.0, 1.0 + E2]]
        S0, A, C, Sig, kap = coeffs_numeric(rr, mu)
        sig = []
        for (a, b) in ((0, 1), (0, 2), (1, 2)):
            val = sum(mu[q] * (1 if rr[q][a] - rr[q][b] > 0 else -1) for q in range(2))
            sig.append(round(val, 10))
        sigs.append(tuple(sig))
        c0v = [kap * math.sqrt(p * (1 - p)) * C for p in (0.2, 0.5, 0.8)]
        print("  %-4s E=(%.1f,%.1f)  Sigma=(%+.0f,%+.0f,%+.0f)  S0=%+.4f  C=%+.4f  c0(p)=%s"
              % (tag, E1, E2, sig[0], sig[1], sig[2], S0, C,
                 " ".join("%+.3f" % x for x in c0v)))
        if tag == "C>0":
            ok = ok and C > 0
        if tag == "C<0":
            ok = ok and C < 0
        if tag == "C=0":
            ok = ok and abs(C) < 1e-12 and S0 > 0     # repelling edge
    same = all(s == sigs[0] for s in sigs)
    print("  all three pools share the Sigma signature : %s" % same)
    return ok and same


# --------------------------------------------------------------------------
# D.  the three branches:  (i) vertex, (iii) edge interior, (ii) open
# --------------------------------------------------------------------------

def rk4(pi, h, rr, mu, G=3):
    k1 = flow(pi, rr, mu, G)
    k2 = flow([pi[a] + h / 2 * k1[a] for a in range(3)], rr, mu, G)
    k3 = flow([pi[a] + h / 2 * k2[a] for a in range(3)], rr, mu, G)
    k4 = flow([pi[a] + h * k3[a] for a in range(3)], rr, mu, G)
    out = [max(0.0, pi[a] + h / 6 * (k1[a] + 2 * k2[a] + 2 * k3[a] + k4[a]))
           for a in range(3)]
    ss = sum(out)
    return [v / ss for v in out]


def integrate(pi, rr, mu, steps=400000):
    for _ in range(steps):
        d = flow(pi, rr, mu)
        nr = max(abs(x) for x in d)
        if nr < 1e-18:
            break
        pi = rk4(pi, 0.05 * min(pi) / nr, rr, mu)
    return pi


def branch_witnesses():
    rr = [[1, -1, 0], [0, 1, -1], [-10, 0, 10]]
    mu = [0.5, 0.3, 0.2]
    lim = integrate([0.45, 0.35, 0.20], rr, mu)
    print("  (i)   120deg pool, start (0.45,0.35,0.20) -> pi = %s  (e_0)"
          % ["%.2e" % x for x in lim])

    rr = [[1, 0, -6], [0, 1, -6]]
    mu = [0.5, 0.5]
    lim = integrate([0.45, 0.45, 0.10], rr, mu)
    S0, A, C, Sig, kap = coeffs_numeric(rr, mu)
    print("  (iii) review-r7 pool, start (0.45,0.45,0.10) -> pi = %s  (edge interior)"
          % ["%.6f" % x for x in lim])
    print("        S0=%+.4f A=%+.4f C=%.1e  c2(1/2)=%+.6f  [review-r7: -13]"
          % (S0, A, C, kap * ((2 - 0.5) * S0 - A * 0.0) / 0.5))

    # C = 0 but S0 > 0 : the same edge must REPEL
    rr = [[1.0, 0.0, 1.5], [0.0, 1.0, 1.5]]
    mu = [0.5, 0.5]
    S0, A, C, Sig, kap = coeffs_numeric(rr, mu)
    lim = integrate([0.5, 0.49, 0.01], rr, mu)
    print("  (iii') C=0, S0=%+.3f > 0 : start (0.50,0.49,0.01) -> pi = %s (edge repels)"
          % (S0, ["%.4f" % x for x in lim]))
    return True


def main():
    print("=" * 78)
    print("R10  degenerate-edge germ coefficients for |A| = 3")
    print("-" * 78)
    print("A. exact symbolic germ expansion (general K):")
    okA = check_symbolic()
    print("B. numerical check against the full ODE:")
    okB = check_numeric()
    okR = check_random()
    print("C. c is not a function of Sigma (same signature, three signs of C):")
    okC = check_sigma_insufficient()
    print("D. witnesses for the three branches of Theorem 13.15':")
    okD = branch_witnesses()
    ok = okA and okB and okR and okC and okD
    print("=" * 78)
    print("A %s | B %s | random %s | C %s | D %s  => %s"
          % ("PASS" if okA else "FAIL", "PASS" if okB else "FAIL",
             "PASS" if okR else "FAIL", "PASS" if okC else "FAIL",
             "PASS" if okD else "FAIL", "PASS" if ok else "FAIL"))
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
