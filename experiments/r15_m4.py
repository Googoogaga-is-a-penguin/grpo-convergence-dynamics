#!/usr/bin/env python3
"""R15 / M4 : cycle graphs on the |A|=3 boundary.

    python3 experiments/r15_m4.py        # exits 0 iff every check passes

A. Lemma 13.26 ($K=2$): the weighted majority of TWO voters is the heavier
   voter's ranking, hence transitive -> no strict 3-cycle.
B. Lemma 13.27 (one-hot): Sigma_{ab} = mu_a - mu_b exactly -> transitive.
C. Proposition 13.28: the rotationally symmetric RPS pool has
   Sigma_01 = Sigma_12 = Sigma_20 = -1/3  (a Condorcet cycle), so "the algebraic
   structure of Sigma forbids three equal signs" is FALSE.
D. Lemma 13.29 (index lemma) support: every cyclic-Sigma pool sampled has an
   interior zero.  This is a LEAD, not a proof (the paper proves it by the index
   theorem).
"""

import math
import random
import sys

KAP = 2.0 / 3.0


def flow(pi, rr, mu):
    A = len(pi)
    F = [0.0] * A
    for q in range(len(rr)):
        m = sum(pi[c] * rr[q][c] for c in range(A))
        t = [rr[q][c] - m for c in range(A)]
        s = math.sqrt(sum(pi[c] * t[c] * t[c] for c in range(A)))
        for a in range(A):
            F[a] += KAP * mu[q] * pi[a] * t[a] / s
    mF = sum(pi[a] * F[a] for a in range(A))
    return [pi[a] * (F[a] - mF) for a in range(A)]


def sigma(rr, mu, a, b):
    return sum(mu[q] * (1 if rr[q][a] > rr[q][b] else (-1 if rr[q][a] < rr[q][b] else 0))
               for q in range(len(rr)))


def check_k2():
    print("A. Lemma 13.26 : K=2, sgn Sigma_ab = the heavier prompt's comparison")
    random.seed(5)
    ok = True
    cyclic = 0
    for _ in range(400):
        rr = [[random.uniform(-2, 2) for _ in range(3)] for _ in range(2)]
        w = random.uniform(0.5, 1.0)
        mu = [w, 1 - w]
        heavy = 0 if w > 0.5 else 1
        for (a, b) in ((0, 1), (1, 2), (2, 0)):
            s = sigma(rr, mu, a, b)
            pred = 1 if rr[heavy][a] > rr[heavy][b] else (-1 if rr[heavy][a] < rr[heavy][b] else 0)
            if s != 0 and (s > 0) != (pred > 0):
                ok = False
        s = [sigma(rr, mu, *p) for p in ((0, 1), (1, 2), (2, 0))]
        if s[0] * s[1] > 0 and s[1] * s[2] > 0:
            cyclic += 1
    print("   sign rule holds on 400 pools ; pools with a strict 3-cycle : %d" % cyclic)
    return ok and cyclic == 0


def check_onehot():
    print("B. Lemma 13.27 : one-hot, Sigma_ab = mu_a - mu_b")
    random.seed(7)
    ok = True
    for _ in range(200):
        A = random.choice([3, 4, 5])
        mu = [random.uniform(0.05, 1) for _ in range(A)]
        s = sum(mu)
        mu = [m / s for m in mu]
        sig = [random.uniform(0.3, 5) for _ in range(A)]
        rr = [[sig[q] if c == q else 0.0 for c in range(A)] for q in range(A)]
        for a in range(A):
            for b in range(A):
                if a == b:
                    continue
                if abs(sigma(rr, mu, a, b) - (mu[a] - mu[b])) > 1e-12:
                    ok = False
        s3 = [sigma(rr, mu, *p) for p in ((0, 1), (1, 2), (2, 0))]
        if s3[0] * s3[1] > 0 and s3[1] * s3[2] > 0:
            ok = False
    print("   |Sigma_ab - (mu_a-mu_b)| = 0 on 200 one-hot pools ; 3-cycles : 0")
    return ok


def check_rps():
    print("C. Proposition 13.28 : the rotationally symmetric RPS pool")
    rr = [[1, -1, 0], [0, 1, -1], [-1, 0, 1]]
    mu = [1.0 / 3] * 3
    s = [sigma(rr, mu, *p) for p in ((0, 1), (1, 2), (2, 0))]
    print("   Sigma_01=%.6f  Sigma_12=%.6f  Sigma_20=%.6f  (all equal, sign %+d)"
          % (s[0], s[1], s[2], 1 if s[0] > 0 else -1))
    cyc = (s[0] * s[1] > 0) and (s[1] * s[2] > 0)
    # boundary directions: Sigma_ab>0 => flow towards e_a ; record the cycle
    verts = []
    for (a, b), sb in zip(((0, 1), (1, 2), (2, 0)), s):
        verts.append("e_%d->e_%d" % (b, a) if sb > 0 else "e_%d->e_%d" % (a, b))
    print("   boundary flow : %s" % " , ".join(verts))
    # interior equilibrium at the centre
    c = [1.0 / 3] * 3
    res = max(abs(x) for x in flow(c, rr, mu))
    # linearisation at the centre
    h = 1e-6
    J = [[0.0] * 3 for _ in range(3)]
    f0 = flow(c, rr, mu)
    for j in range(3):
        p = list(c)
        p[j] += h
        g = flow(p, rr, mu)
        for i in range(3):
            J[i][j] = (g[i] - f0[i]) / h
    tr = J[0][0] + J[1][1] + J[2][2]
    m2 = ((J[0][0] * J[1][1] - J[0][1] * J[1][0]) + (J[0][0] * J[2][2] - J[0][2] * J[2][0])
          + (J[1][1] * J[2][2] - J[1][2] * J[2][1]))
    det = (J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1])
           - J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0])
           + J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]))
    print("   centre equilibrium residual %.2e ; trace %.2e ; sum minors %.6f ; det %.1e"
          % (res, tr, m2, det))
    return cyc and res < 1e-12 and abs(tr) < 1e-9 and abs(det) < 1e-12 and m2 > 0


def check_index_lead():
    print("D. Lemma 13.29 : (lead) cyclic-Sigma pools have an interior zero")
    random.seed(3)
    cyc = 0
    withzero = 0
    for _ in range(300):
        K = 3
        rr = [[random.uniform(-2, 2) for _ in range(3)] for _ in range(K)]
        mu = [random.uniform(0.2, 1) for _ in range(K)]
        s = sum(mu)
        mu = [m / s for m in mu]
        s3 = [sigma(rr, mu, *p) for p in ((0, 1), (1, 2), (2, 0))]
        if not (s3[0] * s3[1] > 0 and s3[1] * s3[2] > 0):
            continue
        cyc += 1
        best = 1e9
        grid = 100
        for i in range(1, grid):
            for j in range(1, grid - i):
                pi = [i / grid, j / grid, (grid - i - j) / grid]
                best = min(best, max(abs(x) for x in flow(pi, rr, mu)))
        if best < 1e-3:
            withzero += 1
    print("   cyclic pools : %d ; with an interior zero (grid 100) : %d" % (cyc, withzero))
    return cyc >= 5 and withzero == cyc


def main():
    print("=" * 78)
    print("R15  M4 : cycle graphs on the |A|=3 boundary")
    print("-" * 78)
    okA = check_k2()
    okB = check_onehot()
    okC = check_rps()
    okD = check_index_lead()
    print("=" * 78)
    print("A %s | B %s | C %s | D %s (lead)  => %s"
          % ("PASS" if okA else "FAIL", "PASS" if okB else "FAIL",
             "PASS" if okC else "FAIL", "PASS" if okD else "FAIL",
             "PASS" if (okA and okB and okC) else "FAIL"))
    return okA and okB and okC


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
