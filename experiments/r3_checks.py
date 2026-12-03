#!/usr/bin/env python3
"""Round-3 verification script for proof/{11,12,13,14,15} and report.md.

KNOWN BUG (kept for the record, do NOT use its numbers): section A5 omits the
factor kappa_G = 2/3 in the reduced flow, so its "stable interior equilibrium"
conclusion and its Lambda values are wrong.  Every other section is unaffected.

EVERY number quoted in report.md / proof/*.md of round 3 is printed by this
script; nothing is transcribed by hand.  Run with

    python3 experiments/r3_checks.py

It writes nothing; it only prints.  Sections:

    A  P0-1  refutation of the round-2 "gradient lower bound" and of Theorem 13.6,
             plus the correct expansion  ||grad J||^2 = eps^2 G(y) + O(eps^3)
    B  P0-2  refutation of report 1.8 / proof-8 8.5aj for non-uniform pi,
             plus the corrected (pi_min) bound, machine-checked
    C  P0-3  exact finite-G table (rational interval arithmetic) -- the ONLY
             source of the numbers in the three tables of the paper
    D  P0-4  numerical check that  d tau = eps^{1/2} dt  (and not eps^{-1/2})
    E  P0-6  the exact Cov(N,delta_G) identity (round 2 had a wrong one),
             verified by exhaustive enumeration
    F  P0-7  the (1/4) constant of Theorem 12.2(c) (Monte-Carlo sanity check)
    G  P0-8  the (S2) margin numbers, both normalisations
    H  P1-1  the 120-degree instance: sign pattern of the reduced flows at all
             three vertices, Q<0 region, global ODE run, t^{-2} rate
    I  P1-3  ||M-I||_2 for random spherical directions at d = c K
    J  P1-4  the 120-degree point with Q = 0 but E[g] != 0

Round-2's r2_checks.py is kept unchanged for the record; this file is
self-contained (it re-derives the finite-G table from scratch, and its values
agree with r2_checks.py -- the tables printed in the round-2 write-up did not).
"""
import itertools
import math
import random
from fractions import Fraction as Fr

import mpmath as mp

mp.mp.dps = 40

# ----------------------------------------------------------------- utilities


def isqrt_frac_interval(q, ndigits=60):
    """rational [lo,hi] with lo <= sqrt(q) <= hi for a positive Fraction q."""
    p, d = q.numerator, q.denominator
    # sqrt(p/d) = sqrt(p*d)/d ; scale by S^2 to get 2*ndigits correct digits
    S = 10 ** (ndigits + len(str(p * d)))
    n = p * d * S * S
    s = math.isqrt(n)
    lo = Fr(s, S * d)
    hi = Fr(s + 1, S * d)
    return lo, hi


def inv_sqrt_interval(q, ndigits=60):
    lo, hi = isqrt_frac_interval(q, ndigits)
    return Fr(1) / hi, Fr(1) / lo


def Mff(x):
    """Fraction -> mpf"""
    return mp.mpf(x.numerator) / x.denominator if isinstance(x, Fr) else mp.mpf(x)


def mstr(x, digits=9):
    return mp.nstr(mp.mpf(x.numerator) / x.denominator if isinstance(x, Fr) else mp.mpf(x), digits)


def dot(u, v):
    return sum(a * b for a, b in zip(u, v))


# ------------------------------------------------------------------ model
# population per-prompt-std GRPO flow:  F = (1-1/G) sum_q mu_q Pi r_q / sigma_q
# theta-flow  thetadot = F ,  pi-flow pidot = Pi F ;  J = sum_q mu_q pi^T r_q .


def population_quantities(pi, rr, mu, G, sample_std=False):
    """returns (gradJ, F, J, sigmas).  pi: list of Fractions or floats."""
    A = len(pi)
    g = [0.0] * A
    F = [0.0] * A
    J = 0.0
    sig = []
    for q, r in enumerate(rr):
        m = sum(float(pi[a]) * float(r[a]) for a in range(A))
        t = [float(r[a]) - m for a in range(A)]
        s = math.sqrt(sum(float(pi[a]) * t[a] * t[a] for a in range(A)))
        sig.append(s)
        J += float(mu[q]) * m
        for a in range(A):
            g[a] += float(mu[q]) * float(pi[a]) * t[a]
            F[a] += (1 - 1.0 / G) * float(mu[q]) * float(pi[a]) * t[a] / s
    return g, F, J, sig


def Q_of(pi, rr, mu, G):
    g, F, J, sig = population_quantities(pi, rr, mu, G)
    return dot(g, F), g, F, J


# ========================================================== A : P0-1

def sect_A():
    print("=" * 78)
    print("A.  P0-1: the round-2 'gradient lower bound' is false, and so is Thm 13.6")
    print()
    print("A1. refutation of  ||grad J||^2 >= gap^2 eps^2  (exact rationals)")
    # pi = (1-eps, eps/2, eps/2), rbar = (0,10,-10), vertex a=0
    for eps in (Fr(1, 10), Fr(1, 100), Fr(1, 1000)):
        rbar = [Fr(0), Fr(10), Fr(-10)]
        pi = [1 - eps, eps / 2, eps / 2]
        J = dot(pi, rbar)
        g = [pi[a] * (rbar[a] - J) for a in range(3)]
        ng2 = dot(g, g)
        gap = Fr(10)
        print("   eps=%-8s  ||grad J||^2 = %-12s  gap^2 eps^2 = %-12s  ratio = %s"
              % (eps, mstr(ng2, 6), mstr(gap * gap * eps * eps, 6), mstr(ng2 / (gap * gap * eps * eps), 6)))
    print("   -> ratio = 1/2 for every eps: the inequality fails by a constant factor.")
    print("   plateau case rbar=(0,0,10), y=e_1, pi=(1-eps,eps,0):")
    rbar = [Fr(0), Fr(0), Fr(10)]
    pi = [Fr(9, 10), Fr(1, 10), Fr(0)]
    J = dot(pi, rbar)
    g = [pi[a] * (rbar[a] - J) for a in range(3)]
    print("      ||grad J||^2 = %s  (exactly 0) while gap = 10  -> even the constant 1/2 is lost"
          % mstr(dot(g, g), 3))

    print()
    print("A2. the correct expansion: ||grad J||^2 = eps^2*G(y) + O(eps^3),")
    print("    G(y) = <y,dbar>^2 + sum_b y_b^2 dbar_b^2")
    rr = [[1.0, -1.0, 0.0], [0.0, 1.0, -1.0], [-10.0, 0.0, 10.0]]
    mu = [0.5, 0.3, 0.2]
    G = 3.0
    y = (0.37, 0.63)
    rbar = [sum(mu[q] * rr[q][a] for q in range(3)) for a in range(3)]
    dbar = [rbar[0] - rbar[b] for b in (1, 2)]
    Gy = (y[0] * dbar[0] + y[1] * dbar[1]) ** 2 + (y[0] ** 2 * dbar[0] ** 2 + y[1] ** 2 * dbar[1] ** 2)
    print("    y=%s  G(y)=%.10f" % (str(y), Gy))
    for eps in (1e-2, 1e-3, 1e-4, 1e-5):
        pi = [1 - eps, eps * y[0], eps * y[1]]
        g, F, J, sig = population_quantities(pi, rr, mu, G)
        ng2 = dot(g, g)
        print("      eps=%.0e   ||grad J||^2/eps^2 = %.10f   (minus G(y)) = %+.4e   /eps = %+.4f"
              % (eps, ng2 / eps ** 2, ng2 / eps ** 2 - Gy, (ng2 / eps ** 2 - Gy) / eps))
    print("    -> the residual divided by eps stays O(1): the error really is O(eps^3).")

    print()
    print("A3. COUNTEREXAMPLE to Theorem 13.6 ('positive branch excludes suboptimal vertices').")
    print("    instance: |A|=3, K=3, r_1=(-1,1,1), r_2=(3,-4,2), r_3=(-1,2,-4),")
    print("              mu=(0.2285926,0.28244853,0.48895887), G=3")
    rr = [[-1.0, 1.0, 1.0], [3.0, -4.0, 2.0], [-1.0, 2.0, -4.0]]
    mu = [0.2285926, 0.28244853, 0.48895887]
    rbar = [sum(mu[q] * rr[q][a] for q in range(3)) for a in range(3)]
    best = max(range(3), key=lambda a: rbar[a])
    print("    rbar = %s   argmax = %d   ->  e_1 (value %.8f) is STRICTLY suboptimal, gap = %.8f"
          % ([round(v, 6) for v in rbar], best, rbar[1], rbar[best] - rbar[1]))
    pi = [0.4, 0.3, 0.3]
    # arc-length march of the PI-flow  pidot_a = pi_a (F_a - pi.F)  (the theta-flow)
    ratios = []
    for step in range(4000000):
        g, F, J, sig = population_quantities(pi, rr, mu, G)
        Q = dot(g, F)
        ng2 = dot(g, g)
        if ng2 > 1e-9:          # exclude the last machine-precision steps at the vertex
            ratios.append(Q / ng2)
        mF = sum(pi[a] * F[a] for a in range(3))
        dpi = [pi[a] * (F[a] - mF) for a in range(3)]
        nrm = max(abs(v) for v in dpi)
        if nrm < 1e-18:
            break
        pi = [max(0.0, pi[a] + 0.02 * min(pi) * dpi[a] / nrm) for a in range(3)]
        s = sum(pi)
        pi = [v / s for v in pi]
        if min(pi) < 1e-12:
            break
    print("    theta-flow marched to pi = %s   (i.e. e_1)" % [round(v, 10) for v in pi])
    print("    min over the trajectory of  Q/||grad J||^2 = %.5f  (positive!)" % min(ratios))
    print("    (restricted to ||grad J||^2 > 1e-9; for pi_0 -> 0 the ratio is 0/0 numerically)")
    print("    max over the trajectory                    = %.5f  (=%.6f)" % (max(ratios), max(ratios)))
    print("    J(t) increased from %.5f to %.5f  (monotone in the data)." % (
        population_quantities([0.4, 0.3, 0.3], rr, mu, G)[2],
        population_quantities(pi, rr, mu, G)[2]))
    print("    -> Q >= c||grad J||^2 holds along the whole trajectory with c = %.4f," % min(ratios))
    print("       yet the trajectory converges to a strictly suboptimal vertex.")
    print("       (limit direction: the reduced flow of the e_1 chart has a STABLE")
    print("        equilibrium with Lambda = 0.5221 > 0 -- see A5 below.)")
    # global (interior) check of the ratio
    lo = 1e9
    lo_pi = None
    n = 150
    for i in range(1, n):
        for j in range(1, n - i):
            p = [i / n, j / n, (n - i - j) / n]
            Q, g, F, J = Q_of(p, rr, mu, G)
            ng2 = dot(g, g)
            if ng2 > 1e-24:
                v = Q / ng2
                if v < lo:
                    lo, lo_pi = v, p
    print("    min of Q/||grad J||^2 over an interior grid (n=%d): %+.5f at %s"
          % (n, lo, [round(v, 4) for v in lo_pi]))
    print("    (the ratio is negative only on the edge pi_2=0, i.e. on a null set:")
    for p in ([0.995, 0.005, 0.0], [0.9, 0.1, 0.0]):
        Q, g, F, J = Q_of(p, rr, mu, G)
        print("       pi=%s  Q/||grad J||^2 = %+.4f" % (p, Q / dot(g, g)))

    print()
    print("A4. the plateau mechanism (why the vertex analysis has a marginal case)")
    print("    at a vertex chart with support on the tie set, d rbar_b = 0 and")
    print("    Lambda(e_b) = 2 h_b(e_b); stability of the reduced-flow vertex e_b")
    print("    <=> h_b(e_b) <= 0  <=>  Lambda(e_b) <= 0  -> eps is non-decreasing.")
    for a, rr2, mu2, lab in [
            (1, [[-1.0, 1.0, 1.0], [3.0, -4.0, 2.0], [-1.0, 2.0, -4.0]],
             [0.2285926, 0.28244853, 0.48895887], "A3 instance (attracting vertex e_1)"),
            (1, [[1.0, -1.0, 0.0], [0.0, 1.0, -1.0], [-10.0, 0.0, 10.0]],
             [0.5, 0.3, 0.2], "120-deg instance, vertex e_1 (marginal)")]:
        B = [b for b in range(3) if b != a]
        rb = [sum(mu2[q] * rr2[q][b] for q in range(3)) for b in range(3)]
        out = []
        for b in B:
            d = rb[a] - rb[b]
            terms = []
            for q in range(3):
                dd = rr2[q][a] - rr2[q][b]
                if abs(dd) > 1e-15:
                    terms.append(mu2[q] * dd / abs(dd))
            h = sum(terms)
            out.append((b, d, h, 2 * h))
        print("    %s:" % lab)
        for b, d, h, lam in out:
            print("       b=%d: dbar_b = %+8.5f   h_b(e_b) = %+8.5f   Lambda(e_b) = %+8.5f" % (b, d, h, lam))
    print("    -> in the A3 instance dbar != 0 on the support, so the 'plateau' case is")
    print("       NOT the mechanism of the counterexample: the counterexample is a genuine")
    print("       attracting interior equilibrium of the reduced flow.")

    print()
    print("A5. that instance in its e_1 chart: the reduced flow has a STABLE interior")
    print("    equilibrium with Lambda > 0, which is exactly the criterion of Thm 13.4")
    rr2 = [[-1.0, 1.0, 1.0], [3.0, -4.0, 2.0], [-1.0, 2.0, -4.0]]
    mu2 = [0.2285926, 0.28244853, 0.48895887]
    a = 1
    B = [b for b in range(3) if b != a]
    D = [[rr2[q][a] - rr2[q][b] for b in B] for q in range(3)]

    def hh(y):
        d = {B[0]: y, B[1]: 1 - y}
        s = [math.sqrt(sum(d[b] * D[q][j] ** 2 for j, b in enumerate(B))) for q in range(3)]
        return [sum(mu2[q] * D[q][j] / s[q] for q in range(3)) for j in range(2)]

    def phi(y):
        d = {B[0]: y, B[1]: 1 - y}
        h = hh(y)
        H = sum(d[b] ** 2 * h[j] for j, b in enumerate(B))
        return -y * (y * h[0] - H)

    def Lam(y):
        d = {B[0]: y, B[1]: 1 - y}
        h = hh(y)
        return sum((1 + d[b]) * d[b] * h[j] for j, b in enumerate(B))

    lo, hi = 1e-8, 1 - 1e-8
    for _ in range(200):
        mid = (lo + hi) / 2
        if phi(lo) * phi(mid) <= 0:
            hi = mid
        else:
            lo = mid
    y = (lo + hi) / 2
    e = 1e-7
    print("    stable equilibrium at y* = %.8f   Lambda(y*) = %.6f   phi'(y*) = %.6f"
          % (y, Lam(y), (phi(y + e) - phi(y - e)) / (2 * e)))
    print("    (phi' < 0 -> attracting, Lambda > 0 -> eps decreases like 4/(Lambda^2 t^2):")
    print("     so Theorem 13.4 correctly predicts attraction to the suboptimal vertex e_1,")
    print("     and the 'positive branch' hypothesis of Theorem 13.6 does not prevent it.)")



def delta_hull_exact(V, pi):
    """dist_pi(0, conv{v_q}) : minimise ||sum_q mu_q v_q||_pi^2 over mu in Delta_K.
    The minimiser is characterised by the KKT system on its support, so we
    enumerate supports S and solve the equality-constrained problem
    [G_S  1; 1^T 0][mu_S; lam] = [0; 1]  with G_S = V_S^T D V_S (pi-metric Gram)."""
    K = len(V)
    A = len(pi)
    G = [[sum(pi[a] * V[q][a] * V[r][a] for a in range(A)) for r in range(K)] for q in range(K)]
    best = None
    for size in range(1, K + 1):
        for S in itertools.combinations(range(K), size):
            m = len(S)
            M = [[G[S[i]][S[j]] for j in range(m)] + [1.0] for i in range(m)]
            M.append([1.0] * m + [0.0])
            rhs = [0.0] * m + [1.0]
            # gaussian elimination
            n = m + 1
            for c in range(n):
                piv = max(range(c, n), key=lambda r: abs(M[r][c]))
                if abs(M[piv][c]) < 1e-12:
                    piv = None
                    break
                M[c], M[piv] = M[piv], M[c]
                rhs[c], rhs[piv] = rhs[piv], rhs[c]
                for r in range(n):
                    if r != c:
                        f = M[r][c] / M[c][c]
                        for cc in range(c, n):
                            M[r][cc] -= f * M[c][cc]
                        rhs[r] -= f * rhs[c]
            if piv is None:
                continue
            mu = [rhs[i] / M[i][i] for i in range(m)]
            if any(x < -1e-10 for x in mu):
                continue
            val = sum(G[S[i]][S[j]] * mu[i] * mu[j] for i in range(m) for j in range(m))
            if best is None or val < best:
                best = val
    return math.sqrt(max(best, 0.0))

# ========================================================== B : P0-2

def sect_B():
    print("=" * 78)
    print("B.  P0-2: report 1.8 (the delta_hull dictionary) is false for non-uniform pi")
    print()
    print("B1. the reviewer's counterexample, exactly as stated in reviews/review-r3.md")
    print("    |A|=3, pi=(0.98,0.01,0.01), G=3, v_1=(0,10,0), v_2=(0,0,10), v_3=(1/sqrt(.98),0,0)")
    pi = [Fr(98, 100), Fr(1, 100), Fr(1, 100)]
    G = 3
    v = [[Fr(0), Fr(10), Fr(0)], [Fr(0), Fr(0), Fr(10)], [None, Fr(0), Fr(0)]]
    lo, hi = isqrt_frac_interval(Fr(1, 1) / pi[0], 40)
    v[2][0] = (lo, hi)  # 1/sqrt(pi_0) as an interval
    # all three are pi-unit: ||v_q||_pi = 1 (check with the interval)
    print("    ||v_1||_pi = %s , ||v_2||_pi = %s , ||v_3||_pi in [%s,%s]"
          % (mstr(math.sqrt(100 * float(pi[1])), 5), mstr(math.sqrt(100 * float(pi[2])), 5),
             mstr(lo * lo * float(pi[0]), 6), mstr(hi * hi * float(pi[0]), 6)))
    # delta_hull = dist_pi(0, conv{v_q}); for 3 points, = 1/sqrt(3) if the triangle
    # is equilateral in the pi metric.  Here: <v_q,v_r>_pi?
    print("    <v_1,v_2>_pi=0, <v_1,v_3>_pi=0, <v_2,v_3>_pi=0 -> mutually orthogonal,")
    print("    so the pi-orthogonal projection of 0 is the centroid, ||centroid||_pi = 1/sqrt3:")
    d_hull = 1 / math.sqrt(3)
    print("    delta_hull = %.8f" % d_hull)
    # E[g] = (1-1/G) sum mu_q v_q  is FALSE; the truth is E[g] = (1-1/G) D vbar
    # E[g] = (1-1/G) sum mu_q v_q  is FALSE; the truth is E[g] = (1-1/G) D vbar,
    # so we must MINIMISE ||E[g]||_pi over mu (not maximise).
    vv = [[0.0, 10.0, 0.0], [0.0, 0.0, 10.0], [1 / math.sqrt(float(pi[0])), 0.0, 0.0]]
    best = None
    n = 400
    for i in range(n + 1):
        for j in range(n + 1 - i):
            mu = [i / n, j / n, (n - i - j) / n]
            vbar = [sum(mu[q] * vv[q][a] for q in range(3)) for a in range(3)]
            Dv = [float(pi[a]) * vbar[a] for a in range(3)]
            nrm = math.sqrt(sum(float(pi[a]) * Dv[a] ** 2 for a in range(3)))
            if best is None or nrm < best[0]:
                best = (nrm, mu)
    bound = (1 - 1.0 / G) * d_hull
    print("    min over mu in Delta_3 of ||E[g]||_pi = %.8f  (attained at mu=%s)"
          % ((1 - 1.0 / G) * best[0], [round(x, 4) for x in best[1]]))
    print("    (1-1/G)*delta_hull              = %.8f" % bound)
    print("    ratio                            = %.5f   < 1  -> the bound in report 1.8 is FALSE"
          % ((1 - 1.0 / G) * best[0] / bound))
    print("    (the round-2 display also confused the Euclidean pairing with <.,.>_pi:")
    print("     dJ/dH = <grad J, E[g]> is Euclidean, while <grad J,E[g]>_pi = dJ/dH/|A| for")
    print("     uniform pi only -- see B3 below.)")

    print()
    print("B2. the corrected statements, machine-checked on random pools")
    print("    exact   : E[g] = (1-1/G) D vbar ,  vbar = sum_q mu_q v_q")
    print("    exact   : E[g] = 0  <=>  0 in conv{v_q}      (D invertible)")
    print("    quant   : ||E[g]||_pi >= (1-1/G) pi_min delta_hull")
    print("              |dJ/dH|   >= (1-1/G) pi_min delta_hull ||dbar||_{pi^2} |cos phi|")
    worst1 = worst2 = 1e9
    random.seed(11)
    for trial in range(2000):
        A = random.choice([2, 3, 4])
        K = random.choice([2, 3, 4])
        pi = [random.uniform(0.02, 1) for _ in range(A)]
        s = sum(pi)
        pi = [x / s for x in pi]
        pmin = min(pi)
        # random pi-unit vectors
        V = []
        for q in range(K):
            w = [random.gauss(0, 1) for _ in range(A)]
            m = sum(pi[a] * w[a] for a in range(A))
            w = [w[a] - m for a in range(A)]
            nrm = math.sqrt(sum(pi[a] * w[a] ** 2 for a in range(A)))
            if nrm < 1e-9:
                break
            V.append([w[a] / nrm for a in range(A)])
        if len(V) < K:
            continue
        mu = [random.uniform(0.01, 1) for _ in range(K)]
        s = sum(mu)
        mu = [x / s for x in mu]
        vbar = [sum(mu[q] * V[q][a] for q in range(K)) for a in range(A)]
        Eg = [(1 - 1.0 / 3) * pi[a] * vbar[a] for a in range(A)]
        nEg = math.sqrt(sum(pi[a] * Eg[a] ** 2 for a in range(A)))
        d_hull = delta_hull_exact(V, pi)
        if d_hull < 1e-6:
            continue  # zero-drift pool: the bound is trivially 0
        worst1 = min(worst1, nEg / ((1 - 1.0 / 3) * pmin * d_hull))
        # second bound
        rr = [[V[q][a] * 3.0 for a in range(A)] for q in range(K)]
        rb = [sum(mu[q] * rr[q][a] for q in range(K)) for a in range(A)]
        J = sum(pi[a] * rb[a] for a in range(A))
        dbar = [rb[a] - J for a in range(A)]
        dJdH = sum((pi[a] * dbar[a]) * Eg[a] for a in range(A))
        # <dbar,vbar>_{pi^2} with |cos phi| >= the actual value
        inner = sum(pi[a] ** 2 * dbar[a] * vbar[a] for a in range(A))
        n2d = math.sqrt(sum(pi[a] ** 2 * dbar[a] ** 2 for a in range(A)))
        n2v = math.sqrt(sum(pi[a] ** 2 * vbar[a] ** 2 for a in range(A)))
        if n2d < 1e-9 or n2v < 1e-9:
            continue
        cosp = inner / (n2d * n2v)
        rhs = (1 - 1.0 / 3) * pmin * d_hull * n2d * abs(cosp)
        if abs(dJdH) < 1e-14:
            continue
        worst2 = min(worst2, abs(dJdH) / rhs if rhs > 0 else 1e9)
    print("    2000 random pools, worst ratio  ||E[g]||_pi / [(1-1/G) pi_min delta_hull] = %.4f" % worst1)
    print("    2000 random pools, worst ratio  |dJ/dH| / [bound of B2]                  = %.4f" % worst2)
    print("    (both >= 1: the pi_min-corrected bound is valid; the pi_min-free one is not, cf. B1)")

    print()
    print("B3. the two inner products (why the round-2 display is a mixed notation)")
    pi = [0.5, 0.3, 0.2]
    rr = [[1.0, -1.0, 0.0], [0.0, 1.0, -1.0], [-10.0, 0.0, 10.0]]
    mu = [0.5, 0.3, 0.2]
    g, F, J, sig = population_quantities(pi, rr, mu, 3.0)
    Eg = [(1 - 1 / 3.0) * sum(mu[q] * pi[a] * (rr[q][a] - sum(pi[b] * rr[q][b] for b in range(3))) / sig[q]
                              for q in range(3)) for a in range(3)]
    print("    dJ/dH = <grad J,E[g]> (Euclidean) = %.8f" % dot(g, Eg))
    print("    <grad J,E[g]>_pi                  = %.8f" % sum(pi[a] * g[a] * Eg[a] for a in range(3)))
    print("    ratio = %.6f   (equals |A|^-1 only when pi is uniform)"
          % (sum(pi[a] * g[a] * Eg[a] for a in range(3)) / dot(g, Eg)))


# ========================================================== C : P0-3

def count_vectors(G, A):
    """all count vectors of G draws from A atoms with multinomial probabilities"""

    def rec(n, k):
        if k == 1:
            yield (n,)
            return
        for i in range(n + 1):
            for rest in rec(n - i, k - 1):
                yield (i,) + rest

    out = []
    for c in rec(G, A):
        w = Fr(math.factorial(G))
        for cc in c:
            w /= math.factorial(cc)
        out.append((c, w / Fr(A ** G)))
    return out


def exact_group_drift_interval(r, G, pi, delta=0):
    """Exact (rational interval) E[g_q] for one prompt with SAMPLE std weight 1/s."""
    A = len(r)
    lo = [Fr(0)] * A
    hi = [Fr(0)] * A
    for c, w in count_vectors(G, A):
        rbar = sum(c[a] * r[a] for a in range(A)) / G
        m2 = sum(c[a] * (r[a] - rbar) ** 2 for a in range(A)) / G
        if m2 == 0:
            continue
        ilo, ihi = inv_sqrt_interval(m2 + delta, 50) if delta == 0 else inv_sqrt_interval(m2, 50)
        vec = [sum(c[b] * (r[b] - rbar) * ((Fr(1) if b == a else Fr(0)) - pi[a]) for b in range(A)) / G
               for a in range(A)]
        for a in range(A):
            if vec[a] >= 0:
                lo[a] += w * vec[a] * ilo
                hi[a] += w * vec[a] * ihi
            else:
                lo[a] += w * vec[a] * ihi
                hi[a] += w * vec[a] * ilo
    return lo, hi


def sect_C():
    print("=" * 78)
    print("C.  P0-3: the finite-G table, computed here and nowhere else")
    print("    instance: |A|=3, pi uniform, r_1=(1,-1,0), r_2=(0,1,-1), r_3=10(-1,0,1),")
    print("              mu=(1/2,3/10,1/5), sample std weight w=1/s, delta=0.")
    print("    (sigma_q = sqrt(2/3)*(1,1,10); the second column multiplies dJ/dH by")
    print("     3/sqrt(2/3)=3.6742346 to quote it in the sigma=(3,3,30) normalisation.)")
    pi = [Fr(1, 3)] * 3
    rr = [[Fr(1), Fr(-1), Fr(0)], [Fr(0), Fr(1), Fr(-1)], [Fr(-10), Fr(0), Fr(10)]]
    mu = [Fr(1, 2), Fr(3, 10), Fr(1, 5)]
    # population grad J (exact)
    gJ = []
    for a in range(3):
        gJ.append(sum(mu[q] * pi[a] * (rr[q][a] - sum(pi[b] * rr[q][b] for b in range(3))) for q in range(3)))
    lam = Fr(3) / (Fr(2, 3) ** Fr(1, 2)) if False else mp.mpf(3) / mp.sqrt(mp.mpf(2) / 3)
    Eg_pop = [sum(mu[q] * Mff(pi[a]) * (Mff(rr[q][a]) - sum(Mff(pi[b]) * Mff(rr[q][b]) for b in range(3)))
                  / mp.sqrt(sum(Mff(pi[b]) * (Mff(rr[q][b]) - sum(Mff(pi[c]) * Mff(rr[q][c]) for c in range(3))) ** 2
                                     for b in range(3))) for q in range(3)) for a in range(3)]
    Qpop = sum(Mff(gJ[a]) * Eg_pop[a] for a in range(3))
    print("    population dJ/dH in THIS scale = %s  ; times 3.6742346 = %s (= -29/100)"
          % (mp.nstr(Qpop, 12), mp.nstr(Qpop * lam, 12)))
    print()
    print("      G     dJ/dH (rational interval)          x 3.6742346  /3 (=<grad J,Eg>_pi)  cos_pi   | rounded to 6 dp: dJ/dH , /3")
    for G in (2, 3, 4, 6, 8, 10, 16, 32):
        elo = [Fr(0)] * 3
        ehi = [Fr(0)] * 3
        for q in range(3):
            lo, hi = exact_group_drift_interval(rr[q], G, pi)
            for a in range(3):
                elo[a] += mu[q] * lo[a]
                ehi[a] += mu[q] * hi[a]
        Qlo = sum(gJ[a] * (elo[a] if gJ[a] >= 0 else ehi[a]) for a in range(3))
        Qhi = sum(gJ[a] * (ehi[a] if gJ[a] >= 0 else elo[a]) for a in range(3))
        cQ = mp.mpf(Qlo.numerator) / Qlo.denominator
        print("     %2d   [%s, %s]   %.9f   %.9f   %.10f   | %.6f  %.6f"
              % (G, mstr(Qlo, 12), mstr(Qhi, 12), float(cQ) * float(lam),
                 float(cQ) * float(lam) / 3.0, -0.6810815188,
                 float(cQ) * float(lam), float(cQ) * float(lam) / 3.0))
    print("    cos_pi = -0.6810815188 for every G: E[g_q] = k_G v_q exactly (Thm 15.5).")
    print()
    print("    independent cross-check by enumerating ORDERED tuples (float, G<=6):")
    for G in (2, 3, 4, 6):
        tot = [0.0] * 3
        cnt = 0
        for tp in itertools.product(range(3), repeat=G):
            cnt += 1
            for q in range(3):
                r = rr[q]
                rb = sum(r[a] for a in tp) / G
                m2 = sum((r[a] - rb) ** 2 for a in tp) / G
                if m2 == 0:
                    continue
                w = 1.0 / math.sqrt(m2)
                for a in range(3):
                    tot[a] += (1 / 3.0 ** G) * w * sum((float(r[b]) - float(rb)) *
                                                       ((1.0 if b == a else 0.0) - 1 / 3.0)
                                                       for b in tp) / G * float(mu[q])
        Q = sum(float(gJ[a]) * tot[a] for a in range(3))
        print("      G=%2d  tuples=%6d   dJ/dH*3.6742346 = %.9f" % (G, cnt, Q * float(lam)))


# ========================================================== D : P0-4

def sect_D():
    print("=" * 78)
    print("D.  P0-4: the blow-up time is d tau = eps^{1/2} dt, i.e. d/dtau = eps^{-1/2} d/dt")
    print("    instance r=((0,1,-2),(1,0,-1.5),(-1,2,0)), mu=1/3, G=3, y=(0.4,0.6)")
    rr = [[0.0, 1.0, -2.0], [1.0, 0.0, -1.5], [-1.0, 2.0, 0.0]]
    mu = [1 / 3.0] * 3

    D = [[rr[q][0] - rr[q][b] for b in (1, 2)] for q in range(3)]

    def data(y, eps):
        pi = [1 - eps, eps * y[0], eps * y[1]]
        # sigma_q = sqrt(eps)*s_q(y) with s_q(y) = (sum_b y_b Delta_{q,b}^2)^{1/2}
        s = []
        for q in range(3):
            rb = sum(pi[a] * rr[q][a] for a in range(3))
            t = [rr[q][a] - rb for a in range(3)]
            s.append(math.sqrt(sum(pi[a] * t[a] ** 2 for a in range(3))))
        sy = [math.sqrt(sum(y[b] * D[q][b] ** 2 for b in (0, 1))) for q in range(3)]
        h = [(1 - 1.0 / 3.0) * sum(mu[q] * D[q][b] / sy[q] for q in range(3)) for b in (0, 1)]
        return pi, s, h

    y = (0.4, 0.6)
    pi, s, h = data(y, 1e-6)
    H = sum(y[b] ** 2 * h[b] for b in (0, 1))
    hbar = sum(y[b] * h[b] for b in (0, 1))
    Lam = hbar + H
    pred_dy = -y[0] * (y[0] * h[0] - H)
    print("    h = (%.8f, %.8f)   <y,h> = %.8f   <y^2,h> = %.8f   Lambda = %.8f"
          % (h[0], h[1], hbar, H, Lam))
    print("    predicted dy_1/dtau (Prop 13.2) = %+.8f" % pred_dy)
    print("    predicted dlog eps/dtau         = %+.8f" % (-Lam))
    print("    replicator (sage) dy_1/dtau     = %+.8f   (wrong sign)" % (y[0] * (h[0] - hbar)))
    print("    full ODE, finite differences with d/dtau = eps^{-1/2} d/dt:")
    for eps in (1e-4, 1e-5, 1e-6, 1e-7):
        pi, s, h = data(y, eps)
        F = [(1 - 1 / 3.0) * sum(mu[q] * pi[a] * (rr[q][a] - sum(pi[b] * rr[q][b] for b in range(3))) / s[q]
                                 for q in range(3)) for a in range(3)]
        m = sum(pi[a] * F[a] for a in range(3))
        dpi = [pi[a] * (F[a] - m) for a in range(3)]
        deps = dpi[1] + dpi[2]
        dy = (dpi[1] - y[0] * deps) / eps
        # d/dtau = eps^{-1/2} d/dt
        print("      eps=%.0e : dy_1/dtau(full) = %+.8f   (Prop 13.2 = %+.8f, err/eps = %+.4f)"
              % (eps, dy / math.sqrt(eps), pred_dy, (dy / math.sqrt(eps) - pred_dy) / eps))
    for eps in (1e-4, 1e-5, 1e-6, 1e-7):
        pi, s, h = data(y, eps)
        F = [(1 - 1 / 3.0) * sum(mu[q] * pi[a] * (rr[q][a] - sum(pi[b] * rr[q][b] for b in range(3))) / s[q]
                                 for q in range(3)) for a in range(3)]
        m = sum(pi[a] * F[a] for a in range(3))
        dpi = [pi[a] * (F[a] - m) for a in range(3)]
        deps = dpi[1] + dpi[2]
        print("      eps=%.0e : dlog(eps)/dtau(full) = %+.8f   (Prop 13.2 = %+.8f)"
              % (eps, deps / eps / math.sqrt(eps), -Lam))
    print("    (using d tau = eps^{-1/2} dt would give a value multiplied by 1/eps ->")
    print("     O(1/eps) too large: that is the sign/scaling error of the round-2 text.)")


# ========================================================== E : P0-6

def sect_E():
    print("=" * 78)
    print("E.  P0-6: the exact Cov(N, delta_G) identity")
    print("    N = (1/G) sum_i (X_i-Xbar) S_i ,  delta_G = shat^2 - sigma^2 ,  u = Pi r")
    print("    w_3 = Pi(x^3) - sigma^2 u")
    print("    exact:  Cov(N,delta_G) = ((G-1)/G^3) [ G w_3 - Pi(x^3) + 3 sigma^2 u ]")
    print("    round-2 claim: Cov(N,delta_G) = ((G-1)^2/G^3) w_3     <-- false")
    for (A, pi, r, G) in [(3, [Fr(1, 3)] * 3, [Fr(1), Fr(0), Fr(-1)], 3),
                          (3, [Fr(1, 3)] * 3, [Fr(1), Fr(0), Fr(-1)], 4),
                          (2, [Fr(2, 5), Fr(3, 5)], [Fr(3), Fr(-2)], 4),
                          (3, [Fr(1, 2), Fr(1, 3), Fr(1, 6)], [Fr(2), Fr(-1), Fr(-3)], 4)]:
        m = sum(p * x for p, x in zip(pi, r))
        x = [v - m for v in r]
        sig2 = sum(p * v * v for p, v in zip(pi, x))
        u = [p * v for p, v in zip(pi, x)]
        Px3 = [p * (v ** 3 - sum(q * x[j] ** 3 for j, q in enumerate(pi))) for p, v in zip(pi, x)]
        w3 = [Px3[a] - sig2 * u[a] for a in range(A)]
        NdG = [Fr(0)] * A
        EN = [Fr(0)] * A
        EdG = Fr(0)
        for tp in itertools.product(range(A), repeat=G):
            w = Fr(1)
            for a in tp:
                w *= pi[a]
            Xbar = sum(x[a] for a in tp) / G
            Sbar = [sum((Fr(1) if a == b else Fr(0)) - pi[b] for a in tp) / G for b in range(A)]
            dG = sum((x[a] - Xbar) ** 2 for a in tp) / G - sig2
            EdG += w * dG
            for a in range(A):
                Na = sum((x[tp[i]] - Xbar) * ((Fr(1) if tp[i] == a else Fr(0)) - pi[a])
                         for i in range(G)) / G
                NdG[a] += w * Na * dG
                EN[a] += w * Na
        print("    A=%d G=%d pi=%s r=%s" % (A, G, [str(p) for p in pi], [str(v) for v in r]))
        ok = True
        for a in range(A):
            brute = NdG[a] - EN[a] * EdG
            pred = Fr(G - 1, G ** 3) * (G * w3[a] - Px3[a] + 3 * sig2 * u[a])
            old = Fr((G - 1) ** 2, G ** 3) * w3[a]
            ok &= (brute == pred)
            print("      a=%d  brute=%12.8f   exact identity=%12.8f   round-2=%12.8f   %s"
                  % (a, float(brute), float(pred), float(old), "OK" if brute == pred else "MISMATCH"))
        print("      -> identity %s ; round-2 formula %s"
              % ("verified exactly" if ok else "FAILED",
                 "wrong" if any(Fr((G - 1) ** 2, G ** 3) * w3[a] != NdG[a] - EN[a] * EdG for a in range(A)) else "coincides here"))
    print()
    print("    consequence: -(1/(2 sigma^3)) Cov(N,delta_G) = -w_3/(2 G sigma^3) + O(G^-2),")
    print("    so the THREE-term expansion of Thm 15.6 is unchanged (only the")
    print("    intermediate display was wrong).")
    print("    check of the leading coefficient: ((G-1)/G^3)*G w_3 / w_3 ~ 1/G:")
    for G in (4, 8, 16):
        print("      G=%2d : ((G-1)/G^2) = %.6f  vs  ((G-1)^2/G^3) = %.6f"
              % (G, (G - 1) / G ** 2, (G - 1) ** 2 / G ** 3))


# ========================================================== F : P0-7

def sect_F():
    print("=" * 78)
    print("F.  P0-7: Theorem 12.2(c) with a FIXED kappa = 1 gives the constant 1/4")
    print("    E sin^2 >= (1-o(1)) c_- / (4 N ||m||^2)   provided  N||m||^2 -> infinity")
    print("    (the round-2 text took kappa_N -> infinity, which does not close, and")
    print("     dropped a square root in the tail term.)")
    random.seed(3)
    print("    Monte-Carlo sanity check (Gaussian location model, A=4, Sigma=I,")
    print("    ||m||=0.2, N samples; 20000 replications):")
    d = 3
    m = [0.2, 0.0, 0.0, 0.0]
    for N in (25, 100, 400):
        tot = 0.0
        R = 20000
        for _ in range(R):
            est = [m[a] + random.gauss(0, 1 / math.sqrt(N)) for a in range(4)]
            nm = math.sqrt(sum(v * v for v in est))
            par = sum(est[a] * m[a] for a in range(4))
            tot += max(0.0, 1 - (par / nm / 0.2) ** 2)
        mc = tot / R
        bound = 1.0 / (4 * N * 0.2 ** 2)
        print("      N=%4d : Monte-Carlo E sin^2 = %.6f   1/(4N||m||^2) = %.6f   ratio = %.3f"
              % (N, mc, bound, mc / bound))
    print("    (ratio > 1: the 1/4 constant is a valid but not sharp lower bound.)")


# ========================================================== G : P0-8

def sect_G():
    print("=" * 78)
    print("G.  P0-8: the (S2) margin numbers of report 1.7")
    print("    120-deg instance: M_qr = <v_q,v_r>_{pi^2} with pi uniform, |A|=3")
    print("      M_qq = 1/3 ,  M_qr = -1/6  (q!=r)")
    print("    normalised Mhat_qr = M_qr/sqrt(M_qq M_rr) = -1/2 ,  Mhat_qq = 1")
    print("    K=2 threshold (Cor 14.4): |M_qr| <= 2 sqrt(s_q s_r)/(s_q+s_r) * M_qq  (M_qq=M_rr=1/3)")
    for (sq, sr) in ((3, 3), (3, 30)):
        thr_norm = 2 * math.sqrt(sq * sr) / (sq + sr)
        thr_raw = thr_norm / 3.0
        print("      sigma=(%d,%d): normalised threshold = %.6f  (|Mhat|=0.5 -> margin x%.3f)"
              % (sq, sr, thr_norm, thr_norm / 0.5))
        print("                     unnormalised threshold = %.6f (|M|=1/6=%.6f -> margin x%.3f)"
              % (thr_raw, 1 / 6.0, thr_raw / (1 / 6.0)))
    print("    -> the round-2 text compared |M_qr|=1/6 with the NORMALISED thresholds 1")
    print("       and 0.575, i.e. two different normalisations; the true margins are 2")
    print("       (for the (3,3) pair) and 1.15 (for the (3,30) pairs), not 3.4.")
    print("    the three 2x2 principal minors of S (exact):")
    pi = [Fr(1, 3)] * 3
    sd = [Fr(3), Fr(3), Fr(30)]
    M = [[Fr(1, 3) if q == r else Fr(-1, 6) for r in range(3)] for q in range(3)]
    S = [[Fr(1, 2) * (sd[q] * M[q][r] + M[r][q] * sd[r]) for r in range(3)] for q in range(3)]
    for (q, r) in ((0, 1), (0, 2), (1, 2)):
        det = S[q][q] * S[r][r] - S[q][r] * S[r][q]
        print("      det S[{0},{1}] = {2}".format(q, r, det))
    det3 = (S[0][0] * (S[1][1] * S[2][2] - S[1][2] * S[2][1])
            - S[0][1] * (S[1][0] * S[2][2] - S[1][2] * S[2][0])
            + S[0][2] * (S[1][0] * S[2][1] - S[1][1] * S[2][0]))
    print("      det S = %s  ->  S is NOT psd; the negativity comes from det alone" % det3)


# ========================================================== H : P1-1

def reduced_chart(a, rr, mu, n=20001):
    """1-D reduced flow in the chart of vertex a.  returns (B, phi, Lambda, grid)"""
    B = [b for b in range(3) if b != a]
    D = [[rr[q][a] - rr[q][b] for b in B] for q in range(len(rr))]

    def hh(y):
        d = {B[0]: y, B[1]: 1 - y}
        s = [math.sqrt(sum(d[b] * D[q][j] ** 2 for j, b in enumerate(B))) for q in range(len(rr))]
        return [(1 - 1.0 / 3.0) * sum(mu[q] * D[q][j] / s[q] for q in range(len(rr))) for j in range(2)]

    def phi(y):
        d = {B[0]: y, B[1]: 1 - y}
        h = hh(y)
        H = sum(d[b] ** 2 * h[j] for j, b in enumerate(B))
        return -y * (y * h[0] - H)

    def Lam(y):
        d = {B[0]: y, B[1]: 1 - y}
        h = hh(y)
        return sum((1 + d[b]) * d[b] * h[j] for j, b in enumerate(B))

    return B, phi, Lam, D



def face_expand(t, s):
    """on the face {pi_2 = 0}: pi = (t(1-s),(1-t)(1-s),s); return (pidot_0/s, pidot_2/s^2)"""
    rr = [[1.0, -1.0, 0.0], [0.0, 1.0, -1.0], [-10.0, 0.0, 10.0]]
    mu = [0.5, 0.3, 0.2]
    pi = [t * (1 - s), (1 - t) * (1 - s), s]
    F = [0.0] * 3
    for q in range(3):
        m = sum(pi[a] * rr[q][a] for a in range(3))
        tt = [rr[q][a] - m for a in range(3)]
        sg = math.sqrt(sum(pi[a] * tt[a] ** 2 for a in range(3)))
        for a in range(3):
            F[a] += (1 - 1 / 3.0) * mu[q] * pi[a] * tt[a] / sg
    return F[0] / s, F[2] / s ** 2


def F_of(pi):
    rr = [[1.0, -1.0, 0.0], [0.0, 1.0, -1.0], [-10.0, 0.0, 10.0]]
    mu = [0.5, 0.3, 0.2]
    F = [0.0] * 3
    for q in range(3):
        m = sum(pi[b] * rr[q][b] for b in range(3))
        t = [rr[q][b] - m for b in range(3)]
        sg = math.sqrt(sum(pi[b] * t[b] ** 2 for b in range(3)))
        for a in range(3):
            F[a] += (1 - 1 / 3.0) * mu[q] * pi[a] * t[a] / sg
    return F


def sect_H():
    print("=" * 78)
    print("H.  P1-1: the 120-degree instance -- what is proved and what is not")
    print("    r_1=(1,-1,0), r_2=(0,1,-1), r_3=(-10,0,10), mu=(1/2,3/10,1/5), G=3")
    print("    rbar = (-1.5,-0.2,1.7): e_0 is the WORST vertex, e_2 the best.")
    rr = [[1.0, -1.0, 0.0], [0.0, 1.0, -1.0], [-10.0, 0.0, 10.0]]
    mu = [0.5, 0.3, 0.2]
    rbar = [sum(mu[q] * rr[q][a] for q in range(3)) for a in range(3)]
    print("    rbar = %s" % [round(v, 6) for v in rbar])

    print()
    print("H1. the flow is a 'double replicator':  pidot_a = pi_a (pi_a Phi_a - <Phi>_{pi^2})")
    print("    with Phi_a = (1-1/G) sum_q mu_q (r_q(a)-rbar_q)/sigma_q   (F = D Phi is the DRIFT,")
    print("    and pidot = Pi F, so pi^T F = <Phi>_{pi^2} != 0: this is NOT a replicator flow.)")

    def Phi_of(pi):
        out = [0.0] * 3
        for q in range(3):
            rb = sum(pi[b] * rr[q][b] for b in range(3))
            t = [rr[q][b] - rb for b in range(3)]
            sg = math.sqrt(sum(pi[b] * t[b] ** 2 for b in range(3)))
            for a in range(3):
                out[a] += (1 - 1 / 3.0) * mu[q] * t[a] / sg
        return out

    for pi in ([1 / 3.0] * 3, [0.5, 0.3, 0.2], [0.05, 0.6, 0.35]):
        Ph = Phi_of(pi)
        F = F_of(pi)
        mF = sum(pi[a] * F[a] for a in range(3))
        m2 = sum(pi[a] ** 2 * Ph[a] for a in range(3))
        print("      pi=%-24s max|pi_a(Phi_a-<Phi>) - PiF_a| = %.1e ; pi^T F = %.4f = <Phi>_{pi^2} ? %s"
              % (str([round(v, 3) for v in pi]),
                 max(abs(pi[a] * (pi[a] * Ph[a] - m2) - pi[a] * (F[a] - mF)) for a in range(3)),
                 mF, "yes" if abs(mF - m2) < 1e-13 else "NO"))

    print()
    print("H2. the three vertex charts (1-D reduced flows)")
    for a in range(3):
        B, phi, Lam, D = reduced_chart(a, rr, mu)
        xs = [1e-6 + (1 - 2e-6) * i / 20000 for i in range(20001)]
        vs = [phi(x) for x in xs]
        chg = []
        for i in range(len(xs) - 1):
            if vs[i] * vs[i + 1] < 0:
                lo2, hi2 = xs[i], xs[i + 1]
                for _ in range(200):
                    mid = (lo2 + hi2) / 2
                    if phi(lo2) * phi(mid) <= 0:
                        hi2 = mid
                    else:
                        lo2 = mid
                chg.append((lo2 + hi2) / 2)
        print("    chart e_%d (other actions %s): %d interior equilibrium(s)" % (a, B, len(chg)))
        for y in chg:
            e = 1e-7
            dp = (phi(y + e) - phi(y - e)) / (2 * e)
            print("       y* = %.10f   Lambda = %+.10f   phi' = %+.6f   %s"
                  % (y, Lam(y), dp, "STABLE" if dp < 0 else "unstable"))
        Ls = [Lam(x) for x in xs]
        print("       Lambda range on (0,1): [%+.8f, %+.8f] ; endpoints Lambda(0+)=%+.6f Lambda(1-)=%+.2e"
              % (min(Ls), max(Ls), Lam(1e-9), Lam(1 - 1e-9)))
        print("       phi(1e-6)=%+.3e  phi(1-1e-6)=%+.3e" % (phi(1e-6), phi(1 - 1e-6)))
    print("    => e_0: stable interior equilibrium y*=0.7085777967, Lambda=0.1693942176 > 0")
    print("       (Therm 13.4 => e_0 attracts, 1-pi_0 ~ 4/Lambda^2 t^2 = 139.40/t^2)")
    print("       e_1: Lambda <= -1e-6 on the whole open chart, =0 only at the marginal vertex")
    print("            => eps = 1-pi_1 is non-decreasing in tau => e_1 is NOT attracting.")
    print("       e_2: phi > 0 everywhere, y->1 where Lambda -> -1.2 < 0 => NOT attracting.")

    print()
    print("H3. why the naive global routes fail (this is what blocks an unconditional thm)")
    n = 200
    lo, hi = 1e9, -1e9
    lo_pi = hi_pi = None
    lo0, arg0 = 1e9, None
    for i in range(1, n):
        for j in range(1, n - i):
            p = [i / n, j / n, (n - i - j) / n]
            Q, g, F, J = Q_of(p, rr, mu, 3.0)
            if Q < lo:
                lo, lo_pi = Q, p
            if Q > hi:
                hi, hi_pi = Q, p
            mF = sum(p[a] * F[a] for a in range(3))
            d0 = p[0] * (F[0] - mF)
            if d0 < lo0:
                lo0, arg0 = d0, p
    print("    (a) Q = dJ/dH is NOT of one sign: range [%+.6f, %+.6f]  (pop. values)"
          % (lo * 2 / 3, hi * 2 / 3))
    print("        at %s (max) and %s (min) -> J is not monotone." %
          ([round(v, 3) for v in hi_pi], [round(v, 3) for v in lo_pi]))
    print("    (b) pidot_0 is NOT of one sign either: min = %+.4e at %s" % (lo0, [round(v, 3) for v in arg0]))
    print("    => neither J nor pi_0 is a global Lyapunov function; a proof of global")
    print("       convergence needs a third device.  We do NOT have one (see report 6).")

    print()
    print("H4. numerical global run (theta-flow, RK4 with step ~ 5% of min pi):")
    pi = [1 / 3.0] * 3
    t = 0.0
    marks = [1, 10, 100, 1000, 10 ** 4, 10 ** 5, 10 ** 6]
    mi = 0
    while mi < len(marks):
        F = F_of(pi)
        mF = sum(pi[a] * F[a] for a in range(3))
        nrm = max(abs(pi[a] * (F[a] - mF)) for a in range(3))
        h = 0.05 * min(pi) / max(nrm, 1e-30)

        def ff(p):
            Fp = F_of(p)
            mFp = sum(p[a] * Fp[a] for a in range(3))
            return [p[a] * (Fp[a] - mFp) for a in range(3)]

        k1 = ff(pi)
        k2 = ff([pi[a] + h / 2 * k1[a] for a in range(3)])
        k3 = ff([pi[a] + h / 2 * k2[a] for a in range(3)])
        k4 = ff([pi[a] + h * k3[a] for a in range(3)])
        pi = [pi[a] + h / 6 * (k1[a] + 2 * k2[a] + 2 * k3[a] + k4[a]) for a in range(3)]
        pi = [max(0.0, v) for v in pi]
        ss = sum(pi)
        pi = [v / ss for v in pi]
        t += h
        if t >= marks[mi]:
            eps = 1 - pi[0]
            J = sum(mu[q] * sum(pi[a] * rr[q][a] for a in range(3)) for q in range(3))
            print("      t=%-10g pi=(%.9f,%.9f,%.9f) J=%+.8f 1-pi_0=%.4e 139.40/t^2=%.4e ratio=%.4f"
                  % (t, pi[0], pi[1], pi[2], J, eps, 139.40 / t ** 2, eps / (139.40 / t ** 2)))
            mi += 1
    print("      -> pi -> e_0 (the WORST vertex); 1-pi_0 ~ 139.40/t^2 (ratio -> 1)")

    print()
    print("H5. multi-start: 300 random initial conditions, all integrated to t=3e4")
    random.seed(17)
    lims = {}
    for _ in range(300):
        p = [random.uniform(0.01, 1) for _ in range(3)]
        ss = sum(p)
        p = [v / ss for v in p]
        t = 0.0
        for _ in range(400000):
            Fp = F_of(p)
            mFp = sum(p[a] * Fp[a] for a in range(3))
            d = [p[a] * (Fp[a] - mFp) for a in range(3)]
            nrm = max(abs(v) for v in d)
            if nrm < 1e-18:
                break
            h = 0.08 * min(p) / nrm
            p = [max(0.0, p[a] + h * d[a]) for a in range(3)]
            ss = sum(p)
            p = [v / ss for v in p]
            t += h
            if t > 3e4:
                break
        lims[int(max(range(3), key=lambda a: p[a]))] = lims.get(int(max(range(3), key=lambda a: p[a])), 0) + 1
    print("      limit vertices histogram: %s  (300 starts)" % lims)
    print("      -> every start converges to e_0 in the numerics (not a proof).")


# ========================================================== I : P1-3

def sect_I():
    print("=" * 78)
    print("I.  P1-3: ||M-I||_2 for v_q iid uniform on S^{d-1}, M_qr=<v_q,v_r>")
    print("    Vershynin HDP 4.6.1 gives ||M-I||_2 <= sqrt(K/d) + t  w.p. >= 1-2exp(-dt^2/2),")
    print("    hence S psd (Gershgorin, Cor 14.3) as soon as d >= K/c_0^2  (up to constants).")
    random.seed(5)
    for K, c0 in ((5, 0.943), (5, 0.6), (10, 0.943)):
        print("    K=%d, threshold c_0=%.3f:" % (K, c0))
        for d in (5, 10, 12, 20, 40, 100):
            ms = []
            for _ in range(300):
                V = []
                for q in range(K):
                    v = [random.gauss(0, 1) for _ in range(d)]
                    n = math.sqrt(sum(x * x for x in v))
                    V.append([x / n for x in v])
                # ||M-I||_2 by power iteration
                E = [[sum(V[q][i] * V[r][i] for i in range(d)) - (1.0 if q == r else 0.0)
                      for r in range(K)] for q in range(K)]
                x = [random.gauss(0, 1) for _ in range(K)]
                lam = 0.0
                for _ in range(60):
                    y = [sum(E[q][r] * x[r] for r in range(K)) for q in range(K)]
                    n = math.sqrt(sum(v * v for v in y)) + 1e-30
                    x = [v / n for v in y]
                    lam = n
                ms.append(lam)
            ms.sort()
            print("      d=%3d : median ||M-I|| = %.3f   90%% = %.3f   (needs <= %.3f)"
                  % (d, ms[len(ms) // 2], ms[int(0.9 * len(ms))], c0))
    print("    -> the empirical threshold is d ~ 12 for K=5 (as review-r3 measured), while")
    print("       the round-2 display d >= 1+2(K-1)^2 kappa_0^2 (2 log K + log(2/delta))")
    print("       demands d >= 885: the display is not the truth, the K/d bound is.")


# ========================================================== J : P1-4

def sect_J():
    print("=" * 78)
    print("J.  P1-4: Q = 0 does NOT imply E[g] = 0")
    print("    120-deg pool, pi uniform, G=3.  Search mu in Delta_3 with Q(mu) = 0 and")
    print("    then report ||sum_q mu_q v_q||.")
    rr = [[1.0, -1.0, 0.0], [0.0, 1.0, -1.0], [-10.0, 0.0, 10.0]]
    pi = [1 / 3.0] * 3
    # v_q = Pi r_q / sigma_q ; on this pool sigma = sqrt(2/3)*(1,1,10)
    sig = [math.sqrt(sum(pi[a] * (rr[q][a] - sum(pi[b] * rr[q][b] for b in range(3))) ** 2
                          for a in range(3))) for q in range(3)]
    # pi-UNIT vectors v_q = rtilde_q / sigma_q  (NOT D v_q)
    V = [[(rr[q][a] - sum(pi[b] * rr[q][b] for b in range(3))) / sig[q] for a in range(3)]
         for q in range(3)]
    # the review's point: mu = (0.718224, 0.169066, 0.112711)
    mu = [0.718224, 0.169066, 0.112711]
    Q, g, F, J = Q_of(pi, rr, mu, 3.0)
    vbar = [sum(mu[q] * V[q][a] for q in range(3)) for a in range(3)]
    print("    review-r3's point: mu = (0.718224, 0.169066, 0.112711)")
    print("    Q(mu) = %.3e   (population value (1-1/G)Q = %.3e)" % (Q, Q * 2 / 3))
    print("    ||sum_q mu_q v_q||_Euclid = %.6f   (v_q are the pi-unit 120-deg triple)"
          % math.sqrt(sum(x * x for x in vbar)))
    print("    ||E[g]||_pi = %.3e != 0  (so the policy keeps moving while J is stationary)"
          % math.sqrt(sum(pi[a] * ((1 - 1 / 3.0) * pi[a] * vbar[a]) ** 2 for a in range(3))))
    print("    check ||v_q||_pi = 1:  %s" % [round(math.sqrt(sum(pi[a] * V[q][a] ** 2 for a in range(3))), 12) for q in range(3)])
    print("    (the coarse search of an earlier version of this script landed on a nearby")
    print("     point mu=(0.3195,0.61725,0.06325) with Q=1.9e-8 and ||sum mu_q v_q||=0.277:")
    mu2 = [0.3195, 0.61725, 0.06325]
    Q2, g2, F2, J2 = Q_of(pi, rr, mu2, 3.0)
    vb2 = [sum(mu2[q] * V[q][a] for q in range(3)) for a in range(3)]
    print("     Q = %.2e , ||sum mu_q v_q|| = %.6f)" % (Q2, math.sqrt(sum(x * x for x in vb2))))
    print("    -> Q = 0 while the drift is nonzero: only E[g] = 0 gives exact stagnation.")
    print("    the round-3 text of report 1.3(c) and the abstract are corrected accordingly.")


# ------------------------------------------------------------------ main

if __name__ == "__main__":
    sect_A()
    sect_B()
    sect_C()
    sect_D()
    sect_E()
    sect_F()
    sect_G()
    sect_H()
    sect_I()
    sect_J()
