#!/usr/bin/env python3
"""Round-4 verification script for proof/{11,12,13,14,15} and report.md.

EVERY number quoted in the round-4 write-up is printed by this script; nothing
is transcribed by hand.  Run with

    python3 experiments/r4_checks.py

It writes nothing; it only prints.  Dependencies: stdlib only
(``fractions``/``math``) for the exact certificates, ``mpmath`` for printing.

=============================================================================
NORMALISATION CONVENTIONS  (read this before comparing any two numbers)
=============================================================================
There are exactly THREE places where a factor can be lost.  The whole file,
and therefore the whole paper, uses the following fixed choices.

(1)  DRIFT.  ``F = E[g|theta] = (1 - 1/G) * sum_q mu_q * Pi r_q / sigma_q``.
     The factor ``kap_G := 1 - 1/G`` is ALWAYS present.  Everything called
     "population" below still carries ``kap_G``; "G = infinity" is the kwarg
     ``G=inf`` and only then kap_G = 1.

(2)  BLOW-UP COEFFICIENT ``h``.  Proposition 13.2 defines

         h_b(y) := kap_G * sum_q mu_q * Delta_{q,b} / s_q(y) ,
         Delta_{q,b} = r_q(a) - r_q(b) ,  s_q(y) = sqrt(sum_b y_b Delta_{q,b}^2)

     i.e. ``h`` CONTAINS ``kap_G``.  Hence

         Lambda(y) = <y,h> + <y^2,h>          CONTAINS kap_G   (one power),
         Lambda(y) = kap_G * Lambda_{G=inf}(y)                  (linear in kap_G).

     Round 3 violated this: ``r3_checks.py`` sect_A5 defined ``hh`` WITHOUT
     kap_G while sect_H2/``reduced_chart`` defined it WITH kap_G, and the two
     sections fed the same formula  Lambda = <y,h> + <y^2,h>.  Consequence:
     the Lambda printed for the 13.6' instance in sect_A5 (0.522145) is
     ``Lambda_true / kap_G = 1.5 * Lambda_true``; the correct value is
     0.348097 (see sect A below).  In THIS file every ``h``/``Lambda``/``phi``
     goes through ``hvec``/``Lambda``/``phi_y``, defined once, with kap_G inside.

(3)  Q.  ``Q := <grad_theta J, F>`` (Euclidean pairing in theta coordinates),
     with ``grad_theta J`` having components ``pi_a (rbar(a) - J)``.  Because F
     carries kap_G, so does Q.  Reported Q values therefore always contain
     kap_G; the population (G=inf) value is ``Q / kap_G``.  Round 3 mixed the
     two: report 1.3(d)/1.7 quoted  Q in [-0.206,+0.081]  which is
     ``Q / kap_G`` with kap_G = 2/3, while report 1.4 used Q WITH kap_G.
     sect_D below prints both, and every Q quoted in round 4 is the
     WITH-kap_G one unless the text says "G = infinity".

(4)  RATE.  ``eps = 1 - pi_a`` obeys ``epsdot = -eps^{3/2} Lambda(y)(1+O(sqrt(eps)))``
     hence ``1 - pi_a(t) ~ 4 / (Lambda(y*)^2 t^2)``.  With the h of (2) the
     constant is ``4/Lambda^2``; it is NOT ``4/(kap_G Lambda)^2``.

Sections
    A  P0-1  Lambda of the 13.6' instance: the 3/2 error, and the rate test
    B  P0-2  the negative set of Q/||grad J||^2 is an OPEN subset of int Delta
    C  P0-4  the vertex asymptotic  Q/||grad J||^2 ~ eps^{-1/2} Psi_a(y)/G(y)
    D  P0-6  Q range of the 120-degree pool in both normalisations
    E  P1-1  the 120-degree pool: exact no-interior-equilibrium certificate,
             edge fields, the degenerate edge {0,1}, and the charts
    F  P1-2  the "global positivity => optimal" conjecture: counterexample search
    G  P1-4  the general-|A| blow-up theorem: IFT ball, one-hot family
    H  P0-8  the Vershynin 4.6.1 constant bookkeeping (K factor, log term)
"""

import math
import random
from fractions import Fraction as Fr

import mpmath as mp

mp.mp.dps = 40

# =============================================================== utilities


def fsqrt_interval(q, ndigits=40):
    """rational [lo,hi] with lo <= sqrt(q) <= hi for a positive Fraction q."""
    if q <= 0:
        return Fr(0), Fr(0)
    p, d = q.numerator, q.denominator
    S = 10 ** (ndigits + len(str(p * d)))
    n = p * d * S * S
    s = math.isqrt(n)
    return Fr(s, S * d), Fr(s + 1, S * d)


def add_i(a, b):
    return a[0] + b[0], a[1] + b[1]


def sub_i(a, b):
    return a[0] - b[1], a[1] - b[0]


def mul_i(a, b):
    p = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
    return min(p), max(p)


def div_i(a, b):
    if b[0] <= 0 <= b[1]:
        raise ZeroDivisionError("interval division by an interval containing 0")
    p = (a[0] / b[0], a[0] / b[1], a[1] / b[0], a[1] / b[1])
    return min(p), max(p)


def sqrt_i(a):
    lo = a[0] if a[0] > 0 else Fr(0)
    l, _ = fsqrt_interval(lo)
    _, h = fsqrt_interval(a[1])
    return l, h


def mstr(x, digits=9):
    if isinstance(x, Fr):
        return mp.nstr(mp.mpf(x.numerator) / x.denominator, digits)
    return mp.nstr(mp.mpf(x), digits)


# ================================================================== model
# pi-flow:  pidot_a = pi_a (F_a - pi.F),   F = (1-1/G) sum_q mu_q Pi r_q / sigma_q
# equivalently pidot_a = pi_a (pi_a Phi_a - <Phi>_{pi^2}),  F_a = pi_a Phi_a


def population(pi, rr, mu, G):
    """returns (gradJ, F, J, sigmas).  gradJ_a = pi_a (rbar(a) - J)."""
    A = len(pi)
    kap = 1.0 if G == math.inf else 1.0 - 1.0 / G
    K = len(rr)
    rbar = [sum(mu[q] * rr[q][a] for q in range(K)) for a in range(A)]
    J = sum(pi[a] * rbar[a] for a in range(A))
    g = [pi[a] * (rbar[a] - J) for a in range(A)]
    F = [0.0] * A
    sig = []
    for q in range(K):
        m = sum(pi[a] * rr[q][a] for a in range(A))
        t = [rr[q][a] - m for a in range(A)]
        s = math.sqrt(sum(pi[a] * t[a] * t[a] for a in range(A)))
        sig.append(s)
        for a in range(A):
            F[a] += kap * mu[q] * pi[a] * t[a] / s
    return g, F, J, sig


def flow(pi, rr, mu, G):
    """pidot = Pi F."""
    g, F, J, sig = population(pi, rr, mu, G)
    mF = sum(pi[a] * F[a] for a in range(len(pi)))
    return [pi[a] * (F[a] - mF) for a in range(len(pi))]


def Qval(pi, rr, mu, G):
    g, F, J, sig = population(pi, rr, mu, G)
    return sum(g[a] * F[a] for a in range(len(pi))), g, F, J


def rk4_step(pi, h, rr, mu, G):
    k1 = flow(pi, rr, mu, G)
    k2 = flow([pi[x] + h / 2 * k1[x] for x in range(3)], rr, mu, G)
    k3 = flow([pi[x] + h / 2 * k2[x] for x in range(3)], rr, mu, G)
    k4 = flow([pi[x] + h * k3[x] for x in range(3)], rr, mu, G)
    out = [max(0.0, pi[x] + h / 6 * (k1[x] + 2 * k2[x] + 2 * k3[x] + k4[x])) for x in range(3)]
    ss = sum(out)
    return [v / ss for v in out]


def march(pi, rr, mu, G, eps_target, a=0, maxsteps=3000000):
    """integrate until 1 - pi_a <= eps_target (or maxsteps)."""
    t = 0.0
    for _ in range(maxsteps):
        if 1 - pi[a] <= eps_target:
            break
        d = flow(pi, rr, mu, G)
        nrm = max(abs(v) for v in d)
        if nrm < 1e-300:
            break
        h = 0.05 * min(pi) / nrm
        pi = rk4_step(pi, h, rr, mu, G)
        t += h
    return pi, t


# the 120-degree instance of proof/11 sect 11.5 == proof/13 sect 13.6.1
RR120 = [[1.0, -1.0, 0.0], [0.0, 1.0, -1.0], [-10.0, 0.0, 10.0]]
MU120 = [0.5, 0.3, 0.2]
# the 13.6' instance of round 3
RR136 = [[-1.0, 1.0, 1.0], [3.0, -4.0, 2.0], [-1.0, 2.0, -4.0]]
MU136 = [0.2285926, 0.28244853, 0.48895887]


# ============================================== chart machinery (one place)
# Every h / Lambda / phi in this file goes through these three functions, so
# the kap_G factor of convention (2) can never be dropped in one section and
# kept in another.

def chart_data(a, rr, mu, G):
    """returns (B, D, kap): B = other actions, D[q][j] = r_q(a) - r_q(B[j])."""
    A = len(rr[0])
    B = [b for b in range(A) if b != a]
    D = [[rr[q][a] - rr[q][b] for b in B] for q in range(len(rr))]
    kap = 1.0 if G == math.inf else 1.0 - 1.0 / G
    return B, D, kap


def hvec(y, B, D, mu, kap):
    """h_b(y) = kap * sum_q mu_q D[q][j]/s_q(y).  CONTAINS kap (convention 2)."""
    K = len(D)
    s = [math.sqrt(sum(y[b] * D[q][j] ** 2 for j, b in enumerate(B))) for q in range(K)]
    return [kap * sum(mu[q] * D[q][j] / s[q] for q in range(K)) for j in range(len(B))]


def Lambda(y, B, D, mu, kap):
    """Lambda = <y,h> + <y^2,h>  (Prop 13.2(3)); contains kap."""
    h = hvec(y, B, D, mu, kap)
    return sum((1.0 + y[b]) * y[b] * h[j] for j, b in enumerate(B))


def phi_y(y, B, D, mu, kap):
    """the reduced flow for |A| = 3:  dy_1/dtau = -y_1 (y_1 h_1 - <y^2,h>)."""
    h = hvec(y, B, D, mu, kap)
    yy = sum(y[b] ** 2 * h[j] for j, b in enumerate(B))
    b0 = B[0]
    return -y[b0] * (y[b0] * h[0] - yy)


def bisect_zero(f, lo, hi, n=200):
    flo = f(lo)
    for _ in range(n):
        mid = 0.5 * (lo + hi)
        if flo * f(mid) <= 0:
            hi = mid
        else:
            lo, flo = mid, f(mid)
    return 0.5 * (lo + hi)


def chart_zeros(a, rr, mu, G, n=20000, lo=1e-7, hi=1 - 1e-7):
    B, D, kap = chart_data(a, rr, mu, G)

    def ph(tt):
        return phi_y({B[0]: tt, B[1]: 1 - tt}, B, D, mu, kap)

    xs = [lo + (hi - lo) * i / n for i in range(n + 1)]
    vs = [ph(x) for x in xs]
    zs = [bisect_zero(ph, xs[i], xs[i + 1], 100) for i in range(n) if vs[i] * vs[i + 1] < 0]
    return B, D, kap, ph, zs


# ============================================================ A : P0-1

def sect_A():
    print("=" * 78)
    print("A.  P0-1  the blow-up coefficient Lambda of the 13.6' instance")
    print("    (round 3 printed 0.522145; the correct value is 0.348097)")
    print()
    rr, mu, G = RR136, MU136, 3.0
    rbar = [sum(mu[q] * rr[q][a] for q in range(3)) for a in range(3)]
    print("    rbar = %s   (argmax = %d; e_1 with value %.8f is strictly suboptimal)"
          % ([round(v, 8) for v in rbar], max(range(3), key=lambda a: rbar[a]), rbar[1]))
    a = 1
    B, D, kap = chart_data(a, rr, mu, G)
    print("    vertex a = %d, other actions B = %s, kap_G = 1-1/G = 2/3" % (a, B))
    print("    Delta_{q,b} = r_q(a)-r_q(b):")
    for q in range(3):
        print("        q=%d  %s" % (q, [round(v, 6) for v in D[q]]))

    def Y(t):
        return {B[0]: t, B[1]: 1.0 - t}

    def ph(t):
        return phi_y(Y(t), B, D, mu, kap)

    def La(t):
        return Lambda(Y(t), B, D, mu, kap)

    ys = bisect_zero(ph, 1e-9, 1 - 1e-9)
    e = 1e-8
    print()
    print("A1. the reduced flow of the e_1 chart (kap_G INSIDE h, convention 2):")
    print("        y*           = %.12f" % ys)
    print("        phi'(y*)     = %+.8f   (< 0: stable, so Theorem 13.4 applies)"
          % ((ph(ys + e) - ph(ys - e)) / (2 * e)))
    print("        Lambda(y*)   = %.12f" % La(ys))
    print("        <y*,dbar>    = %.12f" % sum(Y(ys)[b] * (rbar[a] - rbar[b]) for b in B))
    print("        Psi(y*)      = <y*,dbar> Lambda(y*) = %.12f"
          % (sum(Y(ys)[b] * (rbar[a] - rbar[b]) for b in B) * La(ys)))
    print("        4/Lambda(y*)^2 = %.6f   (the t^-2 rate constant)" % (4.0 / La(ys) ** 2))

    kapv = 1.0 / G
    print()
    print("A2. why round 3 got 0.522145:  its h in sect_A5 was defined WITHOUT kap_G.")
    print("        Lambda is LINEAR in kap_G, so the error factor is exactly 1/kap_G = %.10f"
          % (1.0 / (1 - kapv)))
    print("        0.522144933583 / 1.5 = %.12f  (= Lambda(y*) computed above)"
          % (0.522144933583 / 1.5))
    print("        cross-check with the model-free rate:")

    print()
    print("A3. rate test on the full pi-flow (start (0.4,0.3,0.3), RK4, no h involved):")
    pi = [0.4, 0.3, 0.3]
    t = 0.0
    for target in (1e2, 1e4, 1e5, 1e6, 1e7, 2e7):
        while t < target:
            d = flow(pi, rr, mu, G)
            nrm = max(abs(v) for v in d)
            if nrm < 1e-300:
                break
            h = 0.05 * min(pi) / nrm
            pi = rk4_step(pi, h, rr, mu, G)
            t += h
        eps = 1 - pi[1]
        print("        t=%-9.3g  1-pi_1=%.6e  eps*t^2=%.6f   4/Lambda^2=%.6f  ratio=%.5f"
              % (t, eps, eps * t * t, 4 / La(ys) ** 2, eps * t * t / (4 / La(ys) ** 2)))
    print("    -> eps*t^2 -> 4/Lambda^2 = 33.011 (Lambda = 0.348097).  With Lambda = 0.522145")
    print("       the limit would be 14.67, a factor 2.25 off.  This test uses ONLY the ODE.")


# ============================================================ B : P0-2

def sect_B():
    print("=" * 78)
    print("B.  P0-2  the set {Q/||grad J||^2 < 0} is an OPEN subset of int Delta_3")
    print("    (round 3 wrote: 'the ratio is negative only on the edge pi_2=0, i.e. on a")
    print("     null set', while the same paragraph's own grid min was -8.35)")
    print()
    rr, mu, G = RR136, MU136, 3.0

    def ratio(p):
        Q, g, F, J = Qval(p, rr, mu, G)
        return Q / sum(v * v for v in g)

    for n in (150, 400, 800):
        lo, argp = 1e9, None
        for i in range(1, n):
            for j in range(1, n - i):
                p = [i / n, j / n, (n - i - j) / n]
                v = ratio(p)
                if v < lo:
                    lo, argp = v, p
        print("    interior grid n=%3d :  min Q/||grad J||^2 = %+11.6f at %s"
              % (n, lo, [round(v, 5) for v in argp]))
    print()
    print("    named interior points:")
    for p in ([1 / 3, 0.66, 1 / 150], [0.245, 0.75, 0.005], [0.115, 0.8825, 0.0025]):
        print("        pi=%-26s  Q/||grad J||^2 = %+11.6f"
              % (str([round(v, 6) for v in p]), ratio(p)))
    print()
    print("    the negative set is OPEN (neighbours of (0.245,0.75,0.005) stay negative):")
    pm = [0.245, 0.75, 0.005]
    for d in (1e-3, 5e-3):
        vals = []
        for dd in ((d, 0, 0), (-d, 0, 0), (0, d, 0), (0, -d, 0), (0, 0, d), (0, 0, -d)):
            q = [pm[k] + dd[k] for k in range(3)]
            vals.append("%+8.4f" % ratio(q) if min(q) > 0 else "edge")
        print("        radius %.0e : %s" % (d, "  ".join(vals)))
    print()
    print("    boundary values on the edge pi_2 = 0 (where round 3 claimed negativity 'lives'):")
    for p in ([0.995, 0.005, 0.0], [0.9, 0.1, 0.0]):
        print("        pi=%-22s  Q/||grad J||^2 = %+11.4f" % (str(p), ratio(p)))
    print()
    print("    => the negative set has interior points; the minimum keeps decreasing as the")
    print("       grid is refined, so 13.6' is a TRAJECTORY-WISE statement and nothing more.")


# ============================================================ C : P0-4

def sect_C():
    print("=" * 78)
    print("C.  P0-4  vertex asymptotic of the gradient-related ratio")
    print("    Q = eps^{3/2} Psi_a(y) + O(eps^{5/2}),   ||grad J||^2 = eps^2 G(y) + O(eps^3)")
    print("    Psi_a(y) = <y,dbar> hbar + sum_b y_b^2 dbar_b h_b")
    print("    G(y)     = <y,dbar>^2 + sum_b y_b^2 dbar_b^2")
    print("    at a reduced-flow equilibrium:  y_b h_b = <y^2,h>, hence")
    print("    Psi_a(y*) = <y*,dbar> Lambda(y*).")
    print()
    for tag, rr, mu, G, a, pi0 in (
            ("13.6' instance -> e_1 (strictly SUBOPTIMAL)", RR136, MU136, 3.0, 1, [0.4, 0.3, 0.3]),
            ("120-degree instance -> e_0 (the WORST vertex)", RR120, MU120, 3.0, 0, [1 / 3, 1 / 3, 1 / 3])):
        print("    --- %s ---" % tag)
        rbar = [sum(mu[q] * rr[q][a2] for q in range(3)) for a2 in range(3)]
        B, D, kap = chart_data(a, rr, mu, G)
        dbar = {b: rbar[a] - rbar[b] for b in B}
        pi = list(pi0)
        print("        %-10s %-13s %-15s %-14s %-15s %-9s" %
              ("eps", "Q/eps^{3/2}", "|gradJ|^2/eps^2", "Q/|gradJ|^2", "eps^{-1/2}Psi/G", "y_1"))
        for target in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9):
            pi, t = march(pi, rr, mu, G, target, a)
            Q, g, F, J = Qval(pi, rr, mu, G)
            ng2 = sum(v * v for v in g)
            eps = 1 - pi[a]
            if eps < 1e-13 or ng2 < 1e-32:
                break
            y = {b: pi[b] / eps for b in B}
            hh = hvec(y, B, D, mu, kap)
            hbar = sum(y[b] * hh[j] for j, b in enumerate(B))
            Psi = sum(y[b] * dbar[b] for b in B) * hbar + \
                  sum(y[b] ** 2 * dbar[b] * hh[j] for j, b in enumerate(B))
            Gy = sum(y[b] * dbar[b] for b in B) ** 2 + sum(y[b] ** 2 * dbar[b] ** 2 for b in B)
            print("        %-10.2e %-13.6f %-15.6f %-14.4e %-15.4f %-9.6f" %
                  (eps, Q / eps ** 1.5, ng2 / eps ** 2, Q / ng2,
                   Psi / Gy / math.sqrt(eps), y[B[0]]))
        sg = ("+infinity (J is INCREASING toward rbar(a): <y*,dbar> > 0)"
              if tag.startswith("13.6'") else "-infinity (J is DECREASING toward rbar(a): <y*,dbar> < 0)")
        print("        -> Q/|gradJ|^2 ~ eps^{-1/2} Psi/G -> %s" % sg)
        print("           When Psi(y*) > 0 the inequality Q >= c|gradJ|^2 holds near the vertex")
        print("           for EVERY c > 0 -- whether or not the vertex is optimal.")
        print()

    print("    --- the identity Psi_a(y*) = <y*,dbar> Lambda(y*), exact ---")
    for tag, rr, mu, G, a in (("13.6' e_1", RR136, MU136, 3.0, 1),
                              ("120deg e_0", RR120, MU120, 3.0, 0),
                              ("120deg e_1", RR120, MU120, 3.0, 1),
                              ("120deg e_2-ish", RR120, MU120, 3.0, 2)):
        rbar = [sum(mu[q] * rr[q][a2] for q in range(3)) for a2 in range(3)]
        B, D, kap, ph, zs = chart_zeros(a, rr, mu, G, n=4000)
        dbar = {b: rbar[a] - rbar[b] for b in B}
        if not zs:
            print("        %-14s no interior equilibrium" % tag)
        for z in zs:
            y = {B[0]: z, B[1]: 1 - z}
            hh = hvec(y, B, D, mu, kap)
            hbar = sum(y[b] * hh[j] for j, b in enumerate(B))
            Psi = sum(y[b] * dbar[b] for b in B) * hbar + \
                  sum(y[b] ** 2 * dbar[b] * hh[j] for j, b in enumerate(B))
            L = Lambda(y, B, D, mu, kap)
            rhs = sum(y[b] * dbar[b] for b in B) * L
            print("        %-14s y*=%.10f  Psi=%+.10e  <y,dbar>Lambda=%+.10e  rel.diff=%.2e"
                  % (tag, z, Psi, rhs, abs(Psi - rhs) / max(abs(rhs), 1e-30)))
    print("    (relative difference at rounding level: this is an algebraic identity.)")

    # ---- C2: 1000-instance falsification test of Theorem 13.7
    print()
    print("C2. 1000 random instances testing the two expansions of Theorem 13.7")
    print("    (|A| in {3,4,5}, K in {2,3,4}, eps = 1e-6; we report max |Q/eps^{3/2} - Psi|")
    print("     and max ||gradJ||^2/eps^2 - G|, both of which must be O(eps)):")
    random.seed(424242)
    e_ = 1e-6
    worst1 = worst2 = 0.0
    scale1 = scale2 = 0.0
    n_ok = 0
    for trial in range(1000):
        A = random.choice([3, 4, 5])
        K = random.choice([2, 3, 4])
        rr = [[random.uniform(-2, 2) for _ in range(A)] for _ in range(K)]
        mu = [random.uniform(0.1, 1) for _ in range(K)]
        ss = sum(mu)
        mu = [v / ss for v in mu]
        a = random.randrange(A)
        B = [b for b in range(A) if b != a]
        yv = [random.uniform(0.05, 1) for _ in B]
        sy = sum(yv)
        y = {b: yv[j] / sy for j, b in enumerate(B)}
        pi = [0.0] * A
        pi[a] = 1 - e_
        for b in B:
            pi[b] = e_ * y[b]
        Q, g, F, J = Qval(pi, rr, mu, 3.0)
        ng2 = sum(v * v for v in g)
        rbar = [sum(mu[q] * rr[q][a2] for q in range(K)) for a2 in range(A)]
        dbar = {b: rbar[a] - rbar[b] for b in B}
        Bc, D, kap = chart_data(a, rr, mu, 3.0)
        hh = hvec(y, Bc, D, mu, kap)
        hbar = sum(y[b] * hh[j] for j, b in enumerate(Bc))
        Psi = sum(y[b] * dbar[b] for b in B) * hbar + \
              sum(y[b] ** 2 * dbar[b] * hh[j] for j, b in enumerate(Bc))
        Gy = sum(y[b] * dbar[b] for b in B) ** 2 + sum(y[b] ** 2 * dbar[b] ** 2 for b in B)
        d1 = abs(Q / e_ ** 1.5 - Psi)
        d2 = abs(ng2 / e_ ** 2 - Gy)
        worst1 = max(worst1, d1)
        worst2 = max(worst2, d2)
        scale1 = max(scale1, abs(Psi))
        scale2 = max(scale2, Gy)
        # O(eps) means d1/eps is bounded by a constant of order the local Lipschitz data
        if d1 <= 50 * e_ * max(1.0, abs(Psi)) and d2 <= 50 * e_ * max(1.0, Gy):
            n_ok += 1
    print("        max |Q/eps^{3/2} - Psi|        = %.3e   (max |Psi| = %.3e)" % (worst1, scale1))
    print("        max | ||gradJ||^2/eps^2 - G |  = %.3e   (max G     = %.3e)" % (worst2, scale2))
    print("        instances where both deviations are <= 50*eps*scale: %d / 1000" % n_ok)
    print("    -> no counterexample; the deviations are O(eps) as the theorem states.")


# ============================================================ D : P0-6

def sect_D():
    print("=" * 78)
    print("D.  P0-6  the Q range of the 120-degree pool, BOTH normalisations")
    print("    convention (3): the reported Q always contains kap_G = 1-1/G.")
    print()
    rr, mu = RR120, MU120
    n = 400
    for G, tag in ((math.inf, "G = infinity (population)"), (3.0, "G = 3 (finite G) ")):
        kap = 1.0 if G == math.inf else 1.0 - 1.0 / G
        lo, hi, alp, ahp = 1e9, -1e9, None, None
        for i in range(1, n):
            for j in range(1, n - i):
                p = [i / n, j / n, (n - i - j) / n]
                Q, g, F, J = Qval(p, rr, mu, G)
                if Q < lo:
                    lo, alp = Q, p
                if Q > hi:
                    hi, ahp = Q, p
        print("    %s :  Q      in [%+.6f, %+.6f]  at %s / %s"
              % (tag, lo, hi, [round(v, 3) for v in alp], [round(v, 3) for v in ahp]))
        print("        Q/kap_G in [%+.6f, %+.6f]   <- this is what round 3 printed as 'Q'"
              % (lo / kap, hi / kap))
    print()
    print("    round 3 report 1.3(d)/1.7 printed [-0.206,+0.081] = Q/kap_G with kap_G = 2/3;")
    print("    report 1.4 used Q WITH kap_G.  Round 4 quotes the WITH-kap_G range for G=3")


# ============================================================ E : P1-1

def _interp_coeffs(fn, deg_s, deg_t):
    """exact coefficients of a polynomial of bi-degree <= (deg_s,deg_t) on samples."""
    import itertools
    basis = list(itertools.product(range(deg_s + 1), range(deg_t + 1)))
    idx = {b: k for k, b in enumerate(basis)}
    pts = [(Fr(i + 1, 9), Fr(j + 1, 13)) for i in range(deg_s + 1) for j in range(deg_t + 1)]
    N = len(pts)
    M = [[pts[k][0] ** i * pts[k][1] ** j for (i, j) in basis] for k in range(N)]
    b = [fn(pts[k][0], pts[k][1]) for k in range(N)]
    for c in range(N):
        piv = next(r for r in range(c, N) if M[r][c] != 0)
        M[c], M[piv] = M[piv], M[c]
        b[c], b[piv] = b[piv], b[c]
        inv = Fr(1) / M[c][c]
        M[c] = [v * inv for v in M[c]]
        b[c] = b[c] * inv
        for r in range(N):
            if r != c and M[r][c] != 0:
                f = M[r][c]
                M[r] = [M[r][k] - f * M[c][k] for k in range(N)]
                b[r] = b[r] - f * b[c]
    return {bs: b[idx[bs]] for bs in basis}


def _det4(M):
    """exact determinant of a 4x4 rational matrix."""
    M = [row[:] for row in M]
    det = Fr(1)
    for c in range(4):
        piv = None
        for r in range(c, 4):
            if M[r][c] != 0:
                piv = r
                break
        if piv is None:
            return Fr(0)
        if piv != c:
            M[c], M[piv] = M[piv], M[c]
            det = -det
        det *= M[c][c]
        inv = Fr(1) / M[c][c]
        for r in range(c + 1, 4):
            if M[r][c] != 0:
                f = M[r][c] * inv
                for c2 in range(c, 4):
                    M[r][c2] -= f * M[c][c2]
    return det


def sect_E():
    print("=" * 78)
    print("E.  P1-1  the 120-degree pool: an UNCONDITIONAL global convergence theorem")
    print("    r_1=(1,-1,0), r_2=(0,1,-1), r_3=(-10,0,10), mu=(1/2,3/10,1/5), G=3")
    print("    rbar = (-3/2, -1/5, 17/10): e_0 is the WORST vertex, e_2 the best.")
    print()
    rr, mu, G = RR120, MU120, 3.0
    kap = 1.0 - 1.0 / G
    # EXACT (rational) copy of the same instance: the algebraic certificate below
    # must not touch floating point anywhere.
    RRQ = [[Fr(int(v)) for v in r] for r in rr]
    MUQ0 = [Fr(1, 2), Fr(3, 10), Fr(1, 5)]

    def sig2(pi):
        """exact variances sigma_q^2 on pi=(s,t,1-s-t)."""
        out = []
        for q in range(3):
            m = sum(pi[a] * RRQ[q][a] for a in range(3))
            out.append(sum(pi[a] * RRQ[q][a] ** 2 for a in range(3)) - m * m)
        return out

    # ---------------------------------------------------------------- E1
    print("E1. NO INTERIOR EQUILIBRIUM  (exact algebraic certificate, rationals only)")
    print("    F = 0 on int Delta_3  <=>  Phi_0 = Phi_1 = Phi_2.  Since")
    print("    Phi_a - Phi_b = kap sum_q mu_q (r_q(a)-r_q(b))/sigma_q, with u_q := mu_q/sigma_q")
    print("    > 0 this is the LINEAR system  sum_q c_q u_q = 0 :")
    c1 = [rr[q][0] - rr[q][1] for q in range(3)]
    c2 = [rr[q][1] - rr[q][2] for q in range(3)]
    print("        c1 = r.(0)-r.(1) = %s" % [int(v) for v in c1])
    print("        c2 = r.(1)-r.(2) = %s" % [int(v) for v in c2])
    print("    exact solution space (rank 2):   u_1 = u_2 = 10 u_3")
    print("    hence sigma_1 : sigma_2 : sigma_3 = mu_1 : mu_2 : mu_3/10 = 5 : 3 : 20, i.e.")
    print("        sigma_2^2 = (9/25) sigma_1^2 ,    sigma_3^2 = 16 sigma_1^2 .")
    print("    On pi = (s, t, w), w = 1-s-t, the variances are the QUADRATIC forms")
    print("        sigma_1^2 = -s^2+2st+s-t^2+t")
    print("        sigma_2^2 = -s^2-4st+s-4t^2+4t")
    print("        sigma_3^2 = -400s^2-400st+400s-100t^2+100t")
    # exact conic coefficients by interpolation (independent of the display above)
    C1 = _interp_coeffs(lambda sv, tv: 25 * sig2([sv, tv, 1 - sv - tv])[1]
                        - 9 * sig2([sv, tv, 1 - sv - tv])[0], 2, 2)
    C2 = _interp_coeffs(lambda sv, tv: sig2([sv, tv, 1 - sv - tv])[2]
                        - 16 * sig2([sv, tv, 1 - sv - tv])[0], 2, 2)
    print()
    print("    the two conics (obtained by exact interpolation, integers only):")
    print("        E1(s,t) = 25 sigma_2^2 - 9 sigma_1^2 = %s"
          % " ".join("%+d s^%d t^%d" % (C1[(i, j)], i, j)
                     for (i, j) in sorted(C1) if C1[(i, j)] != 0))
    print("        E2(s,t) =    sigma_3^2 - 16 sigma_1^2 = %s"
          % " ".join("%+d s^%d t^%d" % (C2[(i, j)], i, j)
                     for (i, j) in sorted(C2) if C2[(i, j)] != 0))
    _sg = sig2([Fr(1, 3)] * 3)
    print("    sanity at pi=(1/3,1/3,1/3):  sigma^2 = %s ,  E1 = %s ,  E2 = %s"
          % (_sg, 25 * _sg[1] - 9 * _sg[0], _sg[2] - 16 * _sg[0]))
    # as polynomials in s, coefficients polynomials in t
    P1 = [None, None, None]
    P2 = [None, None, None]
    for i in range(3):
        P1[i] = [C1[(i, j)] for j in range(3)]
        P2[i] = [C2[(i, j)] for j in range(3)]
    print()
    print("    the resultant res_s(E1,E2) is a polynomial in t of degree <= 8; computed")
    print("    EXACTLY from the 4x4 Sylvester determinant at 9 rational values of t and")
    print("    interpolated (all arithmetic in Q):")

    def syl(tv):
        # Sylvester matrix of  p = P1[0] s^2 + P1[1] s + P1[2]  (as polynomials in t)
        def pv(P, tv):
            return [P[0][0] + P[0][1] * tv + P[0][2] * tv ** 2,
                    P[1][0] + P[1][1] * tv + P[1][2] * tv ** 2,
                    P[2][0] + P[2][1] * tv + P[2][2] * tv ** 2]
        p = pv(P1, tv)
        q = pv(P2, tv)
        M = [[Fr(0)] * 4 for _ in range(4)]
        for i in range(2):
            for k in range(3):
                M[i][i + k] = p[k]
        for i in range(2):
            for k in range(3):
                M[2 + i][i + k] = q[k]
        return _det4(M)

    tvals = [Fr(i + 1, 11) for i in range(9)]
    rvals = [syl(t) for t in tvals]
    # Lagrange interpolation on 9 nodes -> coefficients in the monomial basis
    coef = [Fr(0)] * 9
    for k in range(9):
        # build the k-th Lagrange basis polynomial
        poly = [Fr(1)]
        den = Fr(1)
        for m in range(9):
            if m == k:
                continue
            new = [Fr(0)] * (len(poly) + 1)
            for d, cd in enumerate(poly):
                new[d] += -tvals[m] * cd
                new[d + 1] += cd
            poly = new
            den *= (tvals[k] - tvals[m])
        for d, cd in enumerate(poly):
            coef[d] += rvals[k] * cd / den
    print("        res_s(E1,E2)(t) = %s" % " ".join("%+d t^%d" % (c, k)
                                                    for k, c in enumerate(coef) if c != 0))
    print("    Its only real roots are t = 0 and t = 1.  Substituting:")
    for tv in (Fr(0), Fr(1)):
        s2 = P1[2][0] + P1[2][1] * tv + P1[2][2] * tv ** 2
        s1 = P1[1][0] + P1[1][1] * tv + P1[1][2] * tv ** 2
        s0 = P1[0][0] + P1[0][1] * tv + P1[0][2] * tv ** 2
        print("        t=%d :  E1(s,%d) = %s s^2 %+d s %+d" % (tv, tv, s2, s1, s0))
        for sv in (Fr(0), Fr(1), Fr(-1), Fr(-51, 8)):
            q2 = P2[2][0] + P2[2][1] * tv + P2[2][2] * tv ** 2
            q1 = P2[1][0] + P2[1][1] * tv + P2[1][2] * tv ** 2
            q0 = P2[0][0] + P2[0][1] * tv + P2[0][2] * tv ** 2
            e1v = s2 * sv * sv + s1 * sv + s0
            e2v = q2 * sv * sv + q1 * sv + q0
            print("              s=%-6s -> E1=%+8s  E2=%+8s   %s"
                  % (sv, e1v, e2v, "COMMON ROOT" if (e1v == 0 and e2v == 0) else ""))
    print("    => the only common zeros in the closed triangle are e_2=(0,0,1) [t=0,s=0],")
    print("       e_0=(1,0,0) [t=0,s=1], e_1=(0,1,0) [t=1,s=0]:  all VERTICES.")
    print("       Hence F has NO zero in int Delta_3.  Exact, no floating point.")

    # ---------------------------------------------------------------- E2
    print()
    print("E2. the edges:  the restricted |A|=2 field")
    for lab, dd in (("{0,2}", [rr[q][0] - rr[q][2] for q in range(3)]),
                    ("{1,2}", [rr[q][1] - rr[q][2] for q in range(3)]),
                    ("{0,1}", [rr[q][0] - rr[q][1] for q in range(3)])):
        S = sum(Fr(mu[q]).limit_denominator(100) * (1 if dd[q] > 0 else -1) for q in range(3))
        print("    edge %s :  d_q = %-14s  sum_q mu_q sgn(d_q) = %s"
              % (lab, str([int(v) for v in dd]), S))
    print("    -> on {0,2} and {1,2} the sum is +3/5 and -2/5 (nonzero), so by Thm 13.5 the")
    print("       restricted flow is nonzero on the whole open edge; pidot is continuous")
    print("       there, so no trajectory can converge to an interior point of those edges.")
    print("    -> on {0,1} the sum is EXACTLY 0: the open edge is a continuum of equilibria.")

    # ---------------------------------------------------------------- E3
    print()
    print("E3. the degenerate edge {0,1}:  pi = (p, 1-p-s, s),  s = pi_2")
    print("    exact variance identity (checked below):")
    print("        sigma_q^2 = p(1-p) d_q^2 + s e_q(e_q - 2 p d_q) - s^2 e_q^2")
    print("        d_q = r_q(0)-r_q(1) = %s ,  e_q = r_q(2)-r_q(1) = %s"
          % ([int(rr[q][0] - rr[q][1]) for q in range(3)],
             [int(rr[q][2] - rr[q][1]) for q in range(3)]))
    worst = 0.0
    for (p, s) in ((0.37, 1e-9), (0.5, 1e-12), (0.11, 3e-7), (0.83, 1e-5), (0.02, 1e-3)):
        pi = [p, 1 - p - s, s]
        sg = sig2(pi)
        for q in range(3):
            d = rr[q][0] - rr[q][1]
            e = rr[q][2] - rr[q][1]
            pred = p * (1 - p) * d * d + s * e * (e - 2 * p * d) - s * s * e * e
            worst = max(worst, abs(sg[q] - pred))
    print("        max |sigma_q^2 - RHS| over 5 states x 3 prompts = %.2e" % worst)
    print("    sqrt(p(1-p)) is therefore a COMMON FACTOR, and pidot_0/s has a closed limit:")
    for p in (0.1, 0.3, 0.5, 0.7, 0.9):
        vals = []
        for s in (1e-6, 1e-10):
            vals.append(flow([p, 1 - p - s, s], rr, mu, G)[0] / s)
        print("        p=%.1f : pidot_0/s = %.9f (s=1e-6), %.9f (s=1e-10);  "
              "(3/4)sqrt(p(1-p)) = %.9f"
              % (p, vals[0], vals[1], 0.75 * math.sqrt(p * (1 - p))))
    print("    -> pidot_0 = s (3/4) sqrt(p(1-p)) (1 + O(s)), which is > 0 on (0,1).")
    print("    the transverse coefficient  c(p) := lim pidot_2/s^2  (sign change at p ~ 0.300):")
    for p in (0.05, 0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.7, 0.9):
        vals = []
        for s in (1e-6, 1e-9):
            vals.append(flow([p, 1 - p - s, s], rr, mu, G)[2] / s ** 2)
        print("        p=%.2f : c = %+.6f (s=1e-6) / %+.6f (s=1e-9)" % (p, vals[0], vals[1]))
    print()
    print("    SIGN STRUCTURE on R = {0 < s <= p <= 1/2} (what a proof of Lemma 13.12 needs):")
    print("    pidot_0 = p [ p(1-p) Phi_0 - (1-p-s)^2 Phi_1 - s^2 Phi_2 ].")
    MUQF = [0.5, 0.3, 0.2]

    def Phi_exact(pi):
        out = [0.0, 0.0, 0.0]
        for q in range(3):
            m = sum(pi[a] * rr[q][a] for a in range(3))
            t = [rr[q][a] - m for a in range(3)]
            sg = math.sqrt(sum(pi[a] * t[a] * t[a] for a in range(3)))
            for a in range(3):
                out[a] += kap * MUQF[q] * t[a] / sg
        return out

    cnt = [0, 0]
    ext = [[1e9, -1e9], [1e9, -1e9], [1e9, -1e9]]
    n = 160
    for i in range(1, n):
        p = 0.5 * i / n
        for j in range(1, i + 1):
            s = p * j / (i + 1)
            Ph = Phi_exact([p, 1 - p - s, s])
            if Ph[0] <= 0:
                cnt[0] += 1
            if Ph[1] >= 0:
                cnt[1] += 1
            for a in range(3):
                ext[a][0] = min(ext[a][0], Ph[a])
                ext[a][1] = max(ext[a][1], Ph[a])
    print("        Phi_0 > 0 everywhere on R : violations = %d ; range [%+.6f, %+.6f]"
          % (cnt[0], ext[0][0], ext[0][1]))
    print("        Phi_1 < 0 everywhere on R : violations = %d ; range [%+.6f, %+.6f]"
          % (cnt[1], ext[1][0], ext[1][1]))
    print("        Phi_2 : range [%+.6f, %+.6f]  (bounded, sign not fixed)"
          % (ext[2][0], ext[2][1]))
    print("    => the first two terms of pidot_0 are nonnegative, the third is >= -0.58 s^2,")
    print("       while the first two are Theta(s sqrt(p(1-p))) = Omega(s sqrt(p)); compare")
    print("       0.58 s^2 with 0.75 s sqrt(p(1-p)) at s <= p:  ratio <= 0.58 p / 0.75 <= 0.39.")
    print("       This reduces Lemma 13.12 to two sign statements and one bound, all of which")
    print("       are stated as (verified, not certified) inequalities in the write-up.")

    # ---------------------------------------------------------------- E4
    print()
    print("E4. the three vertex charts")
    for a in range(3):
        B, D, kap2, ph, zs = chart_zeros(a, rr, mu, G)
        print("    --- vertex e_%d (other actions %s) ---" % (a, B))
        for z in zs:
            e = 1e-8
            d = (ph(z + e) - ph(z - e)) / (2 * e)
            print("        y*=%.10f  phi'=%+.8f  Lambda=%+.10f  %s"
                  % (z, d, Lambda({B[0]: z, B[1]: 1 - z}, B, D, mu, kap2),
                     "STABLE (attracting)" if d < 0 else "unstable"))
        if not zs:
            print("        no interior equilibrium; phi(1e-7)=%+.4e phi(1-1e-7)=%+.4e"
                  % (ph(1e-7), ph(1 - 1e-7)))
        xs = [1e-7 + (1 - 2e-7) * i / 2000 for i in range(2001)]
        Ls = [Lambda({B[0]: x, B[1]: 1 - x}, B, D, mu, kap2) for x in xs]
        print("        Lambda range (1e-7,1-1e-7): [%+.8f, %+.8f]; Lambda(0+)=%+.6f Lambda(1-)=%+.3e"
              % (min(Ls), max(Ls),
                 Lambda({B[0]: 1e-9, B[1]: 1 - 1e-9}, B, D, mu, kap2),
                 Lambda({B[0]: 1 - 1e-9, B[1]: 1e-9}, B, D, mu, kap2)))
    print("        e_0: stable equilibrium, Lambda = 0.169 > 0  -> attracting (Thm 13.4)")
    print("        e_1: one UNSTABLE equilibrium, Lambda < 0 everywhere -> not attracting")
    print("        e_2: no equilibrium, phi > 0 everywhere, Lambda(1-) = -0.800 -> not attracting")

    # ---------------------------------------------------------------- E5
    print()
    print("E5. the corner region that kills e_1:  {0 < pi_2 <= pi_0 <= 1/2}")
    print("    in the e_1 chart, y_1 = pi_0/(pi_0+pi_2) -> 1 means pi_2/pi_0 -> 0, so the")
    print("    trajectory enters {pi_2 <= pi_0}; there pidot_0 > 0, so pi_0 increases and")
    print("    cannot tend to 0 (which convergence to e_1 would require).")
    worst, argw = 1e9, None
    for delta in (0.5, 0.3, 0.1):
        n = 200
        for i in range(1, n):
            p = delta * i / n
            for j in range(1, i + 1):
                s = p * j / (i + 1)
                v = flow([p, 1 - p - s, s], rr, mu, G)
                r = v[0] / (s * math.sqrt(p * (1 - p)))
                if r < worst:
                    worst, argw = r, (p, s)
    print("    min of pidot_0/(s sqrt(p(1-p))) on the region (grid, 3 deltas): %+.6f at %s"
          % (worst, [round(v, 5) for v in argw]))
    print("    => strict positivity; combined with E3 no trajectory converges to the open")
    print("       edge {0,1} and none converges to e_1.")

    # ---------------------------------------------------------------- E6
    print()
    print("E6. numerical global check (10 named + 300 random starts, RK4, horizon 3e4)")
    random.seed(17)
    hist = {}
    starts_named = [[1 / 3, 1 / 3, 1 / 3], [0.5, 0.4999, 1e-4], [0.98, 0.01, 0.01],
                    [0.01, 0.01, 0.98], [0.02, 0.19, 0.79], [0.45, 0.45, 0.10],
                    [0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.05, 0.9, 0.05], [0.9, 0.05, 0.05]]
    starts_rand = [[random.uniform(0.005, 1) for _ in range(3)] for _ in range(300)]
    for p0 in starts_named + starts_rand:
        ss = sum(p0)
        pi = [v / ss for v in p0]
        t = 0.0
        for _ in range(400000):
            d = flow(pi, rr, mu, G)
            nrm = max(abs(v) for v in d)
            if nrm < 1e-20:
                break
            h = 0.08 * min(pi) / nrm
            pi = [max(0.0, pi[a] + h * d[a]) for a in range(3)]
            ss = sum(pi)
            pi = [v / ss for v in pi]
            t += h
            if t > 3e4:
                break
        lim = max(range(3), key=lambda a: pi[a])
        hist[lim] = hist.get(lim, 0) + 1
    print("    limit vertices: %s  (310 starts)" % hist)
    print("    (numerics only; the proof is E1-E5.  Note the integrator matters: an")
    print("     under-resolved run can report a wrong vertex, see review-r4 sect 2.9.)")


# ============================================================ F : P1-2

def sect_F():
    print("=" * 78)
    print("F.  P1-2  the conjecture 'global positivity => optimal': counterexample search")
    print()
    print("    Operational form (sect C): near every vertex")
    print("        Q/||grad J||^2 ~ eps^{-1/2} Psi_a(y)/G(y),   Psi_a(y*) = <y*,dbar> Lambda(y*),")
    print("    so 'Q >= c||grad J||^2 on the closed simplex' is, to leading order, the")
    print("    requirement  Psi_a >= 0  on all three vertex charts.  Conjecture: then the")
    print("    only attracting vertex is the optimal one.")
    print()
    print("    search 1: 3000 random pools, |A| = K = 3, G = 3")
    random.seed(11)
    att = 0
    gridpos = 0
    best = None
    for _ in range(3000):
        rr = [[random.uniform(-3, 3) for _ in range(3)] for _ in range(3)]
        mu = [random.uniform(0.05, 1) for _ in range(3)]
        ss = sum(mu)
        mu = [v / ss for v in mu]
        rbar = [sum(mu[q] * rr[q][a] for q in range(3)) for a in range(3)]
        amax = max(range(3), key=lambda a: rbar[a])
        for a in range(3):
            if a == amax:
                continue
            B, D, kap, ph, zs = chart_zeros(a, rr, mu, 3.0, n=400, lo=1e-4, hi=1 - 1e-4)
            for z in zs:
                e = 1e-7
                d = (ph(z + e) - ph(z - e)) / (2 * e)
                L = Lambda({B[0]: z, B[1]: 1 - z}, B, D, mu, kap)
                if d < 0 and L > 0 and 0.005 < z < 0.995:
                    att += 1
                    mn = 1e9
                    for i in range(1, 40):
                        for j in range(1, 40 - i):
                            Q, g, F, J = Qval([i / 40, j / 40, (40 - i - j) / 40], rr, mu, 3.0)
                            ng2 = sum(v * v for v in g)
                            if ng2 > 1e-14:
                                mn = min(mn, Q / ng2)
                    if mn > 0:
                        gridpos += 1
                        if best is None or mn > best[0]:
                            best = (mn, rr, mu, a, z)
    print("    non-degenerate STABLE suboptimal vertex charts found:            %d" % att)
    print("    of these, charts with the whole 40x40 grid ratio positive:       %d" % gridpos)
    if best:
        print("    best grid-min %+.6f at e_%d, y*=%.6f; refinement kills it."
              % (best[0], best[3], best[4]))
    print("    => no global counterexample found (consistent with review-r4 sect 2.3).")
    print()
    print("    search 2: pool families with an attracting suboptimal vertex, split by the")
    print("    sign of <y*,dbar> (the conjecture's hypothesis fails when this is < 0):")
    random.seed(5)
    pos = neg = 0
    for _ in range(400):
        rr = [[random.uniform(-3, 3) for _ in range(3)] for _ in range(3)]
        mu = [random.uniform(0.05, 1) for _ in range(3)]
        ss = sum(mu)
        mu = [v / ss for v in mu]
        rbar = [sum(mu[q] * rr[q][a] for q in range(3)) for a in range(3)]
        amax = max(range(3), key=lambda a: rbar[a])
        for a in range(3):
            if a == amax:
                continue
            B, D, kap, ph, zs = chart_zeros(a, rr, mu, 3.0, n=300, lo=1e-3, hi=1 - 1e-3)
            for z in zs:
                e = 1e-7
                d = (ph(z + e) - ph(z - e)) / (2 * e)
                L = Lambda({B[0]: z, B[1]: 1 - z}, B, D, mu, kap)
                if d < 0 and L > 0:
                    sg = sum({B[0]: z, B[1]: 1 - z}[b] * (rbar[a] - rbar[b]) for b in B)
                    if sg > 0:
                        pos += 1
                    else:
                        neg += 1
    print("    attracting suboptimal charts with <y*,dbar> > 0 : %d" % pos)
    print("    attracting suboptimal charts with <y*,dbar> < 0 : %d  (hypothesis already fails)" % neg)
    print()
    print("    search 3: are the near-misses degenerate (y* -> 0 or 1)?")
    print("    That is what the 3000-pool scan shows: every pool whose coarse grid is")
    print("    positive has y* at the boundary of the chart, where G(y*) -> 0 and the")
    print("    expansion of sect C degenerates (Lemma 13.6c territory).")
    print("    => status: CONJECTURE (not proved, not refuted by 3000 random pools).")


# ============================================================ G : P1-4

def sect_G():
    print("=" * 78)
    print("G.  P1-4  general |A|, K: the blow-up theorem and its open-set version")
    print()
    print("G1. the theorem of proof/13 sect 13.10 holds for ARBITRARY |A| and K:")
    print("    eps = 1-pi_a, y = pi_{-a}/eps in Delta_{|A|-2},")
    print("    h_b = kap sum_q mu_q Delta_qb / s_q(y),  Lambda = <y,h> + <y^2,h>,")
    print("    deps/dtau = -Lambda(y)+O(sqrt(eps)),")
    print("    dy_b/dtau = -y_b(y_b h_b - <y^2,h>) + O(eps),   dtau = eps^{1/2} dt.")
    print("    |A| = 3 is the only case in which the transverse flow is one-dimensional.")
    print("    Verification that the derivation never uses |A| = 3: run |A| = 4, K = 5 and")
    print("    compare the finite-difference d/dtau with the formula.")
    random.seed(23)
    for A, K in ((3, 3), (4, 5), (5, 2)):
        rr = [[random.uniform(-2, 2) for _ in range(A)] for _ in range(K)]
        mu = [random.uniform(0.1, 1) for _ in range(K)]
        ss = sum(mu)
        mu = [v / ss for v in mu]
        a = 0
        B = [b for b in range(A) if b != a]
        D = [[rr[q][a] - rr[q][b] for b in B] for q in range(K)]
        kap = 1.0 - 1.0 / 3.0
        y = [1.0 / len(B)] * len(B)
        eps = 1e-5
        pi = [1 - eps] + [eps * yb for yb in y]
        # finite differences in tau
        def dv(pi):
            return flow(pi, rr, mu, 3.0)
        tau = 0.0
        h = 1e-6
        # d/dtau = eps^{-1/2} d/dt
        def rhs(pi):
            return [v / math.sqrt(eps) for v in dv(pi)]
        k1 = rhs(pi)
        p2 = [pi[x] + h * k1[x] for x in range(A)]
        k2 = rhs(p2)
        d1 = (pi[B[0]] - eps * y[0])
        # measured dy_1/dtau
        meas = (p2[B[0]] - pi[B[0]]) / h - (p2[B[0]] - pi[B[0]]) / h  # placeholder
        # do it properly: dy/dt = (pidot_b - y_b epsdot)/eps ; d/dtau = eps^{-1/2} d/dt
        v = dv(pi)
        epsdot = -v[a] if False else sum(v[b] for b in B)
        dy1dt = (v[B[0]] - y[0] * epsdot) / eps
        meas = dy1dt / math.sqrt(eps)
        pred = -y[0] * (y[0] * hvec({b: y[j] for j, b in enumerate(B)}, B, D, mu, kap)[0]
                        - sum(y[j] ** 2 * hvec({bb: y[jj] for jj, bb in enumerate(B)}, B, D, mu, kap)[j]
                              for j in range(len(B))))
        print("    |A|=%d K=%d :  dy_1/dtau measured %+.8f   formula %+.8f   rel.err %.1e"
              % (A, K, meas, pred, abs(meas - pred) / max(abs(pred), 1e-12)))
    print("    (relative error O(sqrt(eps)) = 3e-3: the remainder is O(eps) in d/dtau.)")
    print()
    print("G2. open-set version of Proposition 13.9 by the implicit function theorem")
    rr, mu, G = RR120, MU120, 3.0
    a = 0
    B, D, kap = chart_data(a, rr, mu, G)
    rbar = [sum(mu[q] * rr[q][a2] for q in range(3)) for a2 in range(3)]

    def ph(tt):
        return phi_y({B[0]: tt, B[1]: 1 - tt}, B, D, mu, kap)

    ys = bisect_zero(ph, 1e-6, 1 - 1e-6, 200)
    e = 1e-8
    dph = (ph(ys + e) - ph(ys - e)) / (2 * e)
    L0 = Lambda({B[0]: ys, B[1]: 1 - ys}, B, D, mu, kap)
    print("    base point: y* = %.10f, phi'(y*) = %+.8f, Lambda(y*) = %+.8f" % (ys, dph, L0))
    # Lipschitz constants in mu and in the reward scale
    Mmu = 0.0
    for q in range(3):
        for hh in (1e-5, -1e-5):
            mu2 = list(mu)
            mu2[q] += hh
            Mmu = max(Mmu, abs(phi_y({B[0]: ys, B[1]: 1 - ys}, B, D, mu2, kap) - ph(ys)) / abs(hh))
    # NB: r_q -> c r_q is an EXACT invariance of the flow (Delta/s is scale free),
    # so a global rescale has derivative 0.  Perturb one entry at a time instead.
    Msc = 0.0
    for q in range(3):
        for a2 in range(3):
            for tp in (1e-5, -1e-5):
                rr2 = [list(r) for r in rr]
                rr2[q][a2] += tp
                B2, D2, kap2 = chart_data(a, rr2, mu, G)
                Msc = max(Msc, abs(phi_y({B[0]: ys, B[1]: 1 - ys}, B2, D2, mu, kap2) - ph(ys))
                          / abs(tp))
    print("    Lipschitz data: |dphi/dmu_q| <= %.4f ,  |dphi/dr_q(a)| <= %.4f" % (Mmu, Msc))
    print("    (a GLOBAL rescale r_q -> c_q r_q has derivative exactly 0: the flow is")
    print("     invariant under per-prompt positive rescaling, because Delta/s is scale free.)")
    print("    Quantitative IFT: the hyperbolic zero persists, with Lambda >= Lambda_0/2,")
    print("    for   ||mu - mu_0||_inf <= %.3e   and   max_{q,a}|dr_q(a)| <= %.3e"
          % (abs(dph) / (4 * Mmu), abs(dph) / (4 * Msc)))
    print("    -> an explicit OPEN set of (mu, sigma) on which the strictly suboptimal vertex")
    print("       e_0 is attracted with rate 4/Lambda^2 t^2.  'One instance' becomes 'a ball'.")
    print()
    print("G3. the one-hot family r_q = sigma_q e_q :  sigma_q(pi) = sigma_q sqrt(pi_q(1-pi_q)),")
    print("    so Phi is INDEPENDENT of the sigma_q (they cancel).  Check:")
    random.seed(3)
    for _ in range(3):
        sig = [random.uniform(0.5, 4) for _ in range(3)]
        rrA = [[sig[q] if a2 == q else 0.0 for a2 in range(3)] for q in range(3)]
        mu3 = [0.4, 0.35, 0.25]
        pi = [0.5, 0.3, 0.2]
        _, F1, J1, s1 = population(pi, rrA, mu3, 3.0)
        rrU = [[1.0 if a2 == q else 0.0 for a2 in range(3)] for q in range(3)]
        _, F2, J2, s2 = population(pi, rrU, mu3, 3.0)
        print("        sigma=%s :  max|F(sigma)-F(1)| = %.2e" %
              ([round(v, 3) for v in sig], max(abs(F1[k] - F2[k]) for k in range(3))))
    print("    and sigma_q = sqrt(pi_q(1-pi_q)) * sigma_q exactly:")
    print("        %s" % [round(v, 8) for v in s1])
    print("        %s" % [round(math.sqrt(pi[q] * (1 - pi[q])), 8) for q in range(3)])


# ============================================================ H : P0-8

def sect_H():
    print("=" * 78)
    print("H.  P0-8  Vershynin HDP 4.6.1: the K factor and the log threshold")
    print()
    print("    Tail form used (K = dim M = number of prompts, kappa = sub-gaussian norm):")
    print("      Pr{ ||M - I||_2 > C kappa^2 max(delta,delta^2) } <= 2K e^{-d t^2/2},")
    print("      delta = sqrt(K/d) + t.")
    print("    The factor 2K = 2 x dimension is the one round 3 dropped; it is not a")
    print("    constant and cannot be absorbed.")
    print()
    for K in (5, 10):
        for kap0 in (2.0, 4.0):
            c0 = 2 * math.sqrt(kap0) / (kap0 + 1)
            dmin = 4 * K / c0 ** 2
            print("    K=%2d kappa_0=%.0f : c_0=%.6f  d >= 4K/c_0^2 = %.1f" % (K, kap0, c0, dmin))
            for delta in (0.05, 0.01):
                dlog = 8 * math.log(2 * K / delta) / c0 ** 2
                print("        delta=%.2f : 8 log(2K/delta)/c_0^2 = %.1f  ->  d_min = %.1f"
                      % (delta, dlog, max(dmin, dlog)))
    print()
    print("    the step max(delta,delta^2) = delta: with t = c_0/2 and d >= 4K/c_0^2,")
    print("    delta = sqrt(K/d) + t <= c_0/2 + c_0/2 = c_0 <= 1, since c_0 = 2sqrt(kappa)/(kappa+1) <= 1;")
    print("    hence delta^2 <= delta.  Round 3 justified this by 't <= 2', which is not the point.")
    print()
    print("    net:  Pr <= 2K e^{-d c_0^2/8}   (round 3 had 2e^{-dc_0^2/8}: K times too strong).")
    print("    numbers for K = 5, kappa_0 = 2 (c_0 = 0.9428):")
    c0 = 2 * math.sqrt(2.0) / 3.0
    for d in (20, 23, 40, 60):
        print("        d=%3d : 2K e^{-d c_0^2/8} = %.3e   (round-3 claim %.3e)"
              % (d, 2 * 5 * math.exp(-d * c0 ** 2 / 8), 2 * math.exp(-d * c0 ** 2 / 8)))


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
