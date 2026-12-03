#!/usr/bin/env python3
"""Round-2 verification script for proof/11,13,14,15 (and A1-A4 in proof/12).

NOT part of any proof.  Every theorem of the round-2 write-up is proved
analytically; this script
  (a) guards against algebra slips in the new identities (B1, B2, B3, B4, B5),
  (b) refutes three claims of reviews/sage-a1.md and one of reviews/review-r2.md:
        - the blow-up tangential flow is NOT the replicator flow, and the radial
          exponent is <y,h> + <y^2,h>, not <y,h>   (section C);
        - the finite-G bias is NOT -Pi(X^3)/(2G sigma^3) alone: there is an extra
          +3 Pi(X) Var(X^2)/(8 G sigma^5) term          (section E);
        - <g_q, Pi r_q> >= 0 pathwise is FALSE unless pi is uniform (section B);
  (c) replaces the finite-G table of proof/11 section 11.5.3 by exact arithmetic.
      The round-1 script sign_law_check.py printed a wrong G=6 row: its
      "degenerate group" test `abs(m2)==0` is defeated by floating-point
      rounding of 6*r/6, so one atom of weight |A|^{-G} leaked in.
  (d) certifies the finite-G sign reversal of Theorem 15.4 with rational
      interval arithmetic (no floating point in the final inequality).

Run:  python3 r2_checks.py
"""
import mpmath as mp
from fractions import Fraction as F
from math import factorial, isqrt
import random

mp.mp.dps = 50


def M(x):
    """exact Fraction -> mpf;  mpf passes through"""
    if isinstance(x, F):
        return mp.mpf(x.numerator) / x.denominator
    return mp.mpf(x)


def counts(n, k):
    if k == 1:
        yield (n,)
        return
    for i in range(n + 1):
        for rest in counts(n - i, k - 1):
            yield (i,) + rest


_CV = {}


def count_vectors(G, A):
    """(count vector, multinomial probability) for G iid uniform draws on A atoms."""
    if (G, A) not in _CV:
        out = []
        for c in counts(G, A):
            w = F(factorial(G))
            for cc in c:
                w /= F(factorial(cc))
            out.append((c, w / F(A ** G)))
        _CV[(G, A)] = out
    return _CV[(G, A)]


def group_atoms(r, G, pi):
    """Exact atoms of E[g_q] for ONE prompt: list of (prob, m2, vec) with
    vec[a] = (1/G) sum_i (r_i - rbar)(1{a_i=a} - pi_a)   [exact Fractions].
    m2 = sample variance.  Degenerate atoms (m2 = 0) are dropped (advantage 0)."""
    A = len(r)
    out = []
    for c, w in count_vectors(G, A):
        Rbar = sum(c[a] * r[a] for a in range(A)) / G
        m2 = sum(c[a] * (r[a] - Rbar) ** 2 for a in range(A)) / G
        if m2 == 0:
            continue
        vec = [sum(c[b] * (r[b] - Rbar) * ((F(1) if b == a else F(0)) - pi[a])
                   for b in range(A)) / G for a in range(A)]
        out.append((w, m2, vec))
    return out


def group_drift(r, G, pi, delta=0, mode="sample"):
    """E[g_q] (mpf) for one prompt."""
    A = len(r)
    out = [mp.mpf(0)] * A
    if mode == "pop":
        m = sum(pi[a] * r[a] for a in range(A))
        t = [r[a] - m for a in range(A)]
        s = mp.sqrt(M(sum(pi[a] * t[a] ** 2 for a in range(A))))
        return [M(pi[a]) * M(t[a]) / s for a in range(A)]
    for w, m2, vec in group_atoms(r, G, pi):
        if mode == "sample":
            wq = 1 / (mp.sqrt(M(m2)) + M(delta))
        elif mode == "quad":
            wq = 1 / mp.sqrt(M(m2) + M(delta) ** 2)
        else:
            raise ValueError(mode)
        for a in range(A):
            out[a] += M(w) * wq * M(vec[a])
    return out


def pooled(rr, mu, G, pi, delta=0, mode="sample"):
    A = len(pi)
    out = [mp.mpf(0)] * A
    for q, r in enumerate(rr):
        gq = group_drift(r, G, pi, delta, mode)
        for a in range(A):
            out[a] += M(mu[q]) * gq[a]
    return out


def pop_quantities(pi, rr, mu, G=1):
    """(grad J, sigma^2, Pi r_q, E[g]_pop, Q_pop).

    Pi r_q = D(r_q - rbar_q 1);  sigma_q^2 = sum_a pi_a (r_a - rbar)^2."""
    A, K = len(pi), len(rr)
    u, sd = [], []
    for r in rr:
        m = sum(M(pi[a]) * M(r[a]) for a in range(A))
        t = [M(r[a]) - m for a in range(A)]
        u.append([M(pi[a]) * t[a] for a in range(A)])
        sd.append(sum(M(pi[a]) * t[a] ** 2 for a in range(A)))
    gJ = [sum(M(mu[q]) * u[q][a] for q in range(K)) for a in range(A)]
    Eg = [(1 - mp.mpf(1) / G) * sum(M(mu[q]) * u[q][a] / mp.sqrt(sd[q]) for q in range(K))
          for a in range(A)]
    return gJ, sd, u, Eg, sum(gJ[a] * Eg[a] for a in range(A))


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def example_120():
    """|A|=3, pi uniform, rational rewards whose v_q are pairwise at 120 degrees.

    r_1=(1,-1,0), r_2=(0,1,-1), r_3=10*(-1,0,1):  sigma = sqrt(2/3)*(1,1,10),
    v_q = r_q/sigma_q, m_q = <v_q,v_q>_{pi^2} = 1/3, M_qr = -1/6 (q!=r).
    """
    pi = [F(1, 3)] * 3
    rr = [[F(1), F(-1), F(0)], [F(0), F(1), F(-1)], [F(-10), F(0), F(10)]]
    mu = [F(1, 2), F(3, 10), F(1, 5)]
    return pi, rr, mu


# ======================================================================== A
def sect_A_B1():
    print("=" * 78)
    print("A.  B1 equiangular criterion: pi uniform, <v_q,v_r>_pi = -1/(K-1) (q!=r)")
    print("    Q = (1-1/G) K/((K-1)|A|) sum_q mu_q sigma_q (mu_q - 1/K)")
    worst = mp.mpf(0)
    random.seed(3)
    for trial in range(300):
        A = random.choice([2, 3, 4, 5, 6])
        K = A                                  # equiangular requires K <= A; take K = A
        pi = [mp.mpf(1) / A] * A
        V = []
        for q in range(K):
            x = [mp.mpf(-1) / A] * A
            x[q] += 1
            nrm = mp.sqrt(sum(pi[a] * x[a] ** 2 for a in range(A)))
            V.append([x[a] / nrm for a in range(A)])
        sd = [mp.mpf(10) ** random.uniform(-1, 1) for _ in range(K)]
        mu = [mp.mpf(random.uniform(0.1, 1)) for _ in range(K)]
        sm = sum(mu)
        mu = [x / sm for x in mu]
        rr = [[sd[q] * V[q][a] / pi[a] for a in range(A)] for q in range(K)]
        # population quantities, mpf version
        u, sds = [], []
        for q in range(K):
            m = sum(pi[a] * rr[q][a] for a in range(A))
            t = [rr[q][a] - m for a in range(A)]
            u.append([pi[a] * t[a] for a in range(A)])
            sds.append(mp.sqrt(sum(pi[a] * t[a] ** 2 for a in range(A))))
        gJ = [sum(mu[q] * u[q][a] for q in range(K)) for a in range(A)]
        w = random.choice([2, 3, 5])
        Eg = [(1 - mp.mpf(1) / w) * sum(mu[q] * u[q][a] / sds[q] for q in range(K))
              for a in range(A)]
        Q = dot(gJ, Eg)
        pred = (1 - mp.mpf(1) / w) * K / ((K - 1) * A) * sum(
            mu[q] * sds[q] * (mu[q] - mp.mpf(1) / K) for q in range(K))
        worst = max(worst, abs(Q - pred) / max(1, abs(Q)))
    print("    max relative deviation, 300 random equiangular pools (K=|A|=2..6): %.1e"
          % float(worst))

    pi = [mp.mpf(1) / 2] * 2
    rr = [[mp.mpf(3), mp.mpf(-3)], [mp.mpf(-10), mp.mpf(10)]]
    mu = [mp.mpf(2) / 5, mp.mpf(3) / 5]
    Q, gJ, Eg, sd, u = None, None, None, None, None
    u, sds = [], []
    for q in range(2):
        m = sum(pi[a] * rr[q][a] for a in range(2))
        t = [rr[q][a] - m for a in range(2)]
        u.append([pi[a] * t[a] for a in range(2)])
        sds.append(mp.sqrt(sum(pi[a] * t[a] ** 2 for a in range(2))))
    gJ = [sum(mu[q] * u[q][a] for q in range(2)) for a in range(2)]
    Eg = [(1 - mp.mpf(1) / 3) * sum(mu[q] * u[q][a] / sds[q] for q in range(2)) for a in range(2)]
    print("    K=2 antipodal, sigma=(3,10), mu=(2/5,3/5), G=3:")
    print("      direct Q                     = %s" % mp.nstr(dot(gJ, Eg), 12))
    print("      B1 formula                   = %s" % mp.nstr(
        (1 - mp.mpf(1) / 3) * 2 / (1 * 2) * sum(mu[q] * sds[q] * (mu[q] - mp.mpf(1) / 2)
                                                for q in range(2)), 12))
    print("      defect law 11.6, m=1/2      = %s" % mp.nstr(
        (1 - mp.mpf(1) / 3) * (1 / 2) * (mu[0] * sds[0] - mu[1] * sds[1]) * (mu[0] - mu[1]), 12))

    pi, rr, mu = example_120()
    gJ, sd, u, Eg, Qpop = pop_quantities(pi, rr, mu, 3)
    S = sum(M(mu[q]) * mp.sqrt(M(sd[q])) * (M(mu[q]) - mp.mpf(1) / 3) for q in range(3))
    print("    K=3, 120 deg, sigma=(%s), mu=(1/2,3/10,1/5), G=3:"
          % ", ".join("%.4f" % float(mp.sqrt(M(s))) for s in sd))
    print("      Q_pop                        = %s" % mp.nstr(Qpop, 12))
    print("      (1-1/G)K/((K-1)|A|) * sum    = %s" % mp.nstr((1 - mp.mpf(1) / 3) * 3 / (2 * 3) * S, 12))
    print("      sum_q mu_q sigma_q (mu_q-1/K)= %s   (= -0.58 exactly, i.e. Q = -29/100 (1-1/G)"
          % mp.nstr(S, 12))
    lam = 3 / mp.sqrt(mp.mpf(2) / 3)          # sigma=(3,3,30) / sigma=(sqrt(2/3),...)
    print("      on the sigma=(3,3,30) scale (x%s): Q = -0.29 (1-1/G) = %s"
          % (mp.nstr(lam, 8), mp.nstr(lam * Qpop, 10)))


# ======================================================================== B
def sect_B_B2():
    print("=" * 78)
    print("B.  B2 per-path identity.  General pi:")
    print("      <g_q, Pi r_q> = (w_q/G)[ sum_i pi_{a_i} x_i^2 - (sum_i x_i)(sum_i pi_{a_i} x_i)/G ]")
    print("    For UNIFORM pi this is w_q s_q^2/|A| >= 0.  For non-uniform pi it CAN be < 0.")
    random.seed(5)
    worst = mp.mpf(0)
    worstdiff = mp.mpf(0)
    worstcase = None
    for trial in range(2000):
        A = random.choice([2, 3, 4])
        G = random.choice([1, 2, 3, 6])
        pi = [F(random.randint(1, 9), 10) for _ in range(A)]
        s = sum(pi)
        pi = [x / s for x in pi]
        r = [F(random.randint(-5, 5)) for _ in range(A)]
        if max(r) == min(r):
            continue
        delta = random.choice([F(0), F(1, 100), F(1, 3)])
        group = [random.randrange(A) for _ in range(G)]
        Rbar = sum(r[a] for a in group) / G
        m2 = sum((r[a] - Rbar) ** 2 for a in group) / G
        if m2 == 0:
            continue
        w = 1 / (mp.sqrt(M(m2)) + M(delta))
        g = [M(w) * sum((M(r[b]) - M(Rbar)) * ((1 if b == a else 0) - M(pi[a]))
                        for b in group) / G for a in range(A)]
        mr = sum(pi[a] * r[a] for a in range(A))
        Pir = [M(pi[a]) * (M(r[a]) - M(mr)) for a in range(A)]
        lhs = dot(g, Pir)
        xs = [M(r[a]) - M(mr) for a in group]
        rhs = M(w) / G * (sum(M(pi[a]) * x * x for a, x in zip(group, xs))
                          - (sum(xs)) * (sum(M(pi[a]) * x for a, x in zip(group, xs))) / G)
        worst = max(worst, abs(lhs - rhs))
        if lhs < worstdiff:
            worstdiff = lhs
            worstcase = (pi, r, group, G, delta)
    print("    max |lhs - rhs| over 2000 random paths = %.1e ;  worst lhs = %s"
          % (float(worst), mp.nstr(worstdiff, 6)))
    if worstcase is not None:
        pi, r, group, G, delta = worstcase
        print("    (the negative value above is attained for pi=%s, r=%s, group=%s, G=%d, delta=%s)"
              % ([str(x) for x in pi], [str(x) for x in r], group, G, str(delta)))
    # the explicit non-uniform counterexample (4 actions)
    pi = [F(8, 19), F(9, 19), F(1, 19), F(1, 19)]
    r = [F(-4), F(5), F(4), F(-5)]
    group, G, delta = [3, 0], 2, F(0)
    Rbar = sum(r[a] for a in group) / G
    m2 = sum((r[a] - Rbar) ** 2 for a in group) / G
    w = 1 / mp.sqrt(M(m2))
    g = [M(w) * sum((M(r[b]) - M(Rbar)) * ((1 if b == a else 0) - M(pi[a]))
                    for b in group) / G for a in range(4)]
    mr = sum(pi[a] * r[a] for a in range(4))
    Pir = [M(pi[a]) * (M(r[a]) - M(mr)) for a in range(4)]
    print("    explicit counterexample: pi=(8,9,1,1)/19, r=(-4,5,4,-5), group=(3,0), G=2, delta=0")
    print("      g = %s   Pi r = %s   <g,Pi r> = %s  < 0"
          % ([mp.nstr(x, 6) for x in g], [mp.nstr(x, 6) for x in Pir], mp.nstr(dot(g, Pir), 10)))

    print("    exact finite-G table, 120 deg example, delta=0 (sample std):")
    pi, rr, mu = example_120()
    gJ, sd, u, Eg, Qpop = pop_quantities(pi, rr, mu, 3)
    n1 = mp.sqrt(sum(M(pi[a]) * gJ[a] ** 2 for a in range(3)))
    lam = 3 / mp.sqrt(mp.mpf(2) / 3)
    print("      G   dJ/dH (our scale)   x3.6742 (sigma=(3,3,30) scale)   cos_pi")
    for G in (2, 3, 4, 6, 8, 10, 16, 32):
        Egs = pooled(rr, mu, G, pi)
        Q = dot(gJ, Egs)
        ip = sum(M(pi[a]) * gJ[a] * Egs[a] for a in range(3))
        n2 = mp.sqrt(sum(M(pi[a]) * Egs[a] ** 2 for a in range(3)))
        print("     %2d  %s   %s   %s" % (G, mp.nstr(Q, 12), mp.nstr(lam * Q, 10),
                                          mp.nstr(ip / (n1 * n2), 12)))
    print("    cos_pi = -0.6810815188 for every G: E[g_q] = k_G v_q exactly (Thm 15.2).")
    # k_G > 0
    for G in (3, 10):
        gq0 = group_drift(rr[0], G, pi)
        v0 = [M(u[0][a]) / mp.sqrt(M(sd[0])) for a in range(3)]
        print("      G=%2d: k_G = <g_1,v_1>_pi = %s > 0" % (G, mp.nstr(dot(
            [M(pi[a]) * gq0[a] for a in range(3)], v0), 10)))


# ======================================================================== C
def sect_C_B3():
    print("=" * 78)
    print("C.  B3 blow-up: sigma_q = sqrt(eps) s_q(y) + O(eps^{3/2}); reduced flow")
    r = [[mp.mpf(0), mp.mpf(1), mp.mpf(-2)],
         [mp.mpf(1), mp.mpf(0), mp.mpf('-1.5')],
         [mp.mpf(-1), mp.mpf(2), mp.mpf(0)]]
    mu = [mp.mpf(1) / 3] * 3
    A, K, G = 3, 3, 3
    Dq = [[r[q][0] - r[q][b] for b in (1, 2)] for q in range(K)]

    def Sigma(q, eps, y):
        pi = [1 - eps, eps * y[0], eps * y[1]]
        m = sum(pi[a] * r[q][a] for a in range(A))
        return mp.sqrt(sum(pi[a] * (r[q][a] - m) ** 2 for a in range(A)))

    def sfun(q, y):
        return mp.sqrt(y[0] * Dq[q][0] ** 2 + y[1] * Dq[q][1] ** 2)

    y = [mp.mpf('0.4'), mp.mpf('0.6')]
    for eps in ('1e-2', '1e-4', '1e-6', '1e-8'):
        e = mp.mpf(eps)
        print("    eps=%s : sigma_q/(sqrt(eps) s_q(y)) = %s   -> 1"
              % (eps, [mp.nstr(Sigma(q, e, y) / (mp.sqrt(e) * sfun(q, y)), 10) for q in range(K)]))

    def Pi(pi):
        return [[(pi[a] if a == b else 0) - pi[a] * pi[b] for b in range(A)] for a in range(A)]

    def drift(pi):
        Fv = [mp.mpf(0)] * A
        for q in range(K):
            m = sum(pi[a] * r[q][a] for a in range(A))
            t = [r[q][a] - m for a in range(A)]
            s2 = sum(pi[a] * t[a] ** 2 for a in range(A))
            if s2 == 0:
                continue
            s = mp.sqrt(s2)
            for a in range(A):
                Fv[a] += (1 - mp.mpf(1) / G) * mu[q] * t[a] * pi[a] / s
        return Fv

    def hfun(y, DD=None, mm=None):
        DD = Dq if DD is None else DD
        mm = mu if mm is None else mm
        return [(1 - mp.mpf(1) / G) * sum(mm[q] * DD[q][b] /
                                          mp.sqrt(y[0] * DD[q][0] ** 2 + y[1] * DD[q][1] ** 2)
                                          for q in range(len(DD))) for b in range(2)]

    eps0 = mp.mpf('1e-6')
    pi = [1 - eps0, eps0 * y[0], eps0 * y[1]]
    dt = mp.mpf('1e-4')
    traj = []
    for i in range(4001):
        d = [sum(Pi(pi)[a][b] * drift(pi)[b] for b in range(A)) for a in range(A)]
        traj.append(pi[:])
        pi = [pi[a] + dt * d[a] for a in range(A)]
        pi = [max(x, mp.mpf('1e-80')) for x in pi]
        s = sum(pi)
        pi = [x / s for x in pi]
    print("    reduced flow vs the full ODE (eps0=1e-6, y=(0.4,0.6)):")
    for i in (0, 2000):
        p1, p2 = traj[i], traj[i + 2000]
        e1, e2 = p1[1] + p1[2], p2[1] + p2[2]
        yy = [p1[1] / e1, p1[2] / e1]
        yy2 = [p2[1] / e2, p2[2] / e2]
        dtau = (mp.sqrt(e1) + mp.sqrt(e2)) / 2 * dt * 2000
        num = (yy2[0] - yy[0]) / dtau
        numr = (mp.log(e2) - mp.log(e1)) / dtau
        hv = hfun(yy)
        hy = sum(yy[b] * hv[b] for b in range(2))
        hy2 = sum(yy[b] ** 2 * hv[b] for b in range(2))
        mine = -yy[0] * (yy[0] * hv[0] - hy2)
        repl = yy[0] * (hv[0] - hy)
        print("      dy1/dtau     : numeric %+.6f | ours %+.6f | replicator (sage) %+.6f"
              % (num, mine, repl))
        print("      dlog eps/dtau: numeric %+.6f | ours %+.6f | -<y,h> (sage) %+.6f"
              % (numr, -(hy + hy2), -hy))

    print("    120 deg counterexample of proof/11 section 11.5 (vertex e_0, worst action):")
    r2 = [[mp.mpf(1), mp.mpf(-1), mp.mpf(0)], [mp.mpf(0), mp.mpf(1), mp.mpf(-1)],
          [mp.mpf(-10), mp.mpf(0), mp.mpf(10)]]
    mu2 = [mp.mpf(1) / 2, mp.mpf(3) / 10, mp.mpf(1) / 5]
    D2 = [[r2[q][0] - r2[q][b] for b in (1, 2)] for q in range(3)]

    def f(y1):
        yv = [y1, 1 - y1]
        hv = hfun(yv, D2, mu2)
        return -y1 * (1 - y1) * (y1 * hv[0] - (1 - y1) * hv[1])

    def Lam(yv):
        hv = hfun(yv, D2, mu2)
        return sum(yv[b] * hv[b] for b in range(2)) + sum(yv[b] ** 2 * hv[b] for b in range(2))

    print("      y1     f(y1)        Lambda(y)")
    for k in range(1, 20, 2):
        y1 = mp.mpf(k) / 20
        print("      %.2f  %+.6f   %+.6f" % (y1, f(y1), Lam([y1, 1 - y1])))
    z = mp.findroot(f, (mp.mpf('0.6'), mp.mpf('0.8')), solver='bisect')
    print("      interior rest point y1* = %s ,  Lambda(y*) = %s > 0"
          % (mp.nstr(z, 12), mp.nstr(Lam([z, 1 - z]), 12)))
    # rigorous sign certificate by interval arithmetic (mpmath.iv)
    from mpmath import iv
    iv.dps = 30

    muF = [F(1, 2), F(3, 10), F(1, 5)]
    D2F = [[F(1 - 1), F(-2)], [F(0 - 1), F(0 - (-1))], [F(-10 - 0), F(-10 - 10)]]  # r_q(0)-r_q(b)

    def fiv(q):
        return iv.mpf(q.numerator) / q.denominator

    def f_iv(Y):
        yv = [Y, 1 - Y]
        hv = [(1 - iv.mpf(1) / 3) * sum(fiv(muF[q]) * fiv(D2F[q][b]) /
                                        iv.sqrt(yv[0] * fiv(D2F[q][0]) ** 2 +
                                                yv[1] * fiv(D2F[q][1]) ** 2)
                                        for q in range(3)) for b in range(2)]
        return -Y * (1 - Y) * (Y * hv[0] - (1 - Y) * hv[1])

    ok_pos = ok_neg = 0
    nbox = 400
    zn = float(z)
    for k in range(nbox):
        a = mp.mpf(k) / nbox
        b = mp.mpf(k + 1) / nbox
        if a <= zn <= b:
            continue
        box = iv.mpf([a, b])
        val = f_iv(box)
        if val.a > 0:
            ok_pos += 1
        elif val.b < 0:
            ok_neg += 1
    n_checked = sum(1 for k in range(nbox)
                    if not (mp.mpf(k) / nbox <= zn <= mp.mpf(k + 1) / nbox))
    # refine the boxes that straddle the root
    ok2 = 0
    n2 = 0
    for k in range(nbox):
        a = mp.mpf(k) / nbox
        b = mp.mpf(k + 1) / nbox
        if not (a <= zn <= b):
            continue
        for j in range(200):
            aa = a + (b - a) * j / 200
            bb = a + (b - a) * (j + 1) / 200
            val = f_iv(iv.mpf([aa, bb]))
            n2 += 1
            if val.a > 0 or val.b < 0:
                ok2 += 1
    print("      interval certificate: %d/%d boxes of width 1/400 certified, %d/%d after"
          " refining the box containing y*" % (ok_pos + ok_neg, n_checked, ok2, n2))
    print("      (%d coarse boxes certified positive, %d negative; f'(y*) = %s)"
          % (ok_pos, ok_neg, mp.nstr(mp.diff(f, z), 8)))
    print("      min over the grid of Lambda = %s"
          % mp.nstr(min(Lam([mp.mpf(k) / 100, 1 - mp.mpf(k) / 100]) for k in range(1, 100)), 8))


# ======================================================================== D
def sect_D_B4():
    print("=" * 78)
    print("D.  B4 safety cone:  S = (D_s M + M D_s)/2,   S >= 0  <=>  M - D_t M D_t >= 0")
    random.seed(11)
    bad = 0
    worst_spec = mp.mpf(0)
    worst_ger = mp.mpf(0)
    worst_copos = mp.mpf(0)
    for trial in range(2000):
        K = random.choice([2, 3, 4, 5])
        A = random.randint(K, K + 3)
        X = [[random.gauss(0, 1) for _ in range(A)] for _ in range(K)]
        Mm = [[sum(X[q][a] * X[p][a] for a in range(A)) for p in range(K)] for q in range(K)]
        if min(Mm[q][q] for q in range(K)) <= 1e-12:
            continue
        Mm = [[Mm[q][p] / mp.sqrt(Mm[q][q] * Mm[p][p]) for p in range(K)] for q in range(K)]
        sig = [mp.mpf(10) ** random.uniform(-1.5, 1.5) for _ in range(K)]
        S = [[(sig[q] * Mm[q][p] + Mm[q][p] * sig[p]) / 2 for p in range(K)] for q in range(K)]
        kap = max(sig) / min(sig)
        c = mp.sqrt(max(sig) * min(sig))
        t = [mp.tanh(mp.log(s) / 2 - mp.log(c) / 2) for s in sig]
        Mt = [[Mm[q][p] - t[q] * Mm[q][p] * t[p] for p in range(K)] for q in range(K)]

        def inertia(Mat):
            ev = mp.eigsy(mp.matrix(Mat), eigvals_only=True)
            return [1 if e > 1e-11 else (-1 if e < -1e-11 else 0) for e in ev]

        if inertia(S) != inertia(Mt):
            bad += 1
        evM = mp.eigsy(mp.matrix(Mm), eigvals_only=True)
        if min(evM) > 1e-12:
            cond = max(evM) / min(evM)
            if cond <= ((mp.sqrt(kap) + 1) / (mp.sqrt(kap) - 1)) ** 2:
                worst_spec = max(worst_spec, -min(mp.eigsy(mp.matrix(S), eigvals_only=True)))
        E = [[Mm[q][p] - (1 if q == p else 0) for p in range(K)] for q in range(K)]
        nE = mp.norm(mp.matrix(E), 2)
        tau = (mp.sqrt(kap) - 1) / (mp.sqrt(kap) + 1)
        if nE <= (1 - tau ** 2) / (1 + tau ** 2):
            worst_ger = max(worst_ger, -min(mp.eigsy(mp.matrix(S), eigvals_only=True)))
        nu = max([max(-Mm[q][p], 0) for q in range(K) for p in range(K) if q != p] + [0])
        if nu <= 1 / ((K - 1) * kap):
            for _ in range(100):
                u = [random.random() for _ in range(K)]
                ss = sum(u)
                u = [x / ss for x in u]
                val = sum(u[q] * S[q][p] * u[p] for q in range(K) for p in range(K))
                worst_copos = max(worst_copos, -val)
    print("    2000 random PSD Grams with unit diagonal, sigma in [10^-1.5,10^1.5]:")
    print("      inertia mismatch S vs M-D_t M D_t : %d" % bad)
    print("      spectral certificate violated     : %.1e" % float(worst_spec))
    print("      Gershgorin certificate violated   : %.1e" % float(worst_ger))
    print("      copositive certificate violated   : %.1e" % float(worst_copos))

    print("    random spherical v_q (iid uniform on S^{d-1}, K=5, sigma in [1,2]):")
    for d in (4, 6, 8, 12, 16, 24, 32):
        hits = 0
        trials = 400
        for _ in range(trials):
            K = 5
            V = []
            for q in range(K):
                x = [random.gauss(0, 1) for _ in range(d)]
                nn = mp.sqrt(sum(v * v for v in x))
                V.append([v / nn for v in x])
            Mm = [[sum(V[q][a] * V[p][a] for a in range(d)) for p in range(K)] for q in range(K)]
            sig = [mp.mpf(10) ** random.uniform(0, mp.log10(2)) for _ in range(K)]
            S = [[(sig[q] * Mm[q][p] + Mm[q][p] * sig[p]) / 2 for p in range(K)] for q in range(K)]
            if min(mp.eigsy(mp.matrix(S), eigvals_only=True)) < 0:
                hits += 1
        print("      d=%3d  P[min eig(S) < 0] = %.3f    (Gershgorin threshold ||M-I|| <= 2sqrt2/3 = 0.943)"
              % (d, hits / trials))


# ======================================================================== E
def rational_sqrt_bounds(q, bits=80):
    """rigorous rational lo <= sqrt(q) <= hi  (q a positive Fraction)"""
    num, den = q.numerator, q.denominator
    scale = 2 ** (2 * bits)
    # sqrt(num/den) = sqrt(num*den)/den
    t = isqrt(num * den * scale)
    lo = F(t, den * 2 ** bits)
    hi = F(t + 1, den * 2 ** bits)
    return lo, hi


def sect_E_B5():
    print("=" * 78)
    print("E.  B5 finite-G sign reversal at G=3 (sample std) with population progress > 0")
    # candidate: pi=(2/3,1/6,1/6), r1=(-2,0,-3), r2=(-3,-5,4), mu=(13/20,7/20)
    pi = [F(2, 3), F(1, 6), F(1, 6)]
    rr = [[F(-2), F(0), F(-3)], [F(-3), F(-5), F(4)]]
    mu = [F(13, 20), F(7, 20)]
    G = 3
    gJ, sd, u, Eg, Qpop = pop_quantities(pi, rr, mu, G)
    Es = pooled(rr, mu, G, pi)
    Qs = dot(gJ, Es)
    print("    pi=(2/3,1/6,1/6), r1=(-2,0,-3), r2=(-3,-5,4), mu=(13/20,7/20), G=3, delta=0")
    print("      sigma      = %s" % [mp.nstr(mp.sqrt(M(s)), 10) for s in sd])
    print("      grad J     = %s" % [mp.nstr(x, 10) for x in gJ])
    print("      Q_pop      = %s" % mp.nstr(Qpop, 12))
    print("      Q_samp     = %s" % mp.nstr(Qs, 12))
    print("      E[g]_samp  = %s" % [mp.nstr(x, 10) for x in Es])
    # rational certificate: Q_samp = sum_atoms w * (sum_a gJ_a vec_a) / sqrt(m2)
    #   each term is a rational multiple of 1/sqrt(m2); bound sqrt rigorously.
    rbar = [sum(mu[q] * rr[q][a] for q in range(2)) for a in range(3)]
    mb = sum(pi[a] * rbar[a] for a in range(3))
    gJx = [pi[a] * (rbar[a] - mb) for a in range(3)]           # exact Fractions
    tot_lo = F(0)
    tot_hi = F(0)
    for q in range(2):
        for w, m2, vec in group_atoms(rr[q], G, pi):
            c = mu[q] * w * sum(gJx[a] * vec[a] for a in range(3))   # exact Fraction
            if c == 0:
                continue
            lo, hi = rational_sqrt_bounds(m2)          # 0 < lo <= sqrt(m2) <= hi
            # c/sqrt(m2): if c>0 then c/hi <= term <= c/lo ; if c<0 reversed
            if c > 0:
                tot_lo += c / hi
                tot_hi += c / lo
            else:
                tot_lo += c / lo
                tot_hi += c / hi
    print("      rigorous rational certificate: %s <= Q_samp <= %s  (both < 0: %s)"
          % (float(tot_lo), float(tot_hi), bool(tot_hi < 0)))
    print("      certificate denominators have %d / %d decimal digits"
          % (len(str(abs(tot_hi.numerator))), len(str(tot_hi.denominator))))
    # and Q_pop > 0 rigorously: it is a rational combination of sqrt(sigma^2)... check sign
    # rigorous certificate for Q_pop > 0:
    #   Q_pop = (1-1/G) sum_{q,r} mu_q mu_r (Pi r_q).(Pi r_r)/sigma_r
    uu, ss = [], []
    for q in range(2):
        mq = sum(pi[a] * rr[q][a] for a in range(3))
        xq = [rr[q][a] - mq for a in range(3)]
        uu.append([pi[a] * xq[a] for a in range(3)])
        ss.append(sum(pi[a] * xq[a] ** 2 for a in range(3)))      # sigma_q^2
    tot_lo = F(0)
    tot_hi = F(0)
    for q in range(2):
        for r_ in range(2):
            c = (1 - F(1, G)) * mu[q] * mu[r_] * sum(uu[q][a] * uu[r_][a] for a in range(3))
            if c == 0:
                continue
            lo, hi = rational_sqrt_bounds(ss[r_])
            if c > 0:
                tot_lo += c / hi
                tot_hi += c / lo
            else:
                tot_lo += c / lo
                tot_hi += c / hi
    print("      rigorous rational certificate for Q_pop: %s <= Q_pop <= %s  (both > 0: %s)"
          % (float(tot_lo), float(tot_hi), bool(tot_lo > 0)))

    print("    bias expansion  E[g_q] = u_q/sigma - Pi(X^3)/(2G sigma^3)")
    print("                            + 3 Pi(X) Var_pi(X^2)/(8 G sigma^5) + O(G^-2)")
    pi3 = [F(1, 3)] * 3
    r3 = [F(1), F(0), F(-1)]
    for G in (3, 9, 33, 129):
        ex = group_drift(r3, G, pi3)[0]
        X = [M(x) for x in r3]
        s2 = sum(M(pi3[a]) * X[a] ** 2 for a in range(3))
        s = mp.sqrt(s2)
        u0 = M(pi3[0]) * X[0]
        PiX3 = [M(pi3[a]) * X[a] ** 3 for a in range(3)]
        E2 = sum(M(pi3[a]) * X[a] ** 2 for a in range(3))
        E4 = sum(M(pi3[a]) * X[a] ** 4 for a in range(3))
        var = E4 - E2 ** 2
        A1 = u0 / s
        A2 = A1 - PiX3[0] / (2 * G * s ** 3)
        A3 = A2 + 3 * u0 * var / (8 * G * s ** 5)
        print("      G=%3d  exact %s | O(1/G) only %s | +4th moment %s | (exact-A3)*G = %s"
              % (G, mp.nstr(ex, 10), mp.nstr(A2, 10), mp.nstr(A3, 10),
                 mp.nstr((ex - A3) * G, 8)))
    print("      the last column -> 0, i.e. the 4th-moment term is required; sage's two-term")
    print("      formula has an O(1/G) error equal to 3 Pi(X)Var(X^2)/(8G sigma^5).")


# ======================================================================== F
def sect_F_A3():
    print("=" * 78)
    print("F.  A3 exponent: 8.5al family has ||E[g]|| = Theta(Delta), progress = Theta(Delta^2)")
    pi = [mp.mpf(1) / 3] * 3
    u0 = [mp.mpf(1), mp.mpf(-1), mp.mpf(0)]
    n0 = mp.sqrt(sum(pi[a] * u0[a] ** 2 for a in range(3)))
    u0 = [x / n0 for x in u0]
    v = [mp.mpf(1), mp.mpf(1), mp.mpf(-2)]
    c = sum(pi[a] * v[a] * u0[a] for a in range(3))
    v = [v[a] - c * u0[a] for a in range(3)]
    nv = mp.sqrt(sum(pi[a] * v[a] ** 2 for a in range(3)))
    v = [x / nv for x in v]
    alpha = mp.mpf('-1')
    print("      Delta   ||E[g]||_pi   progress       progress/||E||^2   progress/Delta^2")
    for D in ('1e-1', '1e-2', '1e-3', '1e-4'):
        D = mp.mpf(D)
        u1 = [alpha * u0[a] + D * v[a] for a in range(3)]
        r0 = [u0[a] / pi[a] for a in range(3)]
        r1 = [u1[a] / pi[a] for a in range(3)]
        mu = [mp.mpf(1) / 2] * 2
        s0 = mp.sqrt(sum(pi[a] * u0[a] ** 2 for a in range(3)))
        s1 = mp.sqrt(sum(pi[a] * u1[a] ** 2 for a in range(3)))
        Fg = [(1 - mp.mpf(1) / 2) * sum(mu[q] * pi[a] * uq[a] / sq
                                        for q, (uq, sq) in enumerate([(u0, s0), (u1, s1)]))
              for a in range(3)]
        rbar = [sum(mu[q] * rq[a] for q, rq in enumerate([r0, r1])) for a in range(3)]
        gJ = [pi[a] * (rbar[a] - sum(pi[b] * rbar[b] for b in range(3))) for a in range(3)]
        prog = dot(gJ, Fg)
        nEg = mp.sqrt(sum(pi[a] * Fg[a] ** 2 for a in range(3)))
        print("      %s   %s   %s   %s   %s"
              % (mp.nstr(D, 4), mp.nstr(nEg, 6), mp.nstr(prog, 6),
                 mp.nstr(prog / nEg ** 2, 8), mp.nstr(prog / D ** 2, 8)))


if __name__ == "__main__":
    sect_A_B1()
    sect_B_B2()
    sect_C_B3()
    sect_D_B4()
    sect_E_B5()
    sect_F_A3()
