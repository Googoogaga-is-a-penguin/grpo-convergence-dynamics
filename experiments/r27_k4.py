#!/usr/bin/env python3
"""R27 / (T3)_{K>=4} : the radial-exponent (Lambda) route.

    python3 experiments/r27_k4.py        # exits 0 iff every check passes

MAIN OUTPUT (see proof/20-k4-shell.md)

  The K=3 certificate (17.8-I) rests on  g >= g_0 > 0  on the box {eps <= eps_1} x chart,
  where g := -dot(eps)/eps^{3/2} and eps = 1 - pi_a.  This script shows that this scalar
  inequality is available for EVERY K >= 3, and identifies the correct constant:

        g(0,y) = Lambda(y) = kappa_G [ mu_a (1 + S2) - sum_c mu_c sqrt(y_c)(1+y_c) ] ,

  i.e. the RADIAL exponent Lambda of Thm 17.2 -- NOT lambda~ (which is the quantity that
  (T2b)/(H4) of sec.17.8.6 controls, and which is genuinely negative on parts of the closed
  chart under (H)).  Consequently:

    S1  (H_Lambda)  mu_a > M_Lambda := max_y [sum_c mu_c sqrt(y_c)(1+y_c)] / (1+S2)
        <=>  Lambda > 0 on the CLOSED chart   =>  Lambda >= kappa_G*K/(K-1)*(mu_a - M_Lambda).
        (H4) => (H_Lambda)  [Holder, sup of the ratio is m^{1/4}, at y uniform]
        explicit, computer-free sufficient condition: mu_a > 1.025 ||mu_{-a}||_2.

    S2  |g(eps,y) - g(0,y)| <= M_Theta * eps  on the box, with an explicit M_Theta
        =>  eps_1 := min{1/2, Lambda_0/(2 M_Theta)}  and  g >= Lambda_0/2 =: g_0 > 0.

    S3  eps is then strictly decreasing  =>  the whole chart {eps < eps_1} is the basin of e_a
        (Thm 20-A).  No shell analysis, no LaSalle, no transversality.

    S4  (T1) / route (a) verdict: D phi(y*) has all eigenvalues with Re < 0 (numerical), but
        the tangential Hessian of L is NOT negative definite in general -> route (a) is false.

    S5  E = equilibria is FINITE (enumerated stratum by stratum), and every q in E has
        transverse rate kappa_G*lambda~(q) > 0  =>  (T3-omega)  =>  y -> y*  =>  rate
        constant 4/Lambda(y*)^2  (Thm 20-B).

    S6  numerical basin test + rate test for K = 4, 5.

    S7  the honest obstruction: under (H) alone Lambda can be NEGATIVE on the chart
        (explicit pool, certified point) -> eps is NOT monotone, the K=3 mechanism fails.
"""

import math
import sys
from fractions import Fraction as Fr
from itertools import combinations, product

import sympy as sp

sys.path.insert(0, __file__.rsplit('/', 1)[0])
from r24_tube import Iv, iv_expr          # interval arithmetic (read-only reuse of r24)

KAP = sp.Rational(2, 3)
KAPF = Fr(2, 3)
M_MOD = Fr(102470, 100000)          # 1.02470 : proved bound  sup_{S in [0,1]} g(S) <= sqrt(1.05)

POOLS = [
    ("K3_witness", [sp.Rational(1, 2), sp.Rational(3, 10), sp.Rational(1, 5)]),
    ("K4_wide",    [sp.Rational(1, 2), sp.Rational(1, 5), sp.Rational(3, 20), sp.Rational(3, 20)]),
    ("K4_sym",     [sp.Rational(2, 5), sp.Rational(1, 5), sp.Rational(1, 5), sp.Rational(1, 5)]),
    ("K4_tight",   [sp.Rational(21, 50), sp.Rational(79, 200), sp.Rational(11, 100),
                    sp.Rational(3, 40)]),
    ("K5_wide",    [sp.Rational(2, 5), sp.Rational(4, 25), sp.Rational(3, 20), sp.Rational(3, 20),
                    sp.Rational(7, 50)]),
    ("K5_sym",     [sp.Rational(19, 50)] + [sp.Rational(31, 200)] * 4),
]


# ---------------------------------------------------------------- scalar closed forms
def Lam_star(y, mu):
    """Lambda(y)/kappa_G = mu_a(1+S2) - sum_c mu_c sqrt(y_c)(1+y_c)"""
    return mu[0] * (1 + sum(v * v for v in y)) - sum(
        mu[c + 1] * math.sqrt(y[c]) * (1 + y[c]) for c in range(len(y)))


def lam_star(y, mu):
    """lambda~(y)/kappa_G = sum_c (mu_a y_c^2 - mu_c y_c^{3/2})"""
    return sum(mu[0] * v * v - mu[c + 1] * v ** 1.5 for c, v in enumerate(y))


def g_fun(y, eps, mu):
    """closed form of g = -dot(eps)/eps^{3/2}  (cancellation-free)"""
    m = len(y)
    u = [math.sqrt(1 - eps * v) for v in y]
    U = [math.sqrt(y[b]) / u[b] for b in range(m)]
    T = sum(mu[b + 1] * U[b] for b in range(m))
    S2 = sum(v * v for v in y)
    A0 = mu[0] / math.sqrt(1 - eps) - T
    B = sum(mu[b + 1] * y[b] * U[b] for b in range(m)) - (mu[0] * math.sqrt(1 - eps) + eps * T) * S2
    return KAP * ((1 - eps) ** 2 * A0 - (1 - eps) * B)


def g_definition(y, eps, mu):
    """-dot(eps)/eps^{3/2} from the simplex field dot(pi_c) = pi_c(pi_c Phi_c - <pi^2,Phi>)"""
    K = len(mu)
    pi = [1 - eps] + [eps * v for v in y]
    S = sum(mu[q] * math.sqrt(pi[q] / (1 - pi[q])) for q in range(K))
    Phi = [KAP * (mu[c] / math.sqrt(pi[c] * (1 - pi[c])) - S) for c in range(K)]
    P = sum(pi[c] ** 2 * Phi[c] for c in range(K))
    deps = sum(pi[c] * (pi[c] * Phi[c] - P) for c in range(1, K))
    return -deps / eps ** 1.5


def chart_G(y, eps, mu):
    """dy_b/dtau = y_b G_b ,  G_b = y_b hatPhi_b - pi_a^2 hatPhi_a - eps^2 sum_c y_c^2 hatPhi_c + g"""
    m = len(y)
    u = [math.sqrt(1 - eps * v) for v in y]
    U = [math.sqrt(y[b]) / u[b] for b in range(m)]
    T = sum(mu[b + 1] * U[b] for b in range(m))
    hatb = [KAP * (mu[b + 1] / (math.sqrt(y[b]) * u[b]) - mu[0] * math.sqrt(1 - eps) - eps * T)
            for b in range(m)]
    hata = KAP * (mu[0] / math.sqrt(1 - eps) - T)
    sa = (1 - eps) ** 2 * hata + eps * sum(y[b] ** 2 * hatb[b] for b in range(m))   # = P/sqrt(eps)
    g = g_fun(y, eps, mu)
    return [y[b] * hatb[b] - sa + g for b in range(m)], g


# ---------------------------------------------------------------- Newton helpers
def _solve(A, b):
    n = len(b)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        if abs(M[c][c]) < 1e-300:
            raise ZeroDivisionError
        for r in range(n):
            if r != c:
                f = M[r][c] / M[c][c]
                for k in range(c, n + 1):
                    M[r][k] -= f * M[c][k]
    return [M[i][n] / M[i][i] for i in range(n)]


def ystar(mu, tol=1e-15):
    m = len(mu) - 1
    ma, mb = mu[0], mu[1:]

    def F(y):
        w = [ma * y[b] - mb[b] * math.sqrt(y[b]) for b in range(m)]
        l = sum(y[b] * w[b] for b in range(m))
        return [w[b] - l for b in range(m)]

    y = [1.0 / m] * m
    for _ in range(300):
        Fv = F(y)
        J = [[(F([y[k] + (1e-9 if k == j else 0.0) for k in range(m)])[i] - Fv[i]) / 1e-9
              for j in range(m)] for i in range(m)]
        A = [[sum(J[k][i] * J[k][j] for k in range(m)) + 1.0 for j in range(m)] for i in range(m)]
        rhs = [-sum(J[k][i] * Fv[k] for k in range(m)) for i in range(m)]
        dz = _solve(A, rhs)
        t = 1.0
        while any(y[j] + t * dz[j] <= 1e-15 for j in range(m)) and t > 1e-15:
            t *= 0.5
        y = [y[j] + t * dz[j] for j in range(m)]
        s = sum(y)
        y = [v / s for v in y]
        if max(abs(v) for v in F(y)) < tol:
            break
    return y


# ---------------------------------------------------------------- S0
def s0_identities():
    print("S0  exact identities (sympy)")
    s, y = sp.symbols('s y', positive=True)
    eps = s ** 2
    mu3 = [sp.Rational(1, 2), sp.Rational(3, 10), sp.Rational(1, 5)]
    pi = [1 - eps, eps * y, eps * (1 - y)]
    Phi = []
    for c in range(3):
        tot = 0
        for q in range(3):
            m = pi[q]
            sg = sp.sqrt(sp.expand(sum(pi[k] * ((1 if k == q else 0) - m) ** 2 for k in range(3))))
            tot += mu3[q] * ((1 if c == q else 0) - m) / sg
        Phi.append(KAP * tot)
    Mv = sp.expand(sum(pi[c] ** 2 * Phi[c] for c in range(3)))
    dpi = [sp.expand(pi[c] * (pi[c] * Phi[c] - Mv)) for c in range(3)]
    g_def = -sp.simplify((dpi[1] + dpi[2]) / s ** 3)      # g = -dot(eps)/eps^{3/2}

    yb = [y, 1 - y]
    mub, ma = mu3[1:], mu3[0]
    u = [sp.sqrt(1 - eps * yb[b]) for b in range(2)]
    U = [sp.sqrt(yb[b]) / u[b] for b in range(2)]
    T = sum(mub[b] * U[b] for b in range(2))
    S2 = sum(yb[b] ** 2 for b in range(2))
    A0 = ma / sp.sqrt(1 - eps) - T
    B = sum(mub[b] * yb[b] * U[b] for b in range(2)) - (ma * sp.sqrt(1 - eps) + eps * T) * S2
    g_cf = KAP * ((1 - eps) ** 2 * A0 - (1 - eps) * B)
    # --- 0a : the closed form of g equals the definition (50-digit check; sympy cannot reduce
    #          the radical difference to 0 symbolically, exactly as in r25's sec.1)
    import mpmath as mp
    mp.mp.dps = 50
    fdef = sp.lambdify((s, y), g_def, 'mpmath')
    fcf = sp.lambdify((s, y), g_cf, 'mpmath')
    worst = mp.mpf(0)
    for sv in ('0.01', '0.15', '0.3', '0.5', '0.6'):
        for yv in ('0.03', '0.3', '0.61', '0.9', '0.98'):
            a = fdef(mp.mpf(sv), mp.mpf(yv))
            b = fcf(mp.mpf(sv), mp.mpf(yv))
            worst = max(worst, abs(a - b) / max(mp.mpf(1), abs(a)))
    print("  0a  K=3:  max |def - closed form| / max(1,|def|) over 5x5 grid, 50 digits = %s"
          % mp.nstr(worst, 3))
    ok = (worst < mp.mpf('1e-40'))
    Lam3 = sp.simplify(KAP * (ma * (1 + S2) - sum(mub[b] * sp.sqrt(yb[b]) * (1 + yb[b])
                                                for b in range(2))))
    dev0 = sp.simplify(g_cf.subs(s, 0) - Lam3)
    print("  0b  K=3:  closed form at eps=0  -  Lambda(y)      =", dev0, " (need 0)")
    ok &= (dev0 == 0)

    y1, y2, e = sp.symbols('y1 y2 e', positive=True)
    mu4 = [sp.Rational(1, 2), sp.Rational(1, 5), sp.Rational(3, 20), sp.Rational(3, 20)]
    yy = [y1, y2, 1 - y1 - y2]                     # m = K-1 = 3 competitor coordinates
    U4 = [sp.sqrt(yy[b] / (1 - e * yy[b])) for b in range(3)]
    T4 = sum(mu4[b + 1] * U4[b] for b in range(3))
    S24 = sum(v ** 2 for v in yy)
    A04 = mu4[0] / sp.sqrt(1 - e) - T4
    B4 = (sum(mu4[b + 1] * yy[b] * U4[b] for b in range(3))
          - (mu4[0] * sp.sqrt(1 - e) + e * T4) * S24)
    g4 = KAP * ((1 - e) ** 2 * A04 - (1 - e) * B4)
    Lam4 = sp.simplify(KAP * (mu4[0] * (1 + S24)
                              - sum(mu4[c + 1] * sp.sqrt(yy[c]) * (1 + yy[c]) for c in range(3))))
    dev4 = sp.simplify(g4.subs(e, 0) - Lam4)
    print("  0b  K=4:  closed form at eps=0  -  Lambda(y)      =", dev4, " (need 0)")
    ok &= (dev4 == 0)

    # 0c : Lambda(q) = kappa_G (|S|+1) lambda~(q) at every equilibrium q.  On a face S with
    #      w_c = lam~ for c in S one has h_c = kappa_G lam~/q_c, hence
    #      Lambda = sum_{c in S}(q_c+q_c^2) h_c = kappa_G lam~ sum_{c in S}(1+q_c)
    #             = kappa_G lam~ (|S| + 1)          [uses sum_{c in S} q_c = 1]
    qs = sp.symbols('q0:%d' % 4, positive=True)
    lam_ = sp.Symbol('lam', positive=True)
    lhs = KAP * sum((q + q * q) * lam_ / q for q in qs)
    rhs = KAP * (5 * lam_)        # |S| = 4  =>  |S|+1 = 5
    devc = sp.simplify((lhs - rhs).subs(qs[3], 1 - qs[0] - qs[1] - qs[2]))
    print("  0c  face identity  sum_c (q_c+q_c^2) h_c - kappa_G(|S|+1)lam~  =", devc,
          " (need 0; uses sum q_c = 1)")
    ok &= (devc == 0)
    return ok


# ---------------------------------------------------------------- S1
def max_ratio(y, mu):
    m = len(y)
    return sum(mu[c + 1] * math.sqrt(y[c]) * (1 + y[c]) for c in range(m)) / \
        (1 + sum(v * v for v in y))


def Lambda_min_numeric(mu, n=40, refine=3):
    """numeric (NOT certified) min of Lambda/kappa_G over the closed chart; by symmetry of the
       landscape it is enough to sample the interior densely plus all faces of the simplex"""
    m = len(mu) - 1
    best = 1e9
    arg = None

    def rec(rem, k, acc):
        if k == m - 1:
            yield tuple(acc + [rem])
            return
        for i in range(rem + 1):
            yield from rec(rem - i, k + 1, acc + [i])

    for t in rec(n, 0, []):
        y = [v / n for v in t]
        v = Lam_star(y, mu)
        if v < best:
            best, arg = v, y
    for _ in range(refine):
        improved = True
        step = 1.0 / n
        while improved:
            improved = False
            for i in range(m - 1):
                for s in (+1, -1):
                    y = arg[:]
                    y[i] += s * step
                    if y[i] < 0 or sum(y) > 1:
                        continue
                    v = Lam_star(y, mu)
                    if v < best - 1e-15:
                        best, arg, improved = v, y, True
        n *= 3
    return KAP * best


def M_Lambda_numeric(mu, n=45, refine=3):
    """numeric (NOT certified) max of the ratio over the closed chart"""
    m = len(mu) - 1
    best = -1.0
    arg = None
    # grid over the simplex:  all lattice points i/n (m coords, sum n)
    def rec(rem, k, acc):
        if k == m - 1:
            yield tuple(acc + [rem])
            return
        for i in range(rem + 1):
            yield from rec(rem - i, k + 1, acc + [i])
    for t in rec(n, 0, []):
        y = [v / n for v in t]
        v = max_ratio(y, mu)
        if v > best:
            best, arg = v, y
    # local hill climb
    for _ in range(refine):
        improved = True
        step = 1.0 / n
        while improved:
            improved = False
            for i in range(m - 1):
                for s in (+1, -1):
                    y = arg[:]
                    y[i] += s * step
                    if y[i] < 0 or sum(y) > 1:
                        continue
                    v = max_ratio(y, mu)
                    if v > best + 1e-15:
                        best, arg, improved = v, y, True
        n *= 3
    return best, arg


# ---------------------------------------------------------------- S3
def S3_spectral(mu, ys):
    import numpy as np
    m = len(mu) - 1
    ma, mb = mu[0], mu[1:]

    def phi(y):
        w = [ma * y[b] - mb[b] * math.sqrt(y[b]) for b in range(m)]
        l = sum(y[b] * w[b] for b in range(m))
        return [-KAP * y[b] * (w[b] - l) for b in range(m)]

    p0 = phi(ys)
    J = np.zeros((m, m))
    for j in range(m):
        yy = [ys[k] + (1e-6 if k == j else 0.0) for k in range(m)]
        pj = phi(yy)
        for i in range(m):
            J[i, j] = (pj[i] - p0[i]) / 1e-6
    # restrict to the tangent space {sum v = 0} :  basis  e_b - e_m
    Q = np.zeros((m, m - 1))
    for b in range(m - 1):
        Q[b, b] = 1.0
        Q[m - 1, b] = -1.0
    Jt = Q.T @ J @ Q
    G = Q.T @ Q
    ev = np.linalg.eigvals(np.linalg.solve(G, Jt))
    hd = [ma / 2 - mb[b] / (4 * math.sqrt(ys[b])) for b in range(m)]   # L''_bb
    hdt = []
    for b in range(m - 1):
        v = Q[:, b]
        hdt.append(sum(hd[i] * v[i] ** 2 for i in range(m)) / sum(v[i] ** 2 for i in range(m)))
    return sorted(z.real for z in ev), (min(hdt), max(hdt))


# ---------------------------------------------------------------- S4
def equilibria_all(mu):
    m = len(mu) - 1
    ma, mb = mu[0], mu[1:]
    out = []
    for k in range(1, m + 1):
        for S in combinations(range(m), k):
            for signs in product((1, -1), repeat=k):
                for lam in _lam_roots(mu, S, signs):
                    u = [(mb[b] + signs[i] * math.sqrt(mb[b] ** 2 + 4 * ma * lam)) / (2 * ma)
                         for i, b in enumerate(S)]
                    if any(v <= 1e-11 for v in u):
                        continue
                    if abs(sum(v * v for v in u) - 1) > 1e-10:
                        continue
                    y = [0.0] * m
                    for i, b in enumerate(S):
                        y[b] = u[i] ** 2
                    w = [ma * y[b] - mb[b] * math.sqrt(y[b]) for b in range(m)]
                    sv = [w[b] for b in S]
                    if max(abs(v - sv[0]) for v in sv) > 1e-9:
                        continue
                    if not any(max(abs(y[b] - q[b]) for b in range(m)) < 1e-8 for q in out):
                        out.append(y)
    return out


def _lam_roots(mu, S, signs, npts=3000):
    ma, mb = mu[0], mu[1:]
    lo = -min(mb[b] ** 2 for b in S) / (4 * ma) + 1e-13
    hi = ma

    def G(lam):
        try:
            u = [(mb[b] + signs[i] * math.sqrt(mb[b] ** 2 + 4 * ma * lam)) / (2 * ma)
                 for i, b in enumerate(S)]
        except ValueError:
            return None
        if any(v <= 0 for v in u):
            return None
        return sum(v * v for v in u) - 1.0

    out = []
    xs = [lo + (hi - lo) * i / npts for i in range(npts + 1)]
    prev = G(xs[0])
    for i in range(1, npts + 1):
        cur = G(xs[i])
        if prev is None or cur is None:
            prev = cur
            continue
        if prev == 0.0:
            out.append(xs[i - 1])
        elif prev * cur < 0:
            a, b = xs[i - 1], xs[i]
            ga = prev
            for _ in range(200):
                mid = 0.5 * (a + b)
                gm = G(mid)
                if gm is None:
                    a = mid
                    ga = None
                    break
                if ga * gm <= 0:
                    b = mid
                else:
                    a, ga = mid, gm
            out.append(0.5 * (a + b))
        prev = cur
    return out


# ---------------------------------------------------------------- ODE (chart, tau time)
MU_G = None


def _rhs_log(z, m):
    y = [math.exp(v) for v in z[:m]]
    eps = math.exp(z[m])
    G, g = chart_G(y, eps, MU_G)
    base = G + [-g]
    if len(z) > m + 1:                     # t-tracking:  dt/dtau = 1/sqrt(eps)
        base = base + [math.exp(-0.5 * z[m])]
    return base


def integrate(y0, eps0, tau_max, h=0.02, tol=1e-9, eps_stop=0.0, with_t=False,
              eps_floor=0.0):
    """adaptive RK4 (step doubling) on  z = (log y, log eps [, t])"""
    m = len(y0)
    s = sum(y0)
    z = [math.log(max(v / s, 1e-14)) for v in y0] + [math.log(eps0)]
    if with_t:
        z = z + [0.0]
    n = m + 1 if not with_t else m + 2
    t = 0.0
    TS, ZS = [t], [list(z)]
    while t < tau_max:
        if eps_stop > 0 and math.exp(z[m]) < eps_stop:
            break
        hh = min(h, tau_max - t)
        k1 = _rhs_log(z, m)
        k2 = _rhs_log([z[i] + 0.5 * hh * k1[i] for i in range(n)], m)
        k3 = _rhs_log([z[i] + 0.5 * hh * k2[i] for i in range(n)], m)
        k4 = _rhs_log([z[i] + hh * k3[i] for i in range(n)], m)
        zf = [z[i] + hh / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) for i in range(n)]
        hf = 0.5 * hh
        a0 = _rhs_log(z, m)
        a1 = _rhs_log([z[i] + 0.5 * hf * a0[i] for i in range(n)], m)
        a2 = _rhs_log([z[i] + 0.5 * hf * a1[i] for i in range(n)], m)
        a3 = _rhs_log([z[i] + hf * a2[i] for i in range(n)], m)
        zm = [z[i] + hf / 6 * (a0[i] + 2 * a1[i] + 2 * a2[i] + a3[i]) for i in range(n)]
        b0 = _rhs_log(zm, m)
        b1 = _rhs_log([zm[i] + 0.5 * hf * b0[i] for i in range(n)], m)
        b2 = _rhs_log([zm[i] + 0.5 * hf * b1[i] for i in range(n)], m)
        b3 = _rhs_log([zm[i] + hf * b2[i] for i in range(n)], m)
        zh = [zm[i] + hf / 6 * (b0[i] + 2 * b1[i] + 2 * b2[i] + b3[i]) for i in range(n)]
        err = max(abs(zh[i] - zf[i]) for i in range(n)) / max(1e-30, max(abs(v) for v in zh))
        if err <= tol or hh < 1e-11:
            z = [zh[i] + (zh[i] - zf[i]) / 15.0 for i in range(n)]
            if eps_floor > 0:
                z[m] = max(z[m], math.log(eps_floor))
            # project back onto the chart constraint sum_b y_b = 1 (the chart flow is only
            # defined there; the projection is O(h^4)-consistent with the accepted step)
            lse = max(z[b] for b in range(m))
            lsum = lse + math.log(sum(math.exp(z[b] - lse) for b in range(m)))
            for b in range(m):
                z[b] -= lsum
            t += hh
            TS.append(t)
            ZS.append(list(z))
            if err < tol / 64:
                h = min(2 * h, 0.5)
        else:
            h = max(0.5 * h, 1e-11)
    Y = [[math.exp(v) for v in zz[:m]] for zz in ZS]
    E = [math.exp(zz[m]) for zz in ZS]
    if with_t:
        return TS, Y, E, [zz[m + 1] for zz in ZS]
    return TS, Y, E


class RNG:
    def __init__(self, seed=12345):
        self.s = seed & 0x7FFFFFFF

    def next(self):
        self.s = (self.s * 1103515245 + 12345) & 0x7FFFFFFF
        return self.s / 0x7FFFFFFF

    def dirichlet(self, m):
        return _norm([-math.log(max(1e-12, 1 - self.next())) for _ in range(m)])


def _norm(v):
    s = sum(v)
    return [x / s for x in v]


# ---------------------------------------------------------------- main
def main():
    global MU_G
    ok = True
    print("=" * 78)
    print("R27  (T3)_{K>=4} : the radial-exponent (Lambda) route")
    print("=" * 78)
    ok &= s0_identities()

    # ------------------------------------------------------------ S1
    print()
    print("S1  (H_Lambda) <=> Lambda > 0 on the closed chart;  Lambda_0 = kappa_G*K/(K-1)*(mu_a-M_Lambda)")
    print("    explicit computer-free version:  mu_a > 1.02470*||mu_-a||_2  =>  Lambda_0 > 0")
    print("    (proof: CS + S3 <= S2^(3/2) + sup_{S in [0,1]} (1+2S+S^(3/2))/(1+S)^2 <= 1.05)")
    res = {}
    for name, mu_s in POOLS:
        mu = [float(v) for v in mu_s]
        m = len(mu) - 1
        H = mu[0] ** 2 > sum(v * v for v in mu[1:])
        H4 = mu[0] > m ** 0.25 * (sum(v ** 4 for v in mu[1:])) ** 0.25
        nm = math.sqrt(sum(v * v for v in mu[1:]))
        Hm = mu[0] > float(M_MOD) * nm
        Mn, argM = M_Lambda_numeric(mu)
        Lmin = Lambda_min_numeric(mu)
        # analytic Lambda_0 (rigorous, from Hm if it holds)
        Lam0_an = KAPF * Fr(len(mu), m) * (Fr(int(mu[0] * 10 ** 6), 10 ** 6)
                                          - M_MOD * Fr(int(nm * 10 ** 6), 10 ** 6))
        print("   %-11s (H)=%-5s (H4)=%-5s (H_1.025)=%-5s (H_Lambda)~%s"
              % (name, H, H4, Hm, (mu[0] > Mn)))
        print("               M_Lambda ~ %.8f (numeric) ; Lambda_min ~ %.8f ; Lambda_0(an) = %+.6f"
              % (Mn, Lmin, float(Lam0_an)))
        res[name] = dict(mu=mu, m=m, H=H, H4=H4, Hm=Hm, Mn=Mn, Lmin=Lmin, Lam0an=Lam0_an)

    print()
    print("S1c  Lemma A / Lemma B residuals  +  the rational proof of sup g(S) <= sqrt(1.05)")
    # (A) Lemma A:  sup_y Psi(y) <= m^{1/4},  Psi = [sum y^{2/3}(1+y)^{4/3}]^{3/4}/(1+S2)
    rng = RNG(7)
    for m in (2, 3, 4, 5, 6):
        best = 0.0
        for _ in range(20000):
            y = rng.dirichlet(m)
            v = (sum(y[c] ** (2 / 3) * (1 + y[c]) ** (4 / 3) for c in range(m))) ** 0.75 \
                / (1 + sum(x * x for x in y))
            best = max(best, v)
        print("    A: m=%d  sup Psi / m^(1/4) = %.12f  (<=1: %s)"
              % (m, best / m ** 0.25, best <= m ** 0.25 + 1e-9))
        ok &= (best <= m ** 0.25 + 1e-9)
    # (B) Lemma B:  R(mu^2/|mu|^2) = |mu_-a|_2
    for name, mu_s in POOLS:
        mu = res[name]['mu']
        m = res[name]['m']
        nrm = sum(mu[c] * mu[c] for c in range(1, m + 1))
        if nrm <= 0:
            continue
        yv = [0.0] + [mu[c] * mu[c] / nrm for c in range(1, m + 1)]
        num = sum(mu[c] * (yv[c] ** 0.5) * (1 + yv[c]) for c in range(1, m + 1))
        S2 = sum(yv[c] * yv[c] for c in range(1, m + 1))
        Rv = num / (1 + S2)
        print("    B: %-11s  R(mu^2/|mu|^2) - |mu_-a|_2 = %+.3e" % (name, Rv - nrm ** 0.5))
        ok &= abs(Rv - nrm ** 0.5) < 1e-12
    # (C) rational proof:  h(t) = 1/20 + t^2/10 + 21 t^4/20 - t^3 >= 0 on [0,1]
    #     h'(t)=0  <=>  21 t^2 - 15 t + 1 = 0  <=>  t = (15 -+ sqrt(141))/42
    P = 10 ** 40
    s_lo = Fr(math.isqrt(141 * P * P), P)
    s_hi = Fr(math.isqrt(141 * P * P) + 1, P)
    t1 = ((Fr(15) - s_hi) / 42, (Fr(15) - s_lo) / 42)
    t2 = ((Fr(15) + s_lo) / 42, (Fr(15) + s_hi) / 42)

    def hlo(a, b):
        return Fr(1, 20) + Fr(1, 10) * a * a + Fr(21, 20) * (a ** 4) - (b ** 3)

    print("    C: sqrt(141) in [%.20f, %.20f]" % (float(s_lo), float(s_hi)))
    print("       t1 in [%.20f, %.20f] ; t2 in [%.20f, %.20f]"
          % (float(t1[0]), float(t1[1]), float(t2[0]), float(t2[1])))
    print("       h(0)=1/20=0.05 exact ; h(1)=1/5=0.2 exact ; h(t1) >= %.20f ; h(t2) >= %.20f"
          % (float(hlo(*t1)), float(hlo(*t2))))
    ok &= (hlo(*t1) > 0 and hlo(*t2) > 0)

    # ------------------------------------------------------------ S2
    print()
    print("S2  M_Theta (explicit) and eps_1 = min{1/2, Lambda_0/(2 M_Theta)}")
    print("    explicit bound:  M_Theta <= kappa_G [ 3.5 mu_a + 10.5 ||mu_-a||_1 ]   (eps <= 1/2)")
    for name, mu_s in POOLS:
        d = res[name]
        mu = d['mu']
        if not d['Hm']:
            print("   %-11s : (H_1.025) fails -> no eps_1 on this rigorous route (see S7)" % name)
            continue
        Mth_an = KAP * (3.5 * mu[0] + 10.5 * sum(mu[1:]))
        e1 = float(d['Lam0an']) / (2 * Mth_an)
        e1 = min(0.5, e1)
        # numeric M_Theta on the box (illustrative only)
        rng2 = RNG(21)
        Mnum = 0.0
        for _ in range(4000):
            y = rng2.dirichlet(d['m'])
            eps = e1 * (0.02 + 0.98 * rng2.next())
            Mnum = max(Mnum, abs(g_fun(y, eps, d['mu']) - g_fun(y, 0.0, d['mu'])) / eps)
        d['Mth_an'] = Mth_an
        d['eps1'] = e1
        d['Mnum'] = Mnum
        print("   %-11s : M_Theta(an) = %.5f  M_Theta(num) ~ %.5f  =>  eps_1 = %.5f  g_0 = %.5f"
              % (name, Mth_an, Mnum, e1, float(d['Lam0an']) / 2))
        ok &= (e1 > 0)

    # ------------------------------------------------------------ S3
    print()
    print("S3  (T1) and route (a):  Re eig D phi(y*) ;  tangential Hessian of L at y*")
    for name, mu_s in POOLS:
        d = res[name]
        ys = ystar(d['mu'])
        re, (hmin, hmax) = S3_spectral(d['mu'], ys)
        print("   %-11s y*=%s" % (name, [round(v, 6) for v in ys]))
        print("               Re eig(D phi(y*)) = %s   all<0: %s"
              % ([round(v, 6) for v in re], all(v < 0 for v in re)))
        print("               tang. Hessian of L: min %.6f max %.6f  -> positive definite: %s"
              % (hmin, hmax, hmin > 0))
        print("               [H_tan > 0 <=> Re eig D phi(y*) < 0 : %s]"
              % ((hmin > 0) == all(v < 0 for v in re)))
        d['eig'] = re
        d['hmin'] = hmin
        d['hmax'] = hmax

    # ------------------------------------------------------------ S4
    print()
    print("S4  E finite (all strata) ; transverse rates kappa_G*lambda~(q) ; Lambda(q)=kappa_G(|S|+1)lam~")
    for name, mu_s in POOLS:
        d = res[name]
        mu = d['mu']
        E = equilibria_all(mu)
        rows = []
        for q in E:
            S = [b for b in range(len(q)) if q[b] > 0]
            lt = KAP * lam_star(q, mu)
            rows.append((lt, len(S), q))
        rows.sort()
        # check Lambda(q) = kappa_G(|S|+1) lam~
        dev = max(abs(KAP * Lam_star(q, mu) - (k + 1) * lt) for (lt, k, q) in rows)
        print("   %-11s |E| = %2d ;  min transverse rate %.8f ;  max |Lambda(q)-kappa(|S|+1)lam~| = %.2e"
              % (name, len(E), rows[0][0], dev))
        print("               transverse rates: %s" % [round(r[0], 6) for r in rows])
        d['E'] = E
        d['minrate'] = rows[0][0]
        ok &= (len(E) >= 1 and rows[0][0] > 0 and dev < 1e-12)

    # ------------------------------------------------------------ S5
    print()
    print("S5  basin test:  1-pi_a(0) < eps_1  =>  eps -> 0 ,  y -> y* ,  g -> Lambda(y*)")
    for name, mu_s in POOLS:
        d = res[name]
        if not d['Hm']:
            continue
        MU_G = d['mu']
        ys = ystar(d['mu'])
        Lstar = KAP * Lam_star(ys, d['mu'])
        rng3 = RNG(99)
        we = wy = wg = 0.0
        ntest = 4
        for _ in range(ntest):
            y0 = rng3.dirichlet(d['m'])
            y0 = _norm([v + 0.02 for v in y0])          # stay out of the O(eps) boundary layer
            eps0 = d['eps1'] * (0.05 + 0.9 * rng3.next())
            T, Y, E = integrate(y0, eps0, 600.0, h=0.1, tol=1e-8, eps_floor=1e-15)
            we = max(we, E[-1] / eps0)
            wy = max(wy, max(abs(Y[-1][b] - ys[b]) for b in range(d['m'])))
            wg = max(wg, abs(g_fun(Y[-1], E[-1], d['mu']) - Lstar))
        print("   %-11s %d orbits: eps_end/eps_0 <= %.2e ; |y-y*| <= %.2e ; |g-Lambda(y*)| <= %.2e"
              % (name, ntest, we, wy, wg))
        ok &= (we < 1.0 and wy < 6e-2 and wg < 3e-2)

    # ------------------------------------------------------------ S6
    print()
    print("S6  rate test:  d/dt eps^{-1/2} = g/2 -> Lambda(y*)/2 ;  4/Lambda(y*)^2")
    for name, mu_s in POOLS:
        d = res[name]
        if not d['Hm']:
            continue
        MU_G = d['mu']
        ys = ystar(d['mu'])
        Lstar = KAP * Lam_star(ys, d['mu'])
        T, Y, E, TT = integrate([1.0 / d['m']] * d['m'], 1e-4, 240.0, h=0.05, tol=1e-9,
                                with_t=True, eps_stop=1e-19)
        gend = g_fun(Y[-1], E[-1], d['mu'])
        t2e = TT[-1] ** 2 * E[-1]
        print("   %-11s Lambda(y*)=%.8f  4/Lambda^2=%.6f  g(end)~%.8f (dev %.1e)"
              % (name, Lstar, 4 / Lstar ** 2, gend, abs(gend - Lstar)))
        print("               t_end=%.3e eps_end=%.2e  t^2*eps=%.6f  ratio to 4/Lambda^2=%.4f"
              % (TT[-1], E[-1], t2e, t2e / (4 / Lstar ** 2)))
        ok &= (abs(gend - Lstar) < 2e-3) and (0.7 < t2e / (4 / Lstar ** 2) < 1.35)

    # ------------------------------------------------------------ S7
    print()
    print("S7  (H) but not (H_Lambda):  Lambda < 0  =>  eps NOT monotone (the honest obstruction)")
    for name, mu_s in POOLS:
        d = res[name]
        if d['Hm']:
            continue
        mu = d['mu']
        m = d['m']
        MU_G = mu
        ys_ = sp.symbols('y0:%d' % m, positive=True)
        yy = list(ys_[:m - 1]) + [1 - sum(ys_[:m - 1])]
        S2 = sum(v ** 2 for v in yy)
        Lam = KAP * (mu_s[0] * (1 + S2)                       # rational coefficients only
                     - sum(mu_s[c + 1] * sp.sqrt(yy[c]) * (1 + yy[c]) for c in range(m)))
        # certified: evaluate on a tiny rational box around the numeric minimiser
        Mn, arg = M_Lambda_numeric(mu)
        yb_ = arg
        env = {}
        w = Fr(1, 10 ** 5)
        for j in range(m - 1):
            c0 = Fr(int(yb_[j] * 10 ** 6), 10 ** 6)
            env[ys_[j]] = Iv(c0 - w, c0 + w)
        c = iv_expr(Lam, env)
        print("   %-11s M_Lambda ~ %.8f > mu_a = %.8f  at y=%s"
              % (name, Mn, mu[0], [round(v, 5) for v in yb_]))
        print("               certified: Lam(box) in [%.8f, %.8f]   (<0: %s)"
              % (float(c.lo), float(c.hi), c.hi < 0))
        ok &= (c.hi < 0)
        amp = 0.0
        for eps0 in (1e-4, 1e-6):
            T, Y, E = integrate(yb_, eps0, 60.0, h=0.05, tol=1e-8)
            amp = max(amp, max(E) / eps0)
            print("               eps0=%.0e : max_tau eps/eps0 = %.4f ; eps_end = %.3e ; |y-y*| = %.2e"
                  % (eps0, max(E) / eps0, E[-1],
                     max(abs(Y[-1][b] - ystar(mu)[b]) for b in range(m))))
        ok &= (amp > 1.0)

    print()
    print("S7b the same pool still obeys the CONCLUSION: g -> Lambda(y*) and t^2 eps -> 4/Lambda^2")
    for name, mu_s in POOLS:
        d = res[name]
        if d['Hm']:
            continue
        MU_G = d['mu']
        ys = ystar(d['mu'])
        Lstar = KAP * Lam_star(ys, d['mu'])
        T, Y, E, TT = integrate(_norm([0.6, 0.25, 0.15]), 1e-4, 14000.0, h=0.5, tol=1e-7,
                                with_t=True)
        gend = g_fun(Y[-1], E[-1], d['mu'])
        t2e = TT[-1] ** 2 * E[-1]
        print("   %-11s Lambda(y*)=%.8f 4/Lambda^2=%.4f  g(end)=%.8f (dev %.1e)"
              % (name, Lstar, 4 / Lstar ** 2, gend, abs(gend - Lstar)))
        print("               t_end=%.3e t^2*eps=%.4f  ratio=%.4f" % (TT[-1], t2e, t2e / (4 / Lstar ** 2)))
        ok &= (abs(gend - Lstar) < 1e-5) and (0.9 < t2e / (4 / Lstar ** 2) < 1.1)

    # ------------------------------------------------------------ S8
    print()
    print("S8  how often does (H) imply (H_Lambda)?   (Monte Carlo, NOT a certificate)")
    rng4 = RNG(11)
    for K in (4, 5, 6):
        tot = hl = 0
        for _ in range(1500):
            mu = rng4.dirichlet(K)
            if mu[0] ** 2 <= sum(v * v for v in mu[1:]):
                continue
            tot += 1
            m = K - 1
            M = 0.0
            for _ in range(500):
                y = rng4.dirichlet(m)
                M = max(M, max_ratio(y, mu))
            if mu[0] > M:
                hl += 1
        print("    K=%d : of %d (H)-pools, ~%.1f%% also satisfy (H_Lambda)" % (K, tot, 100.0 * hl / max(1, tot)))

    print()
    print("=" * 78)
    print("SUMMARY")
    for name, mu_s in POOLS:
        d = res[name]
        print("  %-11s (H)=%-5s (H4)=%-5s (H_1.025)=%-5s  M_Lambda~%.6f  %s"
              % (name, d['H'], d['H4'], d['Hm'], d['Mn'],
                 ("eps_1=%.5f" % d['eps1']) if 'eps1' in d else "(H_Lambda) fails"))
    print("  (T3)_{K>=4} basin: <= (H_Lambda)  [certified eps_1; no shell, no LaSalle]")
    print("  rate constant 4/Lambda(y*)^2 : <= (H_Lambda)  [single hypothesis: (H) is automatic, Lemma B]")
    print("=" * 78)
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
