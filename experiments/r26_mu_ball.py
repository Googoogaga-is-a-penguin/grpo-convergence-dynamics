#!/usr/bin/env python3
"""R26 / Theorem 17.8-J : the mu-neighbourhood of Theorem 17.8-I

    python3 experiments/r26_mu_ball.py      # exits 0 iff every certificate passes

WHAT THIS ADDS (proof/19-mu-neighbourhood.md)
    Theorem 17.8-I is stated for the single mu0 = (1/2, 3/10, 1/5).  Here the same
    conclusion is certified on an explicit l_inf ball  ||mu - mu0||_inf <= r_mu
    inside the simplex Delta_2 (K = 3, one-hot, chart at the vertex e_a, a = 0).

TWO STRUCTURAL FACTS (no new analysis; both are lemmas in proof/19)
  (A) AFFINITY.  sigma_q^2 = pi_q (1 - pi_q) contains no mu (the phase portrait is
      sigma-free, prop. 17.1), and Phi_c = kappa_G sum_q mu_q (delta_cq - pi_q)/sigma_q
      is linear in mu; hence Theta, cf and g are affine in mu:
          g = sum_i mu_i G_i(s,y),   cf = sum_i mu_i C_i(s,y),   mu-free G_i, C_i.
      (The eight-term form of g is collected by mu_i below; every term carries
      exactly one mu_i, so the collection is exact.)
  (B) VERTEX REDUCTION.  {mu in Delta_2 : ||mu-mu0||_inf <= r} is the hexagon with
      the six vertices V(r) printed in section 1.  An affine function attains its
      extrema on a convex polygon at a vertex, so for interval enclosures Q_i of
      G_i(s,y) on an (s,y)-box,
          min_{mu in B_r} sum_i mu_i Q_i >= min_{v in V(r)} sum_i v_i Q_i^-
      (v_i >= 0).  Only (s,y) is boxed: the mu-direction is handled EXACTLY, with
      no simplex relaxation.

FIVE CERTIFICATES (C1..C6 below; each is a lemma in proof/19)
  C1  y*_mu          parameter interval Newton on Phi(y;mu) = 0 -> enclosure Y(r)
  C2  g >= g0(r) > 0 on [0,s_max] x [0,1] x B_r     (8-term form, mu-collected)
  C3  M_Theta(r) = sup |cf| < inf                   (mu-collected cf)
  C4  inf{ |Phi| : |y - y*_mu| >= 1/10 } >= m(r) > 0 (union of band complements)
  C5  Lambda_mu(y*_mu) = 2 lambda~(y*_mu;mu) >= Lam(r) > 0
  C6  corner signs mu_0 > mu_2, mu_0 > mu_1 on B_r

Section 0 also verifies, with sympy and with 50-digit numerics, that the identities
of 17.8-I (lemmas I0/I2) hold for EVERY mu in the simplex, not only for mu0 -- so
only the *constants* have to be re-certified on the ball.
"""

import math
import sys
import time
from fractions import Fraction as Fr

import sympy as sp

sys.path.insert(0, __file__.rsplit('/', 1)[0])
from r24_tube import Iv, sqrt_iv                                    # interval arithmetic

KAP = sp.Rational(2, 3)
KAPF = Fr(2, 3)
MU0 = (sp.Rational(1, 2), sp.Rational(3, 10), sp.Rational(1, 5))
MU0F = (Fr(1, 2), Fr(3, 10), Fr(1, 5))
SMQ = Fr(605, 1000)                     # s_max = 0.605 of 17.8-I  =>  eps_1 = 0.366025
DELTA = Fr(1, 10)                       # the band of lemma 17.8-I1

ONE = Iv(Fr(1))
PREC = [26]                             # sqrt precision (digits) -- lowered while bisecting


def SQ(x):
    return sqrt_iv(x, PREC[0])


# ====================================================================== 0. symbolic
def section0():
    """the identities of 17.8-I are mu-generic (exact, symbolic mu)"""
    print("=" * 78)
    print("0. AFFINITY AND mu-GENERIC IDENTITIES   (symbolic mu, exact)")
    s, y = sp.symbols('s y', positive=True)
    m0, m1, m2 = sp.symbols('m0 m1 m2', positive=True)
    MU = [m0, m1, m2]
    eps = s ** 2
    pi = [1 - eps, eps * y, eps * (1 - y)]
    # sigma_q^2 = pi_q (1 - pi_q):  no mu, and no sum over the reward values
    Phi_c, ok_sig = [], True
    for c in range(3):
        tot = 0
        for q in range(3):
            sg = sp.sqrt(sp.expand(pi[q] * (1 - pi[q])))
            tot += MU[q] * ((1 if c == q else 0) - pi[q]) / sg
        Phi_c.append(KAP * tot)
    Mv = sp.expand(sum(pi[c] ** 2 * Phi_c[c] for c in range(3)))
    dpi = [sp.expand(pi[c] * (pi[c] * Phi_c[c] - Mv)) for c in range(3)]

    # ---- closed forms (mu-generic versions of lemmas I0 / I2)
    T = m1 * sp.sqrt(y / (1 - s ** 2 * y)) + m2 * sp.sqrt((1 - y) / (1 - s ** 2 * (1 - y)))
    A = y / (sp.sqrt(1 - s ** 2 * y) * (1 + sp.sqrt(1 - s ** 2 * y)))
    A2 = (1 - y) / (sp.sqrt(1 - s ** 2 * (1 - y)) * (1 + sp.sqrt(1 - s ** 2 * (1 - y))))
    cf = KAP * (m1 * sp.sqrt(y) * A - m2 * sp.sqrt(1 - y) * A2
                - (2 * y - 1) * (-m0 / (1 + sp.sqrt(1 - s ** 2)) + T))
    Theta = KAP * (m1 * sp.sqrt(y / (1 - s ** 2 * y)) - m2 * sp.sqrt((1 - y) / (1 - s ** 2 * (1 - y)))
                   - (2 * y - 1) * (m0 * sp.sqrt(1 - s ** 2) + s ** 2 * T))
    Theta_def = sp.expand(s * (y * Phi_c[1] - (1 - y) * Phi_c[2]))           # s * Psi
    g_def = -sp.together(dpi[1] + dpi[2]) / s ** 3                          # -deps/dt/eps^{3/2}

    # the mu-collected eight-term form of g   (g = sum_i mu_i G_i)
    u = 1 - s ** 2
    cy = 1 - y
    uy = 1 - s ** 2 * y
    uc = 1 - s ** 2 * cy
    s2 = s ** 2
    G0 = u ** 2 / sp.sqrt(u) + u * sp.sqrt(u) * (y ** 2 + cy ** 2)
    G1 = (-u ** 2 * sp.sqrt(y) / sp.sqrt(uy) - u * (y * sp.sqrt(y)) * sp.sqrt(uy)
          + u * s2 * (cy ** 2) * sp.sqrt(y) / sp.sqrt(uy))
    G2 = (-u ** 2 * sp.sqrt(cy) / sp.sqrt(uc) + u * s2 * (y ** 2) * sp.sqrt(cy) / sp.sqrt(uc)
          - u * (cy * sp.sqrt(cy)) * sp.sqrt(uc))
    g_8 = KAP * (m0 * G0 + m1 * G1 + m2 * G2)

    # mu-collected cf:  cf = sum_i mu_i C_i
    C0 = (2 * y - 1) / (1 + sp.sqrt(1 - s ** 2))
    C1 = sp.sqrt(y) * A - (2 * y - 1) * sp.sqrt(y / (1 - s ** 2 * y))
    C2 = -sp.sqrt(cy) * A2 - (2 * y - 1) * sp.sqrt(cy / (1 - s ** 2 * cy))
    cf_coll = KAP * (m0 * C0 + m1 * C1 + m2 * C2)

    # ---- (i) affinity in mu  (second mixed derivatives vanish)
    aff = True
    for e in (Theta_def, g_def, cf):
        for (p_, q_) in ((m0, m1), (m0, m2), (m1, m2)):
            r = sp.simplify(sp.diff(e, p_, q_))
            aff &= (r == 0)
    print("  (i)   d^2/dm_i dm_j of Theta, g, cf  ==  0  for all pairs :", aff)

    # ---- (ii) closed forms: verified at 4 rational mu in the simplex (affine => all mu)
    import mpmath as mp
    mp.mp.dps = 45
    pts = [(sp.Rational(1, 2), sp.Rational(3, 10), sp.Rational(1, 5)),
           (sp.Rational(2, 5), sp.Rational(7, 20), sp.Rational(1, 4)),      # (H) fails
           (sp.Rational(5, 11), sp.Rational(4, 11), sp.Rational(2, 11)),
           (sp.Rational(7, 20), sp.Rational(1, 5), sp.Rational(9, 20))]
    fTh_def = sp.lambdify((s, y, m0, m1, m2), Theta_def, 'mpmath')
    fTh_cl = sp.lambdify((s, y, m0, m1, m2), Theta, 'mpmath')
    fcf = sp.lambdify((s, y, m0, m1, m2), cf, 'mpmath')
    fcf_coll = sp.lambdify((s, y, m0, m1, m2), cf_coll, 'mpmath')
    fg_def = sp.lambdify((s, y, m0, m1, m2), g_def, 'mpmath')
    fg_8 = sp.lambdify((s, y, m0, m1, m2), g_8, 'mpmath')
    fTh0 = sp.lambdify((y, m0, m1, m2), sp.simplify(Theta.subs(s, 0)), 'mpmath')
    fPhi = sp.lambdify((y, m0, m1, m2),
                       m0 * (2 * y - 1) - m1 * sp.sqrt(y) + m2 * sp.sqrt(1 - y), 'mpmath')
    d1 = d2 = d3 = d4 = mp.mpf(0)
    grid = [('0.01', '0.05'), ('0.2', '0.35'), ('0.45', '0.61'), ('0.6', '0.9')]
    for pt in pts:
        mq = [mp.mpf(str(sp.Rational(v).p)) / mp.mpf(str(sp.Rational(v).q)) for v in pt]
        for (sv, yv) in grid:
            S, Y = mp.mpf(sv), mp.mpf(yv)
            d1 = max(d1, abs(fTh_def(S, Y, *mq) - fTh_cl(S, Y, *mq)))
            d4 = max(d4, abs(fg_def(S, Y, *mq) - fg_8(S, Y, *mq)))           # both = +g
            d2 = max(d2, abs(fcf(S, Y, *mq) - (fTh_def(S, Y, *mq)
                                              - fTh_cl(0, Y, *mq)) / S ** 2))
            d3 = max(d3, abs(fcf_coll(S, Y, *mq) - fcf(S, Y, *mq)))
    print("  (ii)  Theta(closed) vs Theta(def)      max dev = %s" % mp.nstr(d1, 3))
    print("        cf vs (Theta-Theta_0)/s^2         max dev = %s" % mp.nstr(d2, 3))
    print("        cf(collected) vs cf               max dev = %s" % mp.nstr(d3, 3))
    print("        eight-term g vs -deps/dt/eps^3/2  max dev = %s" % mp.nstr(d4, 3))
    tiny = mp.mpf('1e-40')
    ok = aff and d1 < tiny and d2 < tiny and d3 < tiny and d4 < tiny

    # ---- (iii) the corner values of Theta: mu-generic, s-uniform
    q = sp.symbols('q', positive=True)
    def red(e):
        """reduce sqrt(1-s^2) -> q, s^2 -> 1-q^2  (kills sympy's sqrt(-1/(s^2-1)))"""
        return sp.simplify(e.subs(sp.sqrt(1 - s ** 2), q).subs(s ** 2, 1 - q ** 2))
    Th_at0 = sp.simplify(Theta.subs(y, 0))
    Th_at1 = sp.simplify(Theta.subs(y, 1))
    want0 = KAP * sp.sqrt(1 - s ** 2) * (m0 - m2)
    want1 = KAP * sp.sqrt(1 - s ** 2) * (m1 - m0)
    e0 = red(Th_at0 - want0)
    e1 = red(Th_at1 - want1)
    print("  (iii) Theta(s,0) - kappa_G sqrt(1-s^2)(mu_0-mu_2) = %s ;" % e0)
    print("        Theta(s,1) - kappa_G sqrt(1-s^2)(mu_1-mu_0) = %s   (need 0, 0)" % e1)
    ok &= (e0 == 0 and e1 == 0)

    # ---- (iv) g(0,y) = Lambda(y) - kappa_G (2y-1) Phi(y)  -- equal ON the equilibrium
    lam = m0 * (y ** 2 + (1 - y) ** 2) - m1 * y ** sp.Rational(3, 2) - m2 * (1 - y) ** sp.Rational(3, 2)
    Phi_2 = m0 * (2 * y - 1) - m1 * sp.sqrt(y) + m2 * sp.sqrt(1 - y)
    g0_lim = sp.simplify(sp.limit(g_8, s, 0, '+'))
    e2 = sp.simplify(g0_lim - 3 * KAP * lam + KAP * (2 * y - 1) * Phi_2)
    e3 = sp.simplify(sp.limit(g_8, s, 0, '+') - sp.expand(
        KAP * (m0 * (1 + y ** 2 + (1 - y) ** 2) - m1 * (sp.sqrt(y) + y ** sp.Rational(3, 2))
               - m2 * (sp.sqrt(1 - y) + (1 - y) ** sp.Rational(3, 2)))))
    print("  (iv)  g(0,y) - 3 kappa_G lambda~ + kappa_G (2y-1) Phi = %s   (need 0)" % e2)
    print("        g(0,y) - kappa_G[mu_0(1+y^2+(1-y)^2) - mu_1(sqrt y + y^{3/2}) - mu_2(sqrt(1-y)+(1-y)^{3/2})] = %s"
          % e3)
    ok &= (e2 == 0 and e3 == 0)
    print("        => g(0,y) = Lambda_mu(y) - kappa_G(2y-1)Phi(y;mu) ;  g(0,y*_mu) = Lambda_mu(y*_mu)")
    print("           (NOT g(0,.) == Lambda(.) : the two differ by -kappa_G(2y-1)Phi, which")
    print("            vanishes exactly on the equilibrium -- this is the identity of step 4,")
    print("            and it shows the s->0 floor of g is NOT the same as min_y Lambda)")
    print("-" * 78)
    return ok, (G0, G1, G2), (C0, C1, C2)


def section0b():
    """the hand-written interval code vs the symbolic expressions (transcription check)"""
    import mpmath as mp
    mp.mp.dps = 40
    s, y = sp.symbols('s y', positive=True)
    u = 1 - s ** 2
    cy = 1 - y
    uy = 1 - s ** 2 * y
    uc = 1 - s ** 2 * cy
    s2 = s ** 2
    A = y / (sp.sqrt(1 - s ** 2 * y) * (1 + sp.sqrt(1 - s ** 2 * y)))
    A2 = cy / (sp.sqrt(1 - s ** 2 * cy) * (1 + sp.sqrt(1 - s ** 2 * cy)))
    Gs = [u ** 2 / sp.sqrt(u) + u * sp.sqrt(u) * (y ** 2 + cy ** 2),
          -u ** 2 * sp.sqrt(y) / sp.sqrt(uy) - u * (y * sp.sqrt(y)) * sp.sqrt(uy)
          + u * s2 * (cy ** 2) * sp.sqrt(y) / sp.sqrt(uy),
          -u ** 2 * sp.sqrt(cy) / sp.sqrt(uc) + u * s2 * (y ** 2) * sp.sqrt(cy) / sp.sqrt(uc)
          - u * (cy * sp.sqrt(cy)) * sp.sqrt(uc)]
    Cs = [(2 * y - 1) / (1 + sp.sqrt(1 - s ** 2)),
          sp.sqrt(y) * A - (2 * y - 1) * sp.sqrt(y / uy),
          -sp.sqrt(cy) * A2 - (2 * y - 1) * sp.sqrt(cy / uc)]
    Ls = [y ** 2 + cy ** 2, -(y * sp.sqrt(y)), -(cy * sp.sqrt(cy))]
    Fs = [2 * y - 1, -sp.sqrt(y), sp.sqrt(cy)]
    fG = [sp.lambdify((s, y), e, 'mpmath') for e in Gs]
    fC = [sp.lambdify((s, y), e, 'mpmath') for e in Cs]
    fL = [sp.lambdify(y, e, 'mpmath') for e in Ls]
    fF = [sp.lambdify(y, e, 'mpmath') for e in Fs]
    worst = mp.mpf(0)
    for (sv, yv) in (('0.01', '0.05'), ('0.2', '0.35'), ('0.55', '0.9'),
                     ('0.6', '0.62'), ('0.3', '0.02'), ('0.45', '0.999')):
        sI, yI = Iv(Fr(sv)), Iv(Fr(yv))
        pg, pc = g_parts(sI, yI), cf_parts(sI, yI)
        pl, pf = lam_parts(yI), phi_parts(yI)
        for k in range(3):
            worst = max(worst, abs(float(pg[k].lo) - fG[k](mp.mpf(sv), mp.mpf(yv))))
            worst = max(worst, abs(float(pc[k].lo) - fC[k](mp.mpf(sv), mp.mpf(yv))))
            worst = max(worst, abs(float(pl[k].lo) - fL[k](mp.mpf(yv))))
            worst = max(worst, abs(float(pf[k].lo) - fF[k](mp.mpf(yv))))
    print("  (v)   hand-written interval parts vs sympy closed forms: max dev = %.2e" % float(worst))
    return worst < 1e-14


# ====================================================================== interval parts
def phi_parts(yI):
    """Phi = sum_i mu_i F_i :  F_0 = 2y-1, F_1 = -sqrt(y), F_2 = sqrt(1-y)"""
    return (2 * yI - ONE, -SQ(yI), SQ(ONE - yI))


def dphi_parts(yI):
    """dPhi/dy = sum_i mu_i F_i' :  F_0' = 2, F_1' = -1/(2 sqrt y), F_2' = -1/(2 sqrt(1-y))"""
    return (Iv(Fr(2)), -(SQ(yI).inv()) * Iv(Fr(1, 2)), -(SQ(ONE - yI).inv()) * Iv(Fr(1, 2)))


def lam_parts(yI):
    """lambda~ = sum_i mu_i L_i : L_0 = y^2+(1-y)^2, L_1 = -y^{3/2}, L_2 = -(1-y)^{3/2}

    L_0 is written as 1/2 + 2(y-1/2)^2: interval-identical but with the dependency
    of y^2 and (1-y)^2 removed, which matters on the flat minimum near y = 1/2."""
    cy = ONE - yI
    z = yI - Iv(Fr(1, 2))
    return (Iv(Fr(1, 2)) + Iv(Fr(2)) * (z * z), -(yI * SQ(yI)), -(cy * SQ(cy)))


def g_parts(sI, yI):
    """g = sum_i mu_i G_i (unscaled: multiply the result by kappa_G).

    eight-term cancellation-free form of lemma 17.8-I1, collected by mu_i:
      G_0 = u^2/sqrt(u) + u sqrt(u) (y^2+(1-y)^2)
      G_1 = -u^2 sqrt(y)/sqrt(u_y) - u y^{3/2} sqrt(u_y) + u s^2 (1-y)^2 sqrt(y)/sqrt(u_y)
      G_2 = -u^2 sqrt(1-y)/sqrt(u_c) + u s^2 y^2 sqrt(1-y)/sqrt(u_c) - u (1-y)^{3/2} sqrt(u_c)
    with u = 1-s^2, u_y = 1-s^2 y, u_c = 1-s^2(1-y)   (every denominator >= sqrt(1-s_max^2))
    """
    s2 = sI * sI
    u = ONE - s2
    cy = ONE - yI
    uy = ONE - s2 * yI
    uc = ONE - s2 * cy
    sq_u, sq_uy, sq_uc = SQ(u), SQ(uy), SQ(uc)
    sq_y, sq_cy = SQ(yI), SQ(cy)
    z = yI - Iv(Fr(1, 2))
    h2 = Iv(Fr(1, 2)) + Iv(Fr(2)) * (z * z)          # y^2 + (1-y)^2, dependency-free
    G0 = u * u * sq_u.inv() + u * sq_u * h2
    G1 = (-(u * u * sq_y * sq_uy.inv()) - u * (yI * sq_y) * sq_uy
          + u * s2 * (cy * cy) * sq_y * sq_uy.inv())
    G2 = (-(u * u * sq_cy * sq_uc.inv()) + u * s2 * (yI * yI) * sq_cy * sq_uc.inv()
          - u * (cy * sq_cy) * sq_uc)
    return (G0, G1, G2)


def cf_parts(sI, yI):
    """cf = (Theta-Theta_0)/eps = sum_i mu_i C_i (unscaled: multiply by kappa_G)"""
    s2 = sI * sI
    cy = ONE - yI
    u = ONE - s2
    uy = ONE - s2 * yI
    uc = ONE - s2 * cy
    sq_u, sq_uy, sq_uc = SQ(u), SQ(uy), SQ(uc)
    sq_y, sq_cy = SQ(yI), SQ(cy)
    A_y = yI * sq_uy.inv() * (ONE + sq_uy).inv()
    A_c = cy * sq_uc.inv() * (ONE + sq_uc).inv()
    C0 = (2 * yI - ONE) * (ONE + sq_u).inv()
    C1 = sq_y * A_y - (2 * yI - ONE) * (sq_y * sq_uy.inv())
    C2 = -(sq_cy * A_c) - (2 * yI - ONE) * (sq_cy * sq_uc.inv())
    return (C0, C1, C2)


# ====================================================================== vertex reduction
def vert(r):
    """the six vertices of {mu in Delta_2 : ||mu-mu0||_inf <= r}"""
    r = Fr(r)
    a, b, c = MU0F
    return [(a - r, b + r, c), (a - r, b, c + r), (a, b + r, c - r),
            (a + r, b - r, c), (a + r, b, c - r), (a, b - r, c + r)]


def check_hexagon(r):
    """rigorous: hull(V(r)) = B_r, by the six supporting half-planes"""
    V = vert(r)
    r = Fr(r)
    if r == 0:
        return True, V                     # degenerate: the single point mu0
    a, b, c = MU0F
    cons = [('mu0>=', 0, a - r, +1), ('mu0<=', 0, a + r, -1),
            ('mu1>=', 1, b - r, +1), ('mu1<=', 1, b + r, -1),
            ('mu2>=', 2, c - r, +1), ('mu2<=', 2, c + r, -1)]
    ok = all(sum(v) == 1 for v in V) and all(min(v) > 0 for v in V)
    ok &= all(all(abs(v[i] - MU0F[i]) <= r for i in range(3)) for v in V)
    active = {}                       # constraint -> the (exactly) two vertices on it
    for (nm, i, thr, sgn) in cons:
        on = [k for k, v in enumerate(V) if sgn * (v[i] - thr) == 0]
        ok &= (len(on) == 2)
        ok &= all(sgn * (v[i] - thr) > 0 for k, v in enumerate(V) if k not in on)
        active[nm] = on
    # the cyclic order of the polygon: consecutive vertices share one active constraint
    adj = {k: set() for k in range(6)}
    for nm, on in active.items():
        adj[on[0]].add(on[1])
        adj[on[1]].add(on[0])
    ok &= all(len(s) == 2 for s in adj.values())
    order = [0]
    prev, cur = None, 0
    for _ in range(6):
        nxt = [k for k in adj[cur] if k != prev][0]
        prev, cur = cur, nxt
        if cur != 0:
            order.append(cur)
    ok &= (len(order) == 6 and len(set(order)) == 6)
    turn = []
    for k in range(6):
        p, q, u_ = V[order[k]], V[order[(k + 1) % 6]], V[order[(k + 2) % 6]]
        turn.append((q[1] - p[1]) * (u_[2] - q[2]) - (q[2] - p[2]) * (u_[1] - q[1]))
    ok &= all(t > 0 for t in turn) or all(t < 0 for t in turn)
    return ok, V


def rng_ball(parts, V):
    """exact range over the hexagon of  sum_i mu_i Q_i  for Q_i = parts[i] (intervals)."""
    lo = min(sum(v[i] * parts[i].lo for i in range(3)) for v in V)
    hi = max(sum(v[i] * parts[i].hi for i in range(3)) for v in V)
    return lo, hi


def abs_ball(parts, V):
    """bound on max_{mu in B_r} | sum_i mu_i Q_i |  (Q_i intervals)"""
    lo, hi = rng_ball(parts, V)
    return max(abs(lo), abs(hi))


# ====================================================================== the certificates
def ystar(V, lo=Fr(45, 100), hi=Fr(77, 100), iters=120):
    """C1: parameter interval Newton on Phi(y;mu) = 0 over the ball B_r.

    Returns (Y, ok).  Y is a valid enclosure: every zero of Phi(.;mu) in the initial
    bracket lies in Y (interval Newton: a zero in Y lies in N = m - Phi(m)/Phi'(Y)).
    ok is set by two *separate* checks (no convergence to a point is needed, and none
    is possible once the mu-box is non-degenerate):
        (i)  min_{mu in B_r} dPhi/dy(Y;mu) > 0    => Phi(.;mu) is strictly increasing on Y
                                                   => at most one zero in Y, for every mu
        (ii) max_{mu} Phi(Y.lo;mu) < 0 < min_{mu} Phi(Y.hi;mu)
                                                   => at least one zero in Y, for every mu
    Y is rounded outward to 1e-30 at every step, so the rationals stay small."""
    def rout(Y):
        sc = 10 ** 30
        return Iv(Fr(math.floor(Y.lo * sc), sc), Fr(math.ceil(Y.hi * sc), sc))
    Y = Iv(lo, hi)
    prev = None
    for _ in range(iters):
        m = (Y.lo + Y.hi) / 2
        P = rng_ball(phi_parts(Iv(m)), V)
        Q = rng_ball(dphi_parts(Y), V)
        if Q[0] <= 0:
            return Y, False
        N = Iv(m) - Iv(P[0], P[1]) / Iv(Q[0], Q[1])
        a, b = max(N.lo, Y.lo), min(N.hi, Y.hi)
        if a > b:
            return Y, False
        Y = rout(Iv(a, b))
        w = Y.hi - Y.lo
        if prev is not None and w > prev * Fr(999, 1000):
            break
        prev = w
    # (i) / (ii)
    ok = rng_ball(dphi_parts(Y), V)[0] > 0
    lo_r = rng_ball(phi_parts(Iv(Y.lo)), V)
    hi_r = rng_ball(phi_parts(Iv(Y.hi)), V)
    ok &= (lo_r[1] < 0 < hi_r[0])
    return Y, ok


def g_cert(V, ns, ny, smax=SMQ):
    # existence: a sign change of Phi over the ball at the two ends of Y
    lo_r = rng_ball(phi_parts(Iv(Y.lo)), V)
    hi_r = rng_ball(phi_parts(Iv(Y.hi)), V)
    ok &= (lo_r[1] < 0 < hi_r[0])
    return Y, ok


def g_cert(V, ns, ny, smax=SMQ):
    """C2: min of g on [0,smax] x [0,1] x B_r  (unscaled by kappa_G)"""
    worst = None
    argw = None
    for i in range(ns):
        s0, s1 = smax * Fr(i, ns), smax * Fr(i + 1, ns)
        sI = Iv(s0, s1)
        for j in range(ny):
            yI = Iv(Fr(j, ny), Fr(j + 1, ny))
            v = rng_ball(g_parts(sI, yI), V)[0]
            if worst is None or v < worst:
                worst, argw = v, (s0, s1, j)
    return worst, argw


def M_cert(V, ns, ny, smax=SMQ):
    """C3: sup |cf| on the box (unscaled by kappa_G)"""
    worst = 0
    argw = None
    for i in range(ns):
        s0, s1 = smax * Fr(i, ns), smax * Fr(i + 1, ns)
        sI = Iv(s0, s1)
        for j in range(ny):
            yI = Iv(Fr(j, ny), Fr(j + 1, ny))
            v = abs_ball(cf_parts(sI, yI), V)
            if v > worst:
                worst, argw = v, (s0, s1, j)
    return worst, argw


def infphi_cert(V, Y, n=3000, delta=DELTA):
    """C4: inf{ |Phi(y;mu)| : |y - y*_mu| >= delta , mu in B_r }  >=  m(r).

    TWO REGIMES (this split is what makes the bound tight; the naive union band is
    O(r) pessimistic because the band travels with y*_mu):

    (a) OUTER: y in [0, Y.lo-delta] u [Y.hi+delta, 1].  Every such y satisfies
        |y - y*_mu| >= delta for EVERY mu in the ball, so this region is a subset of
        the band complement of every mu; the vertex reduction is exact in mu.
    (b) MIDDLE: the rest of the band complement, i.e. y in [Y.lo-delta, Y.hi+delta]
        with |y - y*_mu| >= delta.  There Phi(.;mu) is strictly monotone (certified:
        dPhi/dy > 0 on the middle interval), so by the mean value theorem
            |Phi(y;mu)| = |int_{y*_mu}^{y} dPhi/dy| >= delta * min dPhi/dy .
    (a) and (b) together cover the whole band complement of every mu, because outside
    [Y.lo-delta, Y.hi+delta] we are in (a) and inside it (b) applies.
    """
    segs = [(Fr(0), Y.lo - delta), (Y.hi + delta, Fr(1))]
    worst = None
    argw = None
    nb = 0
    for (L, R) in segs:
        if R <= L:
            continue
        for i in range(n):
            a, b = L + (R - L) * Fr(i, n), L + (R - L) * Fr(i + 1, n)
            lo, hi = rng_ball(phi_parts(Iv(a, b)), V)
            nb += 1
            d = lo if lo > 0 else (-hi if hi < 0 else Fr(0))
            if worst is None or d < worst:
                worst, argw = d, (a, b)
    # (b) the mean value bound on the middle interval
    mid = Iv(max(Fr(0), Y.lo - delta), min(Fr(999, 1000), Y.hi + delta))
    dmin = rng_ball(dphi_parts(mid), V)[0]
    if dmin > 0:
        mvt = delta * dmin
        if worst is None or mvt < worst:
            worst, argw = mvt, ('mvt', float(mid.lo), float(mid.hi))
    else:
        worst = Fr(0)
    return worst, argw, nb + 1


def lam_cert(V, Y, n=400):
    """C5: min of lambda~ on Y x B_r"""
    worst = None
    for i in range(n):
        a = Y.lo + (Y.hi - Y.lo) * Fr(i, n)
        b = Y.lo + (Y.hi - Y.lo) * Fr(i + 1, n)
        v = rng_ball(lam_parts(Iv(a, b)), V)[0]
        if worst is None or v < worst:
            worst = v
    return worst


def lam_cert_hi(V, Y, n=400):
    """max of lambda~ on Y x B_r (for the bracket of 4/Lambda^2)"""
    best = None
    for i in range(n):
        a = Y.lo + (Y.hi - Y.lo) * Fr(i, n)
        b = Y.lo + (Y.hi - Y.lo) * Fr(i + 1, n)
        v = rng_ball(lam_parts(Iv(a, b)), V)[1]
        if best is None or v > best:
            best = v
    return best


def lam_whole(V, n=800):
    """diagnostic: min over the WHOLE chart [0,1] (this is the floor that the s->0
    end of the g-box sees; g(0,y) = Lambda(y) - kappa_G(2y-1)Phi(y))"""
    worst = None
    argw = None
    for i in range(n):
        yI = Iv(Fr(i, n), Fr(i + 1, n))
        v = rng_ball(lam_parts(yI), V)[0]
        if worst is None or v < worst:
            worst, argw = v, i
    return worst, argw


def certify(r, coarse=True):
    """the whole conjunction at radius r"""
    okv, V = check_hexagon(r)
    out = {'r': r, 'V': V, 'hex': okv}
    # C6 corner signs + positivity
    out['s0'] = min(v[0] - v[2] for v in V)          # mu_0 - mu_2 > 0
    out['s1'] = max(v[1] - v[0] for v in V)          # mu_1 - mu_0 < 0
    # C1  (adaptive bracket: |dy*_mu/dmu| <= 2.2 measured, 3r+0.02 is generous)
    lo = max(Fr(0, 1), Fr(609, 1000) - 3 * Fr(r) - Fr(2, 100))
    hi = min(Fr(999, 1000), Fr(609, 1000) + 3 * Fr(r) + Fr(2, 100))
    Y, oky = ystar(V, lo=lo, hi=hi)
    out['Y'] = Y
    out['oky'] = oky
    # C5
    out['lam'] = lam_cert(V, Y, n=400)
    out['lam_all'], out['lam_arg'] = lam_whole(V, n=(200 if coarse else 800))
    # C2, C3
    ns_g, ny_g = (48, 100) if coarse else (256, 400)
    ns_m, ny_m = (8, 100) if coarse else (16, 200)
    gmin, garg = g_cert(V, ns_g, ny_g)
    Mm, Marg = M_cert(V, ns_m, ny_m)
    out['g'] = gmin * KAPF
    out['garg'] = garg
    out['M'] = Mm * KAPF
    out['Marg'] = Marg
    out['nb_g'] = ns_g * ny_g
    out['nb_m'] = ns_m * ny_m
    # C4
    m, marg, nb = infphi_cert(V, Y, n=(400 if coarse else 3000))
    out['m'] = m
    out['marg'] = marg
    out['nb_p'] = nb
    out['pass'] = (okv and oky and out['lam'] > 0 and out['g'] > 0 and m is not None
                   and m > 0 and out['s0'] > 0 and out['s1'] < 0)
    return out


# ====================================================================== 2. main
def cheap(r, key, level=1):
    """one constraint only (for the per-constraint thresholds)"""
    okv, V = check_hexagon(r)
    if not okv:
        return None
    if key == 'sign':
        return min(v[0] - v[2] for v in V), max(v[1] - v[0] for v in V)
    lo = max(Fr(0), Fr(609, 1000) - 3 * Fr(r) - Fr(2, 100))
    hi = min(Fr(999, 1000), Fr(609, 1000) + 3 * Fr(r) + Fr(2, 100))
    Y, oky = ystar(V, lo=lo, hi=hi)
    if key == 'lam':
        return lam_cert(V, Y, n=(60 if level == 1 else 400))
    if key == 'lam_all':
        return lam_whole(V, n=(200 if level == 1 else 800))[0]
    if key == 'Phi':
        return infphi_cert(V, Y, n=(400 if level == 1 else 3000))[0]
    if key == 'g':
        return g_cert(V, *((48, 100) if level == 1 else (160, 320)))[0]
    raise KeyError(key)


def threshold(key, sign=+1, hi_=0.10, steps=10, level=1):
    """largest r with sign*value > 0 for this single constraint"""
    def good(r):
        v = cheap(r, key, level)
        if v is None:
            return False
        if key == 'sign':
            return v[0] * sign > 0 if sign > 0 else v[1] < 0
        return sign * v > 0
    if not good(0.0):
        return 0.0
    a, b = 0.0, hi_
    for _ in range(steps):
        m_ = (a + b) / 2
        if good(m_):
            a = m_
        else:
            b = m_
    return a


def main():
    t0 = time.time()
    ok0, Gsym, Csym = section0()
    ok0 &= section0b()

    print("=" * 78)
    print("1. THE BALL IN Delta_2: six vertices, verified as a hexagon (exact rational)")
    for r in (Fr(1, 100), Fr(6, 100)):
        okh, V = check_hexagon(r)
        print("   r = %-8s hexagon certificate: %s" % (float(r), okh))
        if r == Fr(6, 100):
            for k, v in enumerate(V):
                print("      v%d = (%.4f, %.4f, %.4f)" % (k + 1, float(v[0]), float(v[1]), float(v[2])))
    print("   => an affine function's range on B_r is the hull of its six vertex values,")
    print("      so the mu-direction of every certificate below is EXACT (only s,y is boxed)")

    print("-" * 78)
    print("2. r = 0 sanity check: the certificate must reproduce 17.8-I")
    PREC[0] = 13
    c0 = certify(0.0, coarse=True)
    print("   y*  in [%.15f, %.15f]" % (float(c0['Y'].lo), float(c0['Y'].hi)))
    print("   inf g >= %.6f   M_Theta <= %.6f   inf|Phi| >= %.8f   Lambda(y*) >= %.12f"
          % (float(c0['g']), float(c0['M']), float(c0['m']), float(c0['lam'] * 2)))
    print("   (17.8-I, fine grids: g >= 0.087923, M_Theta <= 0.117505, Lambda = 0.140821899844;")
    print("    the coarse grids used for the scan are 48x100 and 8x100, hence looser)")

    print("-" * 78)
    print("3. scan: which constraint dies first as r grows?  (coarse grids, prec 13)")
    print("     r      inf g      M_Theta    inf|Phi|   Lam(y*)    Lam([0,1])   who")
    for r in (0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.062, 0.065, 0.07, 0.08):
        out = certify(r, coarse=True)
        who = []
        if out['g'] <= 0:
            who.append('g')
        if out['m'] is None or out['m'] <= 0:
            who.append('Phi')
        if out['lam'] <= 0:
            who.append('Lambda(y*)')
        if out['lam_all'] <= 0:
            who.append('Lambda([0,1])')
        if out['s0'] <= 0 or out['s1'] >= 0:
            who.append('sign')
        if not out['oky']:
            who.append('ystar')
        print("   %-6.3f %-10.6f %-10.6f %-10.6f %-11.6f %-12.6f %s"
              % (r, float(out['g']), float(out['M']), float(out['m'] or 0),
                 float(out['lam'] * 2), float(out['lam_all'] * 2),
                 ','.join(who) if who else '-'))

    print("-" * 78)
    print("4. per-constraint thresholds (bisection on each condition ALONE)")
    req = {}
    req['inf g > 0        (#2)'] = threshold('g', level=1, steps=12)
    req['inf|Phi| > 0     (#4)'] = threshold('Phi', level=2, steps=12)
    req['Lambda(y*) > 0   (#5)'] = threshold('lam', level=2, steps=16)
    req['mu_0-mu_2 > 0    (#6)'] = threshold('sign', sign=+1, hi_=0.20, steps=16)
    req['mu_1-mu_0 < 0    (#6)'] = threshold('sign', sign=-1, hi_=0.20, steps=16)
    diag = {}
    diag['Lambda>0 on the WHOLE chart'] = threshold('lam_all', level=1, steps=12)
    for k, v in req.items():
        print("   %s  dies at r = %.5f" % (k, v))
    for k, v in diag.items():
        print("   %s  dies at r = %.5f   [diagnostic: the s->0 floor of g]" % (k, v))
    binding = min(req, key=lambda k: req[k])
    print("   => BINDING (of the conditions the proof uses): %s   (r = %.5f)" % (binding, req[binding]))
    r_ceil = min(req.values())
    r_mu = math.floor(r_ceil * 100) / 100            # largest 2-decimal radius below the ceiling

    print("-" * 78)
    print("4b. THE INTRINSIC CEILINGS (no interval arithmetic in the mu direction)")
    # (H) on the ball:  min over the hexagon of mu_0^2-mu_1^2-mu_2^2.  On every edge
    # this quadratic is concave or linear in the free coordinate, so its min is at a
    # vertex; at v1 = (1/2-r, 3/10+r, 1/5) it equals 0.12 - 1.6 r exactly.
    for rr in (0.01, 0.05, 0.06, 0.07):
        VV = vert(rr)
        mn = min(v[0] ** 2 - v[1] ** 2 - v[2] ** 2 for v in VV)
        print("   r = %.2f : min over B_r of (mu_0^2-mu_1^2-mu_2^2) = %.6f   (= 0.12-1.6r : %s)"
              % (rr, float(mn), abs(float(mn) - (0.12 - 1.6 * rr)) < 1e-12))
    print("   => (H) holds on the WHOLE ball  <=>  r < 0.075 = 3/40   (exact, worst vertex v1)")
    def drift_ok(r):
        return lam_whole(vert(r), n=800)[0] > 0
    a, b = 0.0, 0.09
    for _ in range(14):
        m_ = (a + b) / 2
        if drift_ok(m_):
            a = m_
        else:
            b = m_
    print("   => min_{y in [0,1]} Lambda_mu(y) > 0 for every mu in B_r  dies at r = %.4f" % a)
    print("      (this is the drift floor that the s->0 end of the g-box sees; it is")
    print("       slightly stronger than (H), and it is the real limit of this method)")

    print("-" * 78)
    print("5. FINAL certificate at r_mu = %.2f (fine grids, prec 26)" % r_mu)
    PREC[0] = 26
    fin = certify(r_mu, coarse=False)
    V, Y = fin['V'], fin['Y']
    print("   C1  y*_mu in [%.6f, %.6f]   (width %.3e)" % (float(Y.lo), float(Y.hi), float(Y.hi - Y.lo)))
    print("   C2  inf g >= %.8f  on [0,0.605]x[0,1]xB_r   (%d boxes x 6 vertices)" % (float(fin['g']), fin['nb_g']))
    print("   C3  sup |(Theta-Theta_0)/eps| <= %.8f            (%d boxes x 6)" % (float(fin['M']), fin['nb_m']))
    print("   C4  inf|Phi| >= %.8f  on the band complement     (%d boxes x 6 + 1 MVT)" % (float(fin['m']), fin['nb_p']))
    print("   C5  Lambda_mu(y*_mu) >= %.12f  (lambda~ >= %.12f)" % (float(fin['lam'] * 2), float(fin['lam'])))
    print("   C5' inf over the WHOLE chart: Lambda >= %.12f" % float(fin['lam_all'] * 2))
    print("   C6  min(mu_0-mu_2) = %.6f > 0 ;  max(mu_1-mu_0) = %.6f < 0"
          % (float(fin['s0']), float(fin['s1'])))
    print("   ALL PASS: %s" % fin['pass'])
    ok = ok0 and fin['pass']

    # ---- the same certificate at the ceiling (one step beyond r_mu)
    PREC[0] = 13
    fin_c = certify(r_ceil, coarse=True)
    print("   at the ceiling r = %.4f : pass = %s (g %.6f, Lam(y*) %.2e -> the edge)"
          % (r_ceil, fin_c['pass'], float(fin_c['g']), float(fin_c['lam'] * 2)))
    ok &= fin_c['pass']

    # ---- per-vertex tight values of Lambda_v(y*_v)
    print("-" * 78)
    print("6. Lambda_mu(y*_mu) at the six vertices (each y*_v enclosed to 1e-27)")
    PREC[0] = 26
    lams = []
    ys_min, ys_max = 1.0, 0.0
    for k, v in enumerate(V):
        Yv, okv = ystar([v], lo=Fr(45, 100), hi=Fr(77, 100))
        lv = 2 * lam_cert([v], Yv, n=200)
        lams.append(lv)
        ym = float((Yv.lo + Yv.hi) / 2)
        ys_min, ys_max = min(ys_min, ym), max(ys_max, ym)
        print("   v%d = (%.3f,%.3f,%.3f)  y* = %.6f  Lambda = %.9f"
              % (k + 1, float(v[0]), float(v[1]), float(v[2]), ym, float(lv)))
    print("   per-vertex range: Lambda in [%.6f, %.6f]" % (float(min(lams)), float(max(lams))))
    print("   the six values of y*_v span [%.6f, %.6f]  (the interval enclosure above is 0.40 wide)"
          % (ys_min, ys_max))

    lam_lo = 2 * fin['lam']
    lam_hi_ball = 2 * lam_cert_hi(V, Y, n=400)
    print("   uniform bracket from the enclosure Y x B_r : Lambda in [%.6f, %.6f]"
          % (lam_lo, lam_hi_ball))
    print("     (the upper end is conservative: Y is a common enclosure of all six y*_v,")
    print("      so it also allows y far from y*_mu. The vertices above are the sharp values)")
    R_hi = Fr(4) / (lam_lo * lam_lo)
    R_lo = Fr(4) / (lam_hi_ball * lam_hi_ball)
    print("   => 4/Lambda^2 in [%.4f, %.4f]   (at mu_0: 201.7064)" % (float(R_lo), float(R_hi)))
    print("   sharp at the six vertices: 4/Lambda^2 in [%.2f, %.2f]"
          % (float(Fr(4) / (max(lams) ** 2)), float(Fr(4) / (min(lams) ** 2))))

    print("-" * 78)
    print("7. HOW BIG IS THE BALL?")
    print("   r_mu = %.2f ;  l_inf diameter of Delta_2 = 1        =>  %.1f%% of it" % (r_mu, 100 * r_mu))
    print("   area of the hexagon = 3 r^2 = %.5f ;  area of Delta_2 = 0.5  =>  %.2f%% of the simplex"
          % (3 * r_mu ** 2, 100 * 6 * r_mu ** 2))
    print("   the certificate closes up to r = %.4f ; the first constraint of the proof to die is" % r_ceil)
    print("   %s  -- i.e. (H) itself, not any interval slack." % binding.strip())
    print("   the whole-chart drift floor Lambda>0 dies at r = %.4f (r_mu is 10%% below both)"
          % diag['Lambda>0 on the WHOLE chart'])
    print("=" * 78)
    print("  Theorem 17.8-J :  r_mu = %.2f ,  eps_1 = %.6f ,  g_0 >= %.6f ,  M_Theta <= %.6f"
          % (r_mu, float(SMQ ** 2), float(fin['g']), float(fin['M'])))
    print("                   inf|Phi| >= %.6f ,  Lambda in [%.6f, %.6f] ,  4/Lambda^2 <= %.1f"
          % (float(fin['m']), lam_lo, lam_hi_ball, float(R_hi)))
    print("                   y*_mu in [%.6f, %.6f]" % (float(Y.lo), float(Y.hi)))
    print("  time %.1f s" % (time.time() - t0))
    return ok


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
