#!/usr/bin/env python3
"""R25 / (T3)-K=3, corrected (review-r15) : certificates for

    M_Theta = sup |Theta(eps,y) - Theta(0,y)| / eps        (eps = s^2 <= s_max^2)
    g0      = inf  ( -d eps / dt ) / eps^{3/2}  =  inf  (-d eps / d tau)/eps

    python3 experiments/r25_t3_cert.py      # exits 0 iff every certificate passes

THE EXACT IDENTITIES (all sympy-exact; see section 0/1)
    dot y_t = eps y(1-y) Psi ,   Theta := sqrt(eps) Psi ,   Theta(0,y) = -kappa_G Phi(y)
    Theta   = kappa_G [ mu_1 sqrt(y/(1-s^2y)) - mu_2 sqrt((1-y)/(1-s^2(1-y)))
                        - (2y-1)( mu_0 sqrt(1-s^2) + s^2 T ) ]
    (Theta - Theta_0)/s^2 = kappa_G [ mu_1 sqrt(y) A(y) - mu_2 sqrt(1-y) A(1-y)
                                      - (2y-1)( -mu_0/(1+sqrt(1-s^2)) + T ) ]  =: cf
      A(z) = z/(sqrt(1-s^2 z)(1+sqrt(1-s^2 z))) ,  T = mu_1 sqrt(y/(1-s^2y)) + mu_2 sqrt((1-y)/(1-s^2(1-y)))
    The derivation uses only  1/sqrt(1-s^2 z) - 1 = s^2 z/(sqrt(..)(1+sqrt(..)))
    and  sqrt(1-s^2) - 1 = -s^2/(1+sqrt(1-s^2))   (both sympy residual 0).

WHY THE OLD "dL/dtau <= 0" WAS WRONG (review-r15)
    dL/dtau = -(kappa_G/2) y(1-y) Phi^2 + (eps/2) y(1-y) Phi D
    The second term is O(eps) while the first vanishes like Phi^2 -> 0 at y*, so dL/dtau > 0
    on a thin band around y* for EVERY eps > 0.  No LaSalle argument is available.

THE REPLACEMENT (used in proof/17 sec.17.8.7)
    (i)  d eps / d tau = - eps g(s,y)  (since dtau = sqrt(eps) dt),  g >= g0 > 0 on the box
         =>  eps <= eps0 exp(-g0 tau)  =>  int_0^inf eps dtau <= eps0/g0 < inf.
    (ii) dL/dtau <= -(kappa_G/2) y(1-y) Phi^2 + (M_Theta ||Phi||_inf / 2) eps
         =>  int y(1-y)Phi^2 dtau < inf.
    (iii) y Lipschitz + y=0,1 repelling  =>  y -> y*.
    (iv) d/dt eps^{-1/2} = g/2 -> g(y*)/2 = Lambda(y*)/2  =>  eps ~ 4/(Lambda(y*)^2 t^2).
"""

import math
import sys
from fractions import Fraction as Fr

import sympy as sp

sys.path.insert(0, __file__.rsplit('/', 1)[0])
from r24_tube import Iv, sqrt_iv, iv_expr                      # interval arithmetic

KAP = sp.Rational(2, 3)
KAPF = Fr(2, 3)
MU = [sp.Rational(1, 2), sp.Rational(3, 10), sp.Rational(1, 5)]
MU_F = [Fr(1, 2), Fr(3, 10), Fr(1, 5)]
YSTAR = Fr(609085466643667, 10 ** 15)     # rational, |y* - 0.6090854666436671| < 1e-15
G0 = Fr(87, 1000)                         # decay floor; interval certificate 0.087923 (256x400), true inf 0.090750


def build():
    s, y = sp.symbols('s y', positive=True)
    eps = s ** 2
    pi = [1 - eps, eps * y, eps * (1 - y)]
    Phi = []
    for c in range(3):
        tot = 0
        for q in range(3):
            m = pi[q]
            sg = sp.sqrt(sp.expand(sum(pi[k] * ((1 if k == q else 0) - m) ** 2
                                        for k in range(3))))
            tot += MU[q] * ((1 if c == q else 0) - m) / sg
        Phi.append(KAP * tot)
    Mv = sp.expand(sum(pi[c] ** 2 * Phi[c] for c in range(3)))
    dpi = [sp.expand(pi[c] * (pi[c] * Phi[c] - Mv)) for c in range(3)]
    Psi = sp.expand(y * Phi[1] - (1 - y) * Phi[2])
    Th = sp.simplify(sp.expand(s * Psi))
    Th0 = sp.simplify(Th.subs(s, 0))
    T = MU[1] * sp.sqrt(y / (1 - s ** 2 * y)) + MU[2] * sp.sqrt((1 - y) / (1 - s ** 2 * (1 - y)))
    A = y / (sp.sqrt(1 - s ** 2 * y) * (1 + sp.sqrt(1 - s ** 2 * y)))
    A2 = (1 - y) / (sp.sqrt(1 - s ** 2 * (1 - y)) * (1 + sp.sqrt(1 - s ** 2 * (1 - y))))
    cf = KAP * (MU[1] * sp.sqrt(y) * A - MU[2] * sp.sqrt(1 - y) * A2
                - (2 * y - 1) * (-MU[0] / (1 + sp.sqrt(1 - s ** 2)) + T))
    theta_closed = KAP * (MU[1] * sp.sqrt(y / (1 - s ** 2 * y))
                          - MU[2] * sp.sqrt((1 - y) / (1 - s ** 2 * (1 - y)))
                          - (2 * y - 1) * (MU[0] * sp.sqrt(1 - s ** 2) + s ** 2 * T))
    g_expr = sp.cancel(sp.together((dpi[1] + dpi[2]) / s ** 3))     # -g : d eps/dt = s^3 * this
    return s, y, Th, Th0, cf, theta_closed, g_expr


def main():
    print("=" * 78)
    print("R25  (T3)-K=3 : M_Theta, g0, eps_1   (review-r15 corrected)")
    s, y, Th, Th0, cf, theta_closed, g_expr = build()
    ok = True

    # ---- 0)  Theta(0,y) = -kappa_G Phi(y)
    Phi_y = MU[0] * (2 * y - 1) - MU[1] * sp.sqrt(y) + MU[2] * sp.sqrt(1 - y)
    chk = sp.simplify(Th0 + KAP * Phi_y)
    print("  0. Theta(0,y) + kappa_G Phi(y) = %s   (need 0)" % chk)
    print("     Phi(0) = %s ; Phi(1) = %s" % (-MU[0] + MU[2], MU[0] - MU[1]))
    ok &= (chk == 0)

    # ---- 1) the closed form of Theta and the cancellation-free cf
    rr1 = sp.simplify((1 / sp.sqrt(1 - s ** 2 * y) - 1) / s ** 2
                      - y / (sp.sqrt(1 - s ** 2 * y) * (1 + sp.sqrt(1 - s ** 2 * y))))
    rr2 = sp.simplify((sp.sqrt(1 - s ** 2) - 1) / s ** 2 + 1 / (1 + sp.sqrt(1 - s ** 2)))
    print("  1. rationalisation identities: residual =", rr1, ",", rr2, " (need 0, 0)")
    ok &= (rr1 == 0 and rr2 == 0)
    # closed form of Theta and cf vs the definition, at 50 digits
    import mpmath as mp
    mp.mp.dps = 50
    fTh = sp.lambdify((s, y), Th, 'mpmath')
    fCl = sp.lambdify((s, y), theta_closed, 'mpmath')
    fCf = sp.lambdify((s, y), cf, 'mpmath')
    fD = sp.lambdify((s, y), (Th - Th0) / s ** 2, 'mpmath')
    dev1 = dev2 = mp.mpf(0)
    for sv in ('0.01', '0.15', '0.3', '0.5', '0.6'):
        for yv in ('0.03', '0.3', '0.61', '0.9', '0.98'):
            dev1 = max(dev1, abs(fTh(mp.mpf(sv), mp.mpf(yv)) - fCl(mp.mpf(sv), mp.mpf(yv))))
            dev2 = max(dev2, abs(fCf(mp.mpf(sv), mp.mpf(yv)) - fD(mp.mpf(sv), mp.mpf(yv))))
    print("     closed form of Theta : max dev over 5x5 grid at 50 digits = %s" % mp.nstr(dev1, 3))
    print("     cf vs (Theta-Theta_0)/s^2 : max dev = %s" % mp.nstr(dev2, 3))
    ok &= (dev1 < mp.mpf('1e-40')) and (dev2 < mp.mpf('1e-40'))

    # ---- 2) inf |Phi| on {|y-y*| >= 1/10} (6000 rational boxes; superset of the true set)
    yv = sp.symbols('y')
    Phi_yv = MU[0] * (2 * yv - 1) - MU[1] * sp.sqrt(yv) + MU[2] * sp.sqrt(1 - yv)
    ys = YSTAR
    margin = Fr(1, 10 ** 9)
    a = ys - (Fr(1, 10) - margin)
    b = ys + (Fr(1, 10) - margin)
    print("  2. inf|Phi| on {|y-y*|>=1/10} (corners included), interval certificate")
    N = 3000
    infl = None
    arg = None
    nbox = 0
    for (L, R) in ((Fr(0), a), (b, Fr(1))):
        for i2 in range(N):
            lo = L + (R - L) * Fr(i2, N)
            hi = L + (R - L) * Fr(i2 + 1, N)
            v = iv_expr(Phi_yv, {yv: Iv(lo, hi)})
            nbox += 1
            d = v.lo if v.lo > 0 else (-v.hi if v.hi < 0 else Fr(0))
            if infl is None or d < infl:
                infl, arg = d, (float(lo), float(hi))
    print("     boxes: %d ;  inf|Phi| >= %.8f  (box [%.6f,%.6f])"
          % (nbox, float(infl), arg[0], arg[1]))
    KINF = KAPF * infl

    # ---- 3) M_Theta on the self-consistent box, 16 s-boxes x 200 y-boxes
    def M_of(SMf, ns=16, ny=200):
        SMq = Fr(SMf).limit_denominator(10 ** 6)
        worst = 0.0
        argw = None
        for i in range(ns):
            s0 = SMq * Fr(i, ns)
            s1 = SMq * Fr(i + 1, ns)
            for j in range(ny):
                v = iv_expr(cf, {s: Iv(s0, s1), y: Iv(Fr(j, ny), Fr(j + 1, ny))})
                hi = max(abs(v.lo), abs(v.hi))
                if hi > worst:
                    worst, argw = hi, (float(s0), float(s1), j)
        return worst, argw

    print("  3. fixed point  s_max = sqrt(eps_1),  eps_1 = kappa_G inf|Phi| / M_Theta(s_max)")
    SMf = 0.3
    for it in range(10):
        Mv, argw = M_of(SMf)
        e1 = float(KINF) / Mv
        sn = e1 ** 0.5
        print("     iter %d: s <= %.6f  M_Theta <= %.6f  eps_1 = %.6f  sqrt(eps_1) = %.6f"
              % (it, SMf, Mv, e1, sn))
        if abs(sn - SMf) < 2e-3:
            SMf = max(sn, SMf)
            break
        SMf = sn
    SMf = math.ceil(SMf * 1000.0) / 1000.0          # round UP to 3 decimals
    Mv, argw = M_of(SMf)
    M_up = Fr(int(math.ceil(Mv * 10 ** 6)), 10 ** 6)          # upward rounding
    eps1 = KINF / M_up
    print("     final box: s in [0, %.4f] (eps <= %.6f), 16x200 boxes" % (SMf, SMf ** 2))
    print("     sup |(Theta-Theta_0)/eps| <= %.6f  (upward-rounded %.6f)"
          % (Mv, float(M_up)))
    print("  4. eps_1 = kappa_G inf|Phi| / M_Theta = %.6f" % float(eps1))
    SMq = Fr(SMf).limit_denominator(10 ** 6)
    ok &= eps1 <= SMq * SMq
    print("     consistency: eps_1 = %.6f <= s_max^2 = %.6f  ->  %s"
          % (float(eps1), float(SMq * SMq), eps1 <= SMq * SMq))

    # ---- 4) the decay floor g0 : interval certificate with the 8-term cancellation-free form
    #   g/kappa_G = T1+...+T8 ,  every denominator is sqrt(1-s^2 z) >= sqrt(1-s_max^2) > 0
    #   (no 1/s, no 1/sqrt(y)); derivation:  g = M/s - s[y^2 Phi_1 + (1-y)^2 Phi_2]
    #   with M = sum pi_c^2 Phi_c and the two lines s*Phi_1, s*Phi_2 of Lemma 17.8-I2.
    ONE = Iv(Fr(1))

    def g_iv(sI, yI):
        u = ONE - sI * sI
        cy = ONE - yI
        uy = ONE - sI * sI * yI
        uc = ONE - sI * sI * cy
        sq_u = sqrt_iv(u)
        sq_uy = sqrt_iv(uy)
        sq_uc = sqrt_iv(uc)
        sq_y = sqrt_iv(yI)
        sq_cy = sqrt_iv(cy)
        s2 = sI * sI
        t1 = u * u * MU_F[0] / sq_u
        t2 = -(u * u * MU_F[1] * sq_y / sq_uy)
        t3 = -(u * u * MU_F[2] * sq_cy / sq_uc)
        t4 = u * MU_F[0] * sq_u * (yI * yI + cy * cy)
        t5 = -(u * MU_F[1] * (yI * sq_y) * sq_uy)
        t6 = u * MU_F[2] * s2 * (yI * yI) * sq_cy / sq_uc
        t7 = u * MU_F[1] * s2 * (cy * cy) * sq_y / sq_uy
        t8 = -(u * MU_F[2] * (cy * sq_cy) * sq_uc)
        return KAPF * (t1 + t2 + t3 + t4 + t5 + t6 + t7 + t8)

    def g_cert(SMq, ns, ny):
        mn = None
        for i in range(ns):
            s0 = SMq * Fr(i, ns)
            s1 = SMq * Fr(i + 1, ns)
            for j in range(ny):
                v = g_iv(Iv(s0, s1), Iv(Fr(j, ny), Fr(j + 1, ny)))
                if mn is None or v.lo < mn:
                    mn = v.lo
        return mn

    print("  5. g(s,y) = -d eps/dt / eps^{3/2} : interval certificate (8-term form, no cancellation)")
    SMq = Fr(SMf).limit_denominator(10 ** 6)
    for ns, ny in ((16, 200), (32, 200), (128, 200), (256, 400)):
        print("     %3d x %3d boxes : inf g >= %.6f" % (ns, ny, float(g_cert(SMq, ns, ny))))
    gcert = g_cert(SMq, 256, 400)
    G0 = Fr(int(gcert * 1000), 1000)          # round DOWN to 3 decimals
    fg = sp.lambdify((s, y), -g_expr, 'math')
    import numpy as np
    gmin = min(fg(sv, yvv) for sv in np.linspace(0.0, SMf, 61) for yvv in np.linspace(0.0005, 0.9995, 200))
    print("     certificate 256x400: %.6f -> g0 = %.3f (floor) ; numerical grid min = %.6f"
          % (float(gcert), float(G0), gmin))
    ok &= gcert > float(G0)
    print("     s_max = %.6f ;  s_max^2 = %.6f ;  sqrt(eps_1) = %.6f ;  eps_1 = %.6f"
          % (SMf, SMf ** 2, float(eps1) ** 0.5, float(eps1)))
    # ---- 6) Lambda(y*) and the rate constant : interval Newton, with the three certificates
    from decimal import Decimal, getcontext
    getcontext().prec = 34

    def dec(q):
        return Decimal(q.numerator) / Decimal(q.denominator)

    yv2 = sp.symbols('yv2', positive=True)
    Phi2 = MU_F[0] * (2 * yv2 - 1) - MU_F[1] * sp.sqrt(yv2) + MU_F[2] * sp.sqrt(1 - yv2)
    dPhi2 = 2 * MU_F[0] - MU_F[1] / (2 * sp.sqrt(yv2)) - MU_F[2] / (2 * sp.sqrt(1 - yv2))
    lam2 = (MU_F[0] * (yv2 * yv2 + (1 - yv2) ** 2) - MU_F[1] * yv2 ** sp.Rational(3, 2)
            - MU_F[2] * (1 - yv2) ** sp.Rational(3, 2))
    print("  6. Lambda(y*) by interval Newton")
    # (i) a sign change on the initial bracket
    p_lo = iv_expr(Phi2, {yv2: Iv(Fr(60, 100))})
    p_hi = iv_expr(Phi2, {yv2: Iv(Fr(62, 100))})
    print("     Phi(0.60) in [%s, %s] ; Phi(0.62) in [%s, %s]  (sign change: %s)"
          % (dec(p_lo.lo), dec(p_lo.hi), dec(p_hi.lo), dec(p_hi.hi),
             p_lo.hi < 0 < p_hi.lo))
    ok &= (p_lo.hi < 0 and p_hi.lo > 0)
    # (ii) the derivative does not vanish on the bracket  => the Newton step is well defined
    dY = iv_expr(dPhi2, {yv2: Iv(Fr(60, 100), Fr(62, 100))})
    ok &= (dY.lo > 0)
    print("     Phi'(bracket) in [%s, %s]  (strictly positive: %s)"
          % (dec(dY.lo), dec(dY.hi), dY.lo > 0))
    Y = Iv(Fr(60, 100), Fr(62, 100))
    for _ in range(120):
        mid = (Y.lo + Y.hi) / 2
        N = Iv(mid) - iv_expr(Phi2, {yv2: Iv(mid)}) / iv_expr(dPhi2, {yv2: Y})
        lo = max(N.lo, Y.lo)
        hi = min(N.hi, Y.hi)
        if lo > hi:
            raise RuntimeError("interval Newton emptied the bracket")
        Y = Iv(lo, hi)
        if Y.hi - Y.lo < Fr(1, 10 ** 24):
            break
    # (iii) the certificate closes only if 0 is in Phi(Y)
    PY = iv_expr(Phi2, {yv2: Y})
    print("     0 in Phi(Y): %s   (Phi(Y) in [%s, %s])"
          % (PY.lo <= 0 <= PY.hi, dec(PY.lo), dec(PY.hi)))
    ok &= (PY.lo <= 0 <= PY.hi)
    LamY = 2 * iv_expr(lam2, {yv2: Y})          # Lambda = 3*kappa_G*lambda~ = 2*lambda~
    RR = Iv(Fr(4)) / (LamY * LamY)
    print("     y* in [%s,\n            %s]" % (dec(Y.lo), dec(Y.hi)))
    print("     width(y*) = %.3e" % float(Y.hi - Y.lo))
    print("     Lambda in [%s, %s]  (width %.3e)"
          % (dec(LamY.lo), dec(LamY.hi), float(LamY.hi - LamY.lo)))
    print("     4/Lambda^2 in [%s, %s]  (width %.3e)"
          % (dec(RR.lo), dec(RR.hi), float(RR.hi - RR.lo)))
    print("=" * 78)
    eps1_thm = SMf ** 2                       # the theorem uses the box bound, not the fixed point
    print("  sup M_Theta = %.6f ;  g0 = %.3f ;  s_max = %.6f (s_max^2 = %.6f)" % (float(M_up), float(G0), SMf, eps1_thm))
    print("  fixed-point eps_1 = %.6f (only used to choose s_max) ; theorem eps_1 = s_max^2 = %.6f"
          % (float(eps1), eps1_thm))
    print("  Lambda(y*) in [%s, %s]" % (dec(LamY.lo), dec(LamY.hi)))
    print("  => for every pi(0) with 1-pi_a(0) < %.6f :  pi(t)->e_a , 1-pi_a ~ 4/(Lambda^2 t^2), 4/Lambda^2 in [%s, %s]"
          % (eps1_thm, dec(RR.lo), dec(RR.hi)))
    return ok and eps1 > 0


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
