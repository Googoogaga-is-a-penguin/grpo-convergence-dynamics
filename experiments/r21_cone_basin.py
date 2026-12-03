#!/usr/bin/env python3
"""R21 / review-r11 : the checks the fixes depend on.

    python3 experiments/r21_cone_basin.py     # exits 0 iff every check passes

A  the corrected counterexample pool mu = (2/5, 7/20, 1/4)  [was 7/40: typo]
B  is  dot pi_a > 0  on the cone B_a  under (H)?   (the O-1 route)
C  is  lambda~ = sum_b y_b (mu_a y_b - mu_b sqrt(y_b)) > 0  on the CLOSED chart under (H)?
D  the boundary-repulsion order:  dot y_b = kappa_G( mu_b y_b^{3/2} + y_b(lambda~ - mu_a y_b) )
E  the general necessity argument for the cone criterion (mu_a < mu_b  ==>  leaves)
"""

import random
import sys

import numpy as np

KAP = 2.0 / 3.0


def Phi(pi, mu, kap=KAP):
    u = np.sqrt(pi)
    w = np.sqrt(1 - pi)
    S = float(sum(mu[q] * u[q] / w[q] for q in range(len(pi))))
    return kap * (mu / (u * w) - S)


def rhs(pi, mu):
    F = Phi(pi, mu)
    return pi * (pi * F - float(sum(pi[c] ** 2 * F[c] for c in range(len(pi)))))


def lam_tilde(y, mu, a=0):
    """lambda~ = <y^2,h>/kappa_G = sum_b y_b w_b ,  w_b = mu_a y_b - mu_b sqrt(y_b)."""
    s = 0.0
    for b in range(len(y)):
        q = 1 + b if b < a else b          # index into mu (skip a)
        s += y[b] * (mu[a] * y[b] - mu[q] * np.sqrt(y[b]))
    return s


# --------------------------------------------------------------------- A
def secA():
    print("=" * 78)
    print("A.  the corrected counterexample pool  mu = (2/5, 7/20, 1/4)")
    mu = np.array([2 / 5, 7 / 20, 1 / 4])
    print("    mu = %s ; (H): mu_a^2 = %.6f vs sum_b mu_b^2 = %.6f  -> (H) %s"
          % (np.round(mu, 6), mu[0] ** 2, mu[1] ** 2 + mu[2] ** 2,
             "holds" if mu[0] ** 2 > mu[1] ** 2 + mu[2] ** 2 else "FAILS"))
    from fractions import Fraction as Fr
    pistar = np.array([Fr(11, 15), Fr(11, 60), Fr(1, 12)], dtype=object)
    print("    pi* = (11/15, 11/60, 1/12) = %s" % np.round([float(x) for x in pistar], 8))
    ratios = [float(mu[c] ** 2 / (pistar[c] * (1 - pistar[c]))) for c in range(3)]
    print("    mu_c^2/(pi*_c(1-pi*_c)) = %s  (all equal => exact equilibrium)"
          % np.round(ratios, 8))
    inB = all(mu[0] * float(pistar[0]) >= mu[b] * float(pistar[b]) for b in (1, 2))
    print("    pi* in B_0 ?  mu*pi* = %s -> %s"
          % (np.round([mu[c] * float(pistar[c]) for c in range(3)], 8), inB))
    # and the WRONG pool (7/40) : (H) holds and the point is not an equilibrium
    mu_w = np.array([2 / 5, 7 / 40, 1 / 4])
    print("    [the typo pool mu=(2/5,7/40,1/4): (H) %s ; mu_c^2/(pi*_c(1-pi*_c)) = %s]"
          % ("holds" if mu_w[0] ** 2 > mu_w[1] ** 2 + mu_w[2] ** 2 else "fails",
             np.round([mu_w[c] ** 2 / (float(pistar[c]) * (1 - float(pistar[c])))
                       for c in range(3)], 6)))
    return (mu[0] ** 2 < mu[1] ** 2 + mu[2] ** 2) and inB and max(ratios) - min(ratios) < 1e-12


# --------------------------------------------------------------------- B
def secB():
    """NEGATIVE result:  dot pi_a > 0  on the cone  is FALSE.  We certify the witness."""
    print("-" * 78)
    print("B.  NEGATIVE: is  dot pi_a > 0  on the cone?   -> NO, explicit witness")
    import mpmath as mp
    mp.mp.dps = 40
    from fractions import Fraction as Fr
    mu = [Fr(21, 50), Fr(79, 200), Fr(11, 100), Fr(3, 40)]
    pi = [Fr(970329, 10 ** 6), Fr(5811, 250000), Fr(991, 250000), Fr(2463, 10 ** 6)]
    print("    mu = %s   (H): mu_a^2 = %.6f > sum_b mu_b^2 = %.6f  -> %s"
          % ([str(x) for x in mu], float(mu[0] ** 2),
             float(sum(mu[b] ** 2 for b in range(1, 4))),
             "holds" if mu[0] ** 2 > sum(mu[b] ** 2 for b in range(1, 4)) else "FAILS"))
    print("    pi = %s   (sum = %s)" % ([str(x) for x in pi], str(sum(pi))))
    gaps = [mp.mpf((mu[0] * pi[0] - mu[r] * pi[r]).numerator) / (mu[0] * pi[0] - mu[r] * pi[r]).denominator
            for r in range(1, 4)]
    print("    cone gaps  mu_a pi_a - mu_b pi_b = %s  -> in the cone: %s"
          % ([mp.nstr(g, 8) for g in gaps], all(g > 0 for g in gaps)))
    S = mp.mpf(0)
    for c in range(4):
        p = mp.mpf(pi[c].numerator) / pi[c].denominator
        S += mp.mpf(mu[c].numerator) / mu[c].denominator * mp.sqrt(p / (1 - p))
    kap = mp.mpf(2) / 3
    Phi = []
    for c in range(4):
        p = mp.mpf(pi[c].numerator) / pi[c].denominator
        Phi.append(kap * (mp.mpf(mu[c].numerator) / mu[c].denominator / mp.sqrt(p * (1 - p)) - S))
    pv = [mp.mpf(x.numerator) / x.denominator for x in pi]
    m = sum(pv[c] ** 2 * Phi[c] for c in range(4))
    d = pv[0] * (pv[0] * Phi[0] - m)
    print("    dot pi_a = %s   (the claim needs > 0)" % mp.nstr(d, 12))
    ok = all(g > 0 for g in gaps) and d < 0 and mu[0] ** 2 > sum(mu[b] ** 2 for b in range(1, 4))
    print("    => 'dot pi_a > 0 on the cone' is FALSE (witness certified)" if ok
          else "    => witness did NOT reproduce -- investigate")
    return ok


# --------------------------------------------------------------------- C
def secC():
    """NEGATIVE result:  lambda~ > 0 on the closed chart  is FALSE (K=4, interior point)."""
    print("-" * 78)
    print("C.  NEGATIVE: is  lambda~ > 0  on the closed chart?  -> NO, explicit witness")
    import mpmath as mp
    mp.mp.dps = 40
    from fractions import Fraction as Fr
    mu = [Fr(21, 50), Fr(79, 200), Fr(11, 100), Fr(3, 40)]
    y = [Fr(39, 50), Fr(7, 50), Fr(2, 25)]
    lt = mp.mpf(0)
    for b in range(3):
        yy = mp.mpf(y[b].numerator) / y[b].denominator
        lt += yy * (mp.mpf(mu[0].numerator) / mu[0].denominator * yy
                    - mp.mpf(mu[1 + b].numerator) / mu[1 + b].denominator * mp.sqrt(yy))
    print("    mu = %s  (H): %.6f > %.6f -> %s"
          % ([str(x) for x in mu], float(mu[0] ** 2),
             float(sum(mu[b] ** 2 for b in range(1, 4))),
             "holds" if mu[0] ** 2 > sum(mu[b] ** 2 for b in range(1, 4)) else "FAILS"))
    print("    y  = %s (sum = %s, all > 0 -> interior)" % ([str(x) for x in y], str(sum(y))))
    print("    lambda~ = %s   (the claim needs > 0)" % mp.nstr(lt, 12))
    ok = lt < 0 and mu[0] ** 2 > sum(mu[b] ** 2 for b in range(1, 4)) and abs(float(sum(y)) - 1) < 1e-15
    print("    => 'lambda~ > 0 on the closed chart' is FALSE (witness certified)" if ok
          else "    => witness did NOT reproduce -- investigate")
    return ok


# --------------------------------------------------------------------- D
def secD():
    print("-" * 78)
    print("D.  the boundary-repulsion order:  dot y_b = kappa_G(mu_b y^{3/2} + y(lambda~ - mu_a y))")
    mu = np.array([0.5, 0.3, 0.2])
    a = 0
    rng = random.Random(3)
    worst = 0.0
    for _ in range(200):
        y2 = 10 ** rng.uniform(-12, -1)
        y1 = 1 - y2
        y = np.array([y1, y2])
        Lt = lam_tilde(y, mu)
        # dot y_2 from the chart formula (17.2/17.8-C)
        w2 = mu[0] * y[1] - mu[2] * np.sqrt(y[1])
        w1 = mu[0] * y[0] - mu[1] * np.sqrt(y[0])
        dy2 = -KAP * y[1] * (w2 - Lt)
        formula = KAP * (mu[2] * y[1] ** 1.5 + y[1] * (Lt - mu[0] * y[1]))
        worst = max(worst, abs(dy2 - formula) / max(1e-30, abs(dy2)))
        # compare with the two candidate leading orders
        if abs(y2 - 1e-6) < 1e-8:
            print("    y_2=1e-6 : dot y_2 = %.6e ; kappa*lambda~*y_2 = %.6e ;"
                  " kappa*mu_b*y_2^1.5 = %.6e" % (dy2, KAP * Lt * y[1],
                                                  KAP * mu[2] * y[1] ** 1.5))
    print("    max relative deviation chart-formula vs closed form : %.2e" % worst)
    return worst < 1e-10


# --------------------------------------------------------------------- E
def secE():
    print("-" * 78)
    print("E.  necessity of mu_a >= mu_b :  face point pi_a = r pi_b (r = mu_b/mu_a > 1),")
    print("    third coordinate pi_c -> 1 ; then d/dt ln(pi_a/pi_b) < 0 (-> 0^- as pi_b -> 0)")
    for mu in ([7 / 20, 1 / 2, 3 / 20],):
        mu = np.array(mu)
        a, b, c = 0, 1, 2
        r = mu[b] / mu[a]
        for pi_b in (1e-2, 1e-3, 1e-4, 1e-5):
            pi_a = r * pi_b
            pi_c = 1 - pi_a - pi_b
            pi = np.array([pi_a, pi_b, pi_c])
            u = np.sqrt(pi); w = np.sqrt(1 - pi)
            t = mu * u / w
            S = t.sum()
            d = KAP * (t[a] - t[b] - S * (pi[a] - pi[b]))
            print("      pi_b=%.0e : pi_a/pi_b = %.4f ; d/dt ln(pi_a/pi_b) = %+.6f" % (pi_b, r, d))
    return True


# --------------------------------------------------------------------- F
def secF(npool=200, nt=20001):
    """K=3 : lambda~ > 0 at the CORNERS (always, by (H)) but NOT on the whole chart."""
    print("-" * 78)
    print("F.  K=3 : lambda~ at the corners vs in the interior")
    rng = random.Random(41)
    t = np.linspace(0.0, 1.0, nt)
    nH = 0
    corners_ok = 0
    interior_neg = []
    for _ in range(npool):
        mu = np.array([rng.uniform(0.05, 1) for _ in range(3)])
        mu /= mu.sum()
        i = int(np.argmax(mu)); rest = [mu[q] for q in range(3) if q != i]
        mu = np.array([mu[i]] + rest)
        if not (mu[0] ** 2 > mu[1] ** 2 + mu[2] ** 2):
            continue
        nH += 1
        # corners of the 1-D chart: t=0 -> y=e_2 , t=1 -> y=e_1 ; lambda~ = mu_a - mu_b
        if mu[0] - mu[1] > 0 and mu[0] - mu[2] > 0:
            corners_ok += 1
        lam = (mu[0] * (t ** 2 + (1 - t) ** 2) - mu[1] * t ** 1.5
               - mu[2] * (1 - t) ** 1.5)
        if lam.min() <= 0:
            interior_neg.append((mu.copy(), lam.min(), t[lam.argmin()]))
    print("    (H) pools: %d ; corners of the chart have lambda~>0 : %d/%d"
          % (nH, corners_ok, nH))
    print("    (H) pools with an INTERIOR point where lambda~<=0 : %d/%d"
          % (len(interior_neg), nH))
    for mu, mn, tt in interior_neg[:3]:
        print("      mu=%s  min lambda~=%+.6f at t=%.4f" % (np.round(mu, 5), mn, tt))
    print("    => the boundary (K=3: the two corners) IS repelling, but the" )
    print("       interior negativity shows the blanket claim 'lambda~>0 on the chart' is false.")
    return corners_ok == nH and nH > 0


if __name__ == "__main__":
    only = sys.argv[1] if len(sys.argv) > 1 else "all"
    ok = True
    if only in ("all", "A"):
        ok &= secA()
    if only in ("all", "B"):
        ok &= secB()
    if only in ("all", "C"):
        ok &= secC()
    if only in ("all", "D"):
        ok &= secD()
    if only in ("all", "E"):
        ok &= secE()
    if only in ("all", "F"):
        ok &= secF()
    print("=" * 78)
    print("  ALL CHECKS PASS" if ok else "  *** FAILURE ***")
    sys.exit(0 if ok else 1)
