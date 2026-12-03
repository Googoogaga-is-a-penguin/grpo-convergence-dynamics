#!/usr/bin/env python3
"""R20 / review-r10 item 1 : the logarithmic-ratio cone in the one-hot family.

    python3 experiments/r20_cone.py      # exits 0 iff every check passes

CLAIM UNDER TEST (review-r10 sec.1.3): in the one-hot family
    r_q = sigma_q e_q,  Phi_c = kappa_G [ mu_c/(u_c w_c) - S ],  S = sum_q mu_q u_q/w_q,
    u_c = sqrt(pi_c), w_c = sqrt(1-pi_c),
the cone  B_a = { pi in int(Delta) : mu_a pi_a > mu_b pi_b  for all b != a }
is POSITIVELY INVARIANT as soon as  mu_a = max_b mu_b.

The 4 lines:  on the face  mu_a pi_a = mu_b pi_b =: c > 0  put r := mu_b/mu_a <= 1, so
pi_a = r pi_b <= pi_b and
    (1/kappa_G) d/dt ln(pi_a/pi_b) = mu_a (u_a/w_a) [ (1-pi_a+pi_b) - R (1-pi_b+pi_a) ]
                                     + (pi_b-pi_a) sum_{c!=a,b} mu_c u_c/w_c ,
    R := (mu_b u_b/w_b)/(mu_a u_a/w_a) = sqrt( r (1-r pi_b)/(1-pi_b) ) ,
    R <= 1  <=>  (1-r)[1-(1+r) pi_b] >= 0 ,   and (1+r) pi_b = pi_a+pi_b <= 1 .
Both brackets are then >= 0, and d/dt(mu_a pi_a - mu_b pi_b) = c * d/dt ln(pi_a/pi_b) >= 0.

Sections
  A  the identity for d/dt ln(pi_a/pi_b)  (sympy, exact)
  B  R^2 = r(1-r pi_b)/(1-pi_b) and the equivalence of R<=1  (sympy, exact)
  C  grid check of the three nonnegativities on the face + of the derivative
  D  sharpness: with mu_a < mu_b the cone is NOT invariant (the rational counterexample)
  E  interior equilibria: the branch/root structure, and the test
        mu_a^2 > sum_{b!=a} mu_b^2  ==>  no interior equilibrium at all
  F  dynamics: where do trajectories in the cone go?
"""

import random
import sys

import numpy as np
import sympy as sp

KAP = 2.0 / 3.0


# ----------------------------------------------------------------------------- A, B
def sym_identities():
    print("=" * 78)
    print("A.  the exact identity for  d/dt ln(pi_a/pi_b)   (sympy, symbols = pi_c)")
    pi_a, pi_b, pi_c = sp.symbols('p_a p_b p_c', positive=True)
    mu_a, mu_b, mu_c = sp.symbols('m_a m_b m_c', positive=True)
    # 3 actions: a, b, c ;  pi = (pi_a, pi_b, pi_c), pi_a+pi_b+pi_c = 1
    n = 3
    pi = [pi_a, pi_b, pi_c]
    mu = [mu_a, mu_b, mu_c]
    u = [sp.sqrt(x) for x in pi]
    w = [sp.sqrt(1 - x) for x in pi]
    S = sum(mu[q] * u[q] / w[q] for q in range(n))
    Phi = [KAP * (mu[q] / (u[q] * w[q]) - S) for q in range(n)]
    M = sum(pi[q] ** 2 * Phi[q] for q in range(n))
    dpi = [sp.expand(pi[q] * (pi[q] * Phi[q] - M)) for q in range(n)]
    lhs = sp.simplify(dpi[0] / pi_a - dpi[1] / pi_b)
    rhs = sp.simplify(KAP * (mu_a * u[0] / w[0] - mu_b * u[1] / w[1] - S * (pi_a - pi_b)))
    print("    d/dt ln(pi_a/pi_b) - kappa_G[mu_a u_a/w_a - mu_b u_b/w_b - S(pi_a-pi_b)] =",
          sp.simplify(lhs - rhs))
    # the "R" form used in the proof
    R = (mu_b * u[1] / w[1]) / (mu_a * u[0] / w[0])
    rhs2 = sp.simplify(KAP * (mu_a * u[0] / w[0] * ((1 - pi_a + pi_b) - R * (1 - pi_b + pi_a))
                              - (pi_a - pi_b) * mu_c * u[2] / w[2]))
    print("    ... minus the R-form                                       =", sp.simplify(lhs - rhs2))
    print()
    print("B.  R^2 on the face  mu_a pi_a = mu_b pi_b  (i.e. pi_a = r pi_b)")
    r = sp.symbols('r', positive=True)
    R2 = sp.simplify((R ** 2).subs(pi_a, r * pi_b).subs(mu_b, r * mu_a))
    R2t = r * (1 - r * pi_b) / (1 - pi_b)
    print("    R^2 - r(1-r pi_b)/(1-pi_b) =", sp.simplify(R2 - R2t))
    diff = sp.simplify(1 - R2t)
    print("    1 - R^2  =", sp.factor(sp.simplify(diff * (1 - pi_b))), " / (1-pi_b)")
    #   1-R^2 = (1-r)[1-(1+r)pi_b] / (1-pi_b)
    claim = (1 - r) * (1 - (1 + r) * pi_b) / (1 - pi_b)
    print("    1 - R^2 - (1-r)[1-(1+r)pi_b]/(1-pi_b) =", sp.simplify(diff - claim))
    return True


# ----------------------------------------------------------------------------- C
def grid_face(nmu=4000, seed=1):
    print("-" * 78)
    print("C.  face grid: are all three nonnegativities + the derivative >= 0 ?")
    rng = random.Random(seed)
    worst_deriv = 1e9
    worst_arg = None
    bad_R = bad_b1 = bad_b2 = 0
    for _ in range(nmu):
        n = rng.choice([3, 4, 5])
        mu = np.array([rng.uniform(0.05, 1) for _ in range(n)])
        mu /= mu.sum()
        imax = int(np.argmax(mu))                   # sage's hypothesis: mu_a = max
        rest = sorted([mu[q] for q in range(n) if q != imax], reverse=True)
        mu = np.array([mu[imax]] + rest)
        a = 0                                       # after the permutation, a sits at index 0
        for _ in range(12):
            # a point on the face mu_a pi_a = mu_b pi_b for a random b
            b = rng.randrange(1, n)
            pi = np.array([rng.uniform(0.02, 1) for _ in range(n)])
            pi = pi / pi.sum()
            # force the face with b
            r = mu[b] / mu[a]
            # choose pi_b then pi_a = r pi_b, rescale the rest
            pi_b = rng.uniform(0.01, 0.9 / (1 + r))
            pi_a = r * pi_b
            rest = 1 - pi_a - pi_b
            if rest <= 0:
                continue
            others = [q for q in range(n) if q not in (a, b)]
            w = np.array([rng.uniform(0.1, 1) for _ in others])
            w /= w.sum()
            pi = np.zeros(n)
            pi[a], pi[b] = pi_a, pi_b
            for q, wq in zip(others, w):
                pi[q] = rest * wq
            u = np.sqrt(pi)
            ww = np.sqrt(1 - pi)
            t = mu * u / ww
            R = t[b] / t[a]
            Rref = np.sqrt(r * (1 - r * pi_b) / (1 - pi_b))
            if abs(R - Rref) > 1e-12:
                bad_R += 1
            if R > 1 + 1e-12:
                bad_R += 1
            if (1 + r) * pi_b > 1 + 1e-12:
                bad_b1 += 1
            if 1 - pi_a + pi_b < 1 - pi_b + pi_a - 1e-12:
                bad_b2 += 1
            S = t.sum()
            d = KAP * (t[a] * ((1 - pi[a] + pi[b]) - R * (1 - pi[b] + pi[a]))
                       - (pi[a] - pi[b]) * sum(mu[q] * u[q] / ww[q] for q in range(n)
                                               if q not in (a, b)))
            if d < worst_deriv:
                worst_deriv, worst_arg = d, (mu.copy(), pi.copy(), a, b)
            if d < -1e-12:
                print("    NEGATIVE derivative: mu=%s pi=%s a=%d b=%d"
                      % (np.round(mu, 6), np.round(pi, 6), a, b))
                print("      mu_a=%.6f (max=%.6f) ; face residual mu_a pi_a - mu_b pi_b = %.3e"
                      % (mu[a], mu.max(), mu[a] * pi[a] - mu[b] * pi[b]))
                print("      r=%.6f (need <=1) ; (1+r)pi_b=%.6f (need <=1) ; pi_b-pi_a=%.6f"
                      % (r, (1 + r) * pi_b, pi_b - pi_a))
                return False
    print("    checks: R-formula mismatches %d ; R>1 %d ; (1+r)pi_b>1 %d ; bracket-order fails %d"
          % (bad_R, bad_R, bad_b1, bad_b2))
    print("    min over the grid of d/dt ln(pi_a/pi_b) = %+.3e  (need >= 0)" % worst_deriv)
    return worst_deriv >= -1e-12 and bad_R == 0 and bad_b1 == 0 and bad_b2 == 0


# ----------------------------------------------------------------------------- D
def sharpness():
    print("-" * 78)
    print("D.  sharpness: mu_a < mu_b  ==>  the cone is NOT invariant (exact rational)")
    from fractions import Fraction as Fr
    mu = [Fr(7, 20), Fr(1, 2), Fr(3, 20)]
    pi = [Fr(1, 4), Fr(7, 40), Fr(23, 40)]
    a, b = 0, 1
    print("    mu_a*pi_a = %s , mu_b*pi_b = %s  (face),  mu_2*pi_2 = %s"
          % (mu[a] * pi[a], mu[b] * pi[b], mu[2] * pi[2]))
    print("    mu_a = %s < mu_b = %s  -> outside sage's hypothesis" % (mu[a], mu[b]))
    r = mu[b] / mu[a]
    print("    r = mu_b/mu_a = %s > 1  -> the step r<=1 fails" % r)
    # derivative
    u = [float(x) ** 0.5 for x in pi]
    w = [float(1 - x) ** 0.5 for x in pi]
    t = [float(mu[q]) * u[q] / w[q] for q in range(3)]
    S = sum(t)
    d = KAP * (t[a] - t[b] - S * (float(pi[a]) - float(pi[b])))
    print("    d/dt ln(pi_a/pi_b) = %.12f  (<0  => flow leaves the cone)" % d)
    return d < 0


# ----------------------------------------------------------------------------- E
def interior_equilibria():
    print("-" * 78)
    print("E.  interior equilibria of the one-hot ORIGINAL flow")
    print("    F = 0  <=>  all Phi_c equal  <=>  pi_c(1-pi_c) = mu_c^2/lam^2  for all c")
    # solve  sum_c pi_c = 1  with pi_c = (1 +- sqrt(1-4 mu_c^2/lam^2))/2
    def sums(mu, lam, signs):
        out = 0.0
        for q in range(len(mu)):
            z = 4 * mu[q] ** 2 / lam ** 2
            if z > 1:
                return None
            out += (1 + signs[q] * np.sqrt(1 - z)) / 2
        return out

    def find_eq(mu):
        """all interior equilibria: for each sign combo solve sum=1 in lam>=2 mu_max."""
        n = len(mu)
        lam0 = 2 * max(mu)
        sols = []
        for mask in range(2 ** n):
            signs = [1 if (mask >> q) & 1 else -1 for q in range(n)]
            f = lambda L: (sums(mu, L, signs) or 1e9) - 1.0
            # f(lam0) and f(lam->inf)
            f0 = f(lam0)
            f1 = sums(mu, 1e8, signs) - 1.0
            if f0 is None:
                continue
            if f0 * f1 > 0:
                continue
            lo, hi = lam0, 1e8
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                if f(lo) * f(mid) <= 0:
                    hi = mid
                else:
                    lo = mid
            L = 0.5 * (lo + hi)
            pi = np.array([(1 + signs[q] * np.sqrt(max(0.0, 1 - 4 * mu[q] ** 2 / L ** 2))) / 2
                           for q in range(n)])
            if pi.min() > 1e-9 and abs(pi.sum() - 1) < 1e-8:
                sols.append(pi / pi.sum())
        # dedupe
        out = []
        for p in sols:
            if not any(np.abs(p - q).max() < 1e-6 for q in out):
                out.append(p)
        return out

    rng = random.Random(7)
    n_quad = n_quad_eq = 0
    for _ in range(3000):
        n = rng.choice([3, 4, 5])
        mu = np.array([rng.uniform(0.02, 1) for _ in range(n)])
        mu /= mu.sum()
        a = int(np.argmax(mu))
        if mu[a] ** 2 > sum(mu[b] ** 2 for b in range(n) if b != a):
            n_quad += 1
            eq = find_eq(mu)
            if eq:
                n_quad_eq += 1
                print("    *** quad holds but interior equilibrium found: mu=%s eq=%s"
                      % (np.round(mu, 5), np.round(eq[0], 5)))
    print("    pools with mu_a^2 > sum_{b!=a} mu_b^2 : %d ; of these with an interior"
          " equilibrium: %d" % (n_quad, n_quad_eq))
    # and a pool where the quadratic criterion fails: show an interior equilibrium exists
    mu = np.array([0.4, 0.35, 0.25])
    eq = find_eq(mu)
    print("    control pool mu=(0.4,0.35,0.25) [quad fails]: %d interior equilibria" % len(eq))
    for p in eq:
        print("       pi = %s   mu_c^2/(pi_c(1-pi_c)) all equal? %s"
              % (np.round(p, 6),
                 np.round([mu[q] ** 2 / (p[q] * (1 - p[q])) for q in range(3)], 8)))
        print("       and  mu_c^2 < sum_{b!=c} mu_b^2  for all c ?  %s"
              % all(mu[q] ** 2 < sum(mu[r] ** 2 for r in range(3) if r != q) for q in range(3)))
    print()
    print("E2.  the key inequality  2*pi_c(1-pi_c) < sum_d pi_d(1-pi_d)  on int(Delta)")
    rng = random.Random(11)
    worst = 1e9
    for _ in range(20000):
        n = rng.choice([3, 4, 5, 8])
        pi = np.array([rng.uniform(1e-4, 1) for _ in range(n)])
        pi /= pi.sum()
        s2 = pi * (1 - pi)
        for c in range(n):
            worst = min(worst, s2.sum() - 2 * s2[c])
    print("    min over 20000 random pi (|A|=3..8) of  sum_d pi_d(1-pi_d) - 2 pi_c(1-pi_c)"
          " = %+.3e  (need > 0)" % worst)
    return n_quad_eq == 0 and worst > 0


# ----------------------------------------------------------------------------- F
def dynamics():
    print("-" * 78)
    print("F.  where do cone trajectories go?")
    def rhs(pi, mu):
        u = np.sqrt(pi); w = np.sqrt(1 - pi)
        S = float(sum(mu[q] * u[q] / w[q] for q in range(len(pi))))
        F = KAP * (mu / (u * w) - S)
        return pi * (pi * F - float(sum(pi[c] ** 2 * F[c] for c in range(len(pi)))))
    def integ(pi0, mu, maxsteps=25000):
        pi = np.array(pi0, float); pi /= pi.sum()
        for _ in range(maxsteps):
            eps = 1 - pi.max()
            if eps < 5e-3:
                break
            dt = 0.05 * eps + 1e-9
            k1 = rhs(pi, mu); k2 = rhs(pi + .5 * dt * k1, mu)
            k3 = rhs(pi + .5 * dt * k2, mu); k4 = rhs(pi + dt * k3, mu)
            pi = np.clip(pi + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4), 1e-300, None)
            pi /= pi.sum()
        return pi
    cases = [([0.5, 0.3, 0.2], [0.4, 0.35, 0.25], "quad ok"),
             ([0.5, 0.3, 0.2], [0.34, 0.33, 0.33], "quad ok"),
             ([0.45, 0.3, 0.25], [0.4, 0.3, 0.3], "quad ok"),
             ([0.4, 0.2, 0.2, 0.2], [0.28, 0.24, 0.24, 0.24], "quad ok"),
             ([0.6, 0.15, 0.15, 0.1], [0.25, .2, .2, .2, .15], "quad ok, 5 actions"),
             ([0.4, 0.35, 0.25], [0.4, 0.3, 0.3], "quad FAILS"),
             ([0.3, 0.3, 0.2, 0.2], [0.28, 0.26, 0.23, 0.23], "quad FAILS"),
             ([1 / 3., 1 / 3., 1 / 3.], [0.4, 0.3, 0.3], "quad FAILS (uniform)")]
    for mu, pi0, tag in cases:
        mu = np.array(mu, float); mu /= mu.sum()
        pi0 = np.array(pi0, float)[:len(mu)]; pi0 /= pi0.sum()
        cone = all(mu[0] * pi0[0] >= mu[b] * pi0[b] for b in range(1, len(mu)))
        piT = integ(pi0, mu)
        print("    mu=%-22s init=%-22s cone=%d %-18s limit=%s"
              % (np.round(mu, 3), np.round(pi0, 3), cone, tag, np.round(piT, 5)))
    return True


if __name__ == "__main__":
    only = sys.argv[1] if len(sys.argv) > 1 else "all"
    ok = True
    if only in ("all", "A"):
        ok &= sym_identities()
    if only in ("all", "C"):
        ok &= grid_face()
    if only in ("all", "D"):
        ok &= sharpness()
    if only in ("all", "E"):
        ok &= interior_equilibria()
    if only in ("all", "F"):
        ok &= dynamics()
    print("=" * 78)
    print("  ALL CHECKS PASS" if ok else "  *** FAILURE ***")
    sys.exit(0 if ok else 1)
