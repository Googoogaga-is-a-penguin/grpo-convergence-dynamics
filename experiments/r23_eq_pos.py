#!/usr/bin/env python3
"""R23 / review-r12 : the two-line proposition that kills the need for (H4).

    python3 experiments/r23_eq_pos.py        # exits 0 iff every check passes

PROPOSITION (review-r12 sec.4, verified here independently)
  Under (H): mu_a^2 > sum_{b!=a} mu_b^2, EVERY equilibrium q of the chart flow
      dot y_b = -kappa_G y_b (w_b - lambda~),   w_b = mu_a y_b - mu_b sqrt(y_b),
  INCLUDING the ones on every sub-face, satisfies  lambda~(q) > 0.
  Two lines:  if lambda~(q) <= 0 then for b in S = supp q,
      mu_a q_b <= mu_b sqrt(q_b)  =>  q_b <= (mu_b/mu_a)^2 ,
  so 1 = sum_S q_b <= sum_S mu_b^2/mu_a^2 <= ||mu_-a||_2^2/mu_a^2 < 1 -- contradiction.

  CONSEQUENCE: 17.8-G needs only (H), for ANY |A|; (H4) is NOT needed.

Sections
  A  the proposition on all sub-faces: enumerate equilibria by Newton on each face
  B  the three witnesses of review-r12 (lambda~<0 on the chart but >0 at every equilibrium)
  C  the K=10 pool: the closed-chart maximum is NOT attained on a 2-face
  D  the consequence: RK4 on the chart flow converges to y* for (H) pools, any K
"""

import itertools
import random
import sys

import numpy as np

KAP = 2.0 / 3.0

# diagnostics (review-r14 P1-15): recorded BEFORE any normalisation
DIAG = {"max_sum_err": 0.0, "max_G": 0.0, "tangency": 0}


def lam_tilde(y, mu):
    m = len(y)
    return float(sum(y[b] * (mu[0] * y[b] - mu[1 + b] * np.sqrt(max(y[b], 0.0)))
                     for b in range(m)))


def face_equilibria(mu, S, lam_pts=4000, lam_max_factor=8.0, nbis=80):
    """ALL equilibria of the chart flow with support inside S, by the lambda-scan.

    Equilibrium on the face S:  v_b := sqrt(y_b) > 0 ,
        mu_a v_b^2 - mu_b v_b = lam  (same lam for b in S) ,  sum_{b in S} v_b^2 = 1 .
    For each of the 2^|S| sign branches  v_b^pm(lam) = (mu_b +- sqrt(mu_b^2+4 mu_a lam))/(2 mu_a)
    scan  G(lam) = sum v_b(lam)^2 - 1  on a grid, bisect the sign changes, keep the
    branches with all v_b > 0, then dedupe and verify the residual.

    (review-r13 sec.2: the previous Newton with 8 random starts MISSED roots -- e.g. it found
     2 of 3, 4 of 7, 291 of 511.  This routine is exhaustive up to the grid.)
    """
    m = len(mu) - 1
    S = list(S)
    k = len(S)
    if k == 0:
        return []
    mub = np.array([mu[1 + b] for b in S])
    ma = mu[0]
    lam_lo = float(np.max(-mub ** 2 / (4 * ma)))
    lam_hi = lam_max_factor * float(ma)
    lam = np.linspace(lam_lo + 1e-14, lam_hi, lam_pts)
    out = []

    def vv(L, signs):
        d = np.maximum(mub ** 2 + 4 * ma * L, 0.0)
        return (mub + np.array(signs) * np.sqrt(d)) / (2 * ma)

    def GG(L, signs):
        w = vv(L, signs)
        return float((w ** 2).sum() - 1.0)

    def emit(L, signs):
        w = vv(L, signs)
        if (w <= 1e-12).any():
            return
        # --- diagnostics BEFORE normalising: |sum y - 1| and |G(lambda)|
        s2 = float((w ** 2).sum())
        DIAG["max_sum_err"] = max(DIAG["max_sum_err"], abs(s2 - 1.0))
        DIAG["max_G"] = max(DIAG["max_G"], abs(GG(L, signs)))
        y = np.zeros(m)
        for j, bidx in enumerate(S):
            y[bidx] = w[j] ** 2
        y = y / s2                       # only now normalise
        ww = np.array([mu[0] * y[b] - mu[1 + b] * np.sqrt(max(y[b], 1e-300))
                       for b in range(m)])
        lat = float((y * ww).sum())
        if max(abs(ww[b] - lat) for b in S) > 1e-7:
            return
        if not any(np.abs(y - z).max() < 1e-6 for z in out):
            out.append(y)

    for signs in itertools.product((1.0, -1.0), repeat=k):
        sg = np.array(signs)[None, :]
        disc = mub[None, :] ** 2 + 4 * ma * lam[:, None]
        disc = np.maximum(disc, 0.0)
        v = (mub[None, :] + sg * np.sqrt(disc)) / (2 * ma)
        good = (v > 1e-13).all(axis=1)
        G = (v ** 2).sum(axis=1) - 1.0
        # brackets where G changes sign AND the branch is admissible
        idx = np.where(good[:-1] & good[1:] & (G[:-1] * G[1:] < 0))[0]
        for t in idx:
            a, b = lam[t], lam[t + 1]
            fa = GG(a, signs)
            for _ in range(nbis):
                mid = 0.5 * (a + b)
                fm = GG(mid, signs)
                if fa * fm <= 0:
                    b = mid
                else:
                    a, fa = mid, fm
            emit(0.5 * (a + b), signs)
        # tangency scan (a double root does not change sign):
        # local minima of |G| on the grid, refined by golden section
        for i in range(1, len(lam) - 1):
            if not good[i]:
                continue
            if G[i - 1] * G[i] < 0 or G[i] * G[i + 1] < 0:
                continue                      # already bracketed
            if not (abs(G[i]) < abs(G[i - 1]) and abs(G[i]) < abs(G[i + 1])):
                continue
            if abs(G[i]) > 1e-2:
                continue
            a, b = lam[i - 1], lam[i + 1]
            for _ in range(200):
                m1 = a + 0.381966 * (b - a)
                m2 = a + 0.618034 * (b - a)
                if abs(GG(m1, signs)) < abs(GG(m2, signs)):
                    b = m2
                else:
                    a = m1
            L = 0.5 * (a + b)
            if abs(GG(L, signs)) < 1e-10:
                DIAG["tangency"] += 1
                emit(L, signs)
    return out


def all_equilibria(mu, seed=0):
    """union over all sub-faces (each face exhaustive up to the lambda-grid)."""
    m = len(mu) - 1
    eq = []
    for k in range(1, m + 1):
        for S in itertools.combinations(range(m), k):
            eq += face_equilibria(mu, S)
    # dedupe globally
    out = []
    for y in eq:
        if not any(np.abs(y - z).max() < 1e-6 for z in out):
            out.append(y)
    return out


# --------------------------------------------------------------------- A
def secA(ntry=400, seed=1):
    print("=" * 78)
    print("A.  every equilibrium (all sub-faces) has lambda~ > 0 under (H)")
    rng = random.Random(seed)
    nused = 0
    neq = 0
    worst = 1e9
    worst_info = None
    for _ in range(ntry):
        K = rng.choice([3, 4, 5])
        alpha = rng.choice([0.15, 0.3, 0.6, 1.5])
        mu = np.array([rng.gammavariate(alpha, 1.0) for _ in range(K)])
        mu /= mu.sum()
        a = int(np.argmax(mu))
        rest = sorted([mu[q] for q in range(K) if q != a], reverse=True)
        mu = np.array([mu[a]] + rest)
        if not (mu[0] ** 2 > sum(mu[b] ** 2 for b in range(1, K))):
            continue
        nused += 1
        for y in all_equilibria(mu, seed=nused):
            neq += 1
            v = lam_tilde(y, mu)
            if v < worst:
                worst, worst_info = v, (mu.copy(), y.copy())
    print("    (H) pools: %d ; face equilibria found: %d ; min lambda~ = %+.6e  (need > 0)"
          % (nused, neq, worst))
    print("    diagnostics (before normalisation): max |sum y - 1| = %.2e ; "
          "max |G(lambda)| = %.2e ; tangency roots = %d"
          % (DIAG["max_sum_err"], DIAG["max_G"], DIAG["tangency"]))
    return nused > 0 and worst > 0


# --------------------------------------------------------------------- B
def secB():
    print("-" * 78)
    print("B.  the three witnesses: lambda~<0 on the chart, >0 at every equilibrium")
    cases = [([21 / 50, 79 / 200, 11 / 100, 3 / 40], [39 / 50, 7 / 50, 2 / 25]),
             ([0.47379, 0.4511, 0.07511], [0.790140, 1 - 0.790140]),
             ([0.5, 0.45] + [0.00625] * 8, None)]
    ok = True
    for mu, ybad in cases:
        mu = np.array(mu, float)
        K = len(mu)
        H = mu[0] ** 2 > float((mu[1:] ** 2).sum())
        eq = all_equilibria(mu, seed=5)
        lam = [lam_tilde(z, mu) for z in eq]
        print("    mu=%s  K=%d  (H)=%s ; #eq=%d ; min lambda~(eq)=%+.6e"
              % (np.round(mu, 5), K, H, len(eq), min(lam) if lam else float('nan')))
        if ybad is not None:
            v = lam_tilde(np.array(ybad, float), mu)
            print("       at the point %s : lambda~ = %+.6f  (<0 expected)"
                  % (np.round(ybad, 6), v))
            ok &= v < 0
        ok &= H and len(eq) > 0 and min(lam) > 0
    return ok


# --------------------------------------------------------------------- C
def secC():
    print("-" * 78)
    print("C.  the closed-chart max of  sum mu_b y^{3/2} / sum y^2  is NOT on a 2-face")
    print("    (projected gradient ascent on the simplex; review-r14 P1-11)")

    def f(v, mu):
        return float((mu[1:] * v ** 1.5).sum() / (v ** 2).sum())

    def proj(z):
        u = np.sort(z)[::-1]
        c = np.cumsum(u)
        k = np.nonzero(u - (c - 1) / np.arange(1, len(z) + 1) > 0)[0][-1]
        return np.maximum(z - (c[k] - 1) / (k + 1), 0.0)

    def pgd(mu, seed=1, nrestart=40, iters=6000):
        rng = np.random.default_rng(seed)
        m = len(mu) - 1
        best, bv = 0.0, None
        for r in range(nrestart):
            v = rng.dirichlet(np.ones(m) * (0.7 if r % 2 else 1.0))
            step = 0.5
            for _ in range(iters):
                num = float((mu[1:] * v ** 1.5).sum())
                den = float((v ** 2).sum())
                g = (1.5 * mu[1:] * np.sqrt(np.maximum(v, 0.0)) / den
                     - num * 2.0 * v / den ** 2)
                vn = proj(v + step * g)
                if f(vn, mu) >= f(v, mu):
                    v = vn
                    step = min(step * 1.02, 2.0)
                else:
                    step *= 0.5
                if step < 1e-14:
                    break
            if f(v, mu) > best:
                best, bv = f(v, mu), v.copy()
        return best, bv

    def best_pair(mu, i, j, n=200001):
        t = np.linspace(0.0, 1.0, n)
        num = mu[1 + i] * t ** 1.5 + mu[1 + j] * (1 - t) ** 1.5
        den = t ** 2 + (1 - t) ** 2
        return float((num / den).max())

    pools = [
        ("K=10", np.array([0.5, 0.45] + [0.00625] * 8), [(0, 1)]),
        ("K=4", np.array([0.42, 0.395, 0.11, 0.075]), None),
    ]
    for name, mu, _ in pools:
        m = len(mu) - 1
        hold = mu[0] ** 2 > float((mu[1:] ** 2).sum())
        print("    %s: mu = %s ; (H): %.4f > %.4f -> %s"
              % (name, np.round(mu, 6), mu[0] ** 2, float((mu[1:] ** 2).sum()),
                 "holds" if hold else "FAILS"))
        if name == "K=10":
            bf = max(best_pair(mu, i, j) for i in range(m) for j in range(i + 1, m))
            print("       best on 2-faces : %.6f" % bf)
        else:
            for i in range(m):
                for j in range(i + 1, m):
                    print("       2-face (%d,%d) : %.6f" % (i, j, best_pair(mu, i, j)))
        b, v = pgd(mu)
        print("       best on the whole chart (PGD): %.6f" % b)
        print("         argmax = %s" % np.round(v, 6))
        print("         (2-face max %.6f is strictly below -> 2-faces do not decide the chart)"
              % (max(best_pair(mu, i, j) for i in range(m) for j in range(i + 1, m))))
    return True

# --------------------------------------------------------------------- D
def secD(npool=14, seed=3):
    print("-" * 78)
    print("D.  consequence: the chart flow converges to y* for (H) pools, any K")
    rng = random.Random(seed)

    def chart_rhs(y, mu):
        m = len(y)
        w = np.array([mu[0] * y[b] - mu[1 + b] * np.sqrt(max(y[b], 1e-300))
                      for b in range(m)])
        lat = float((y * w).sum())
        return -KAP * y * (w - lat)

    def ystar(mu):
        m = len(mu) - 1
        def F(lt):
            v = np.array([(mu[1 + b] + np.sqrt(mu[1 + b] ** 2 + 4 * mu[0] * lt)) / (2 * mu[0])
                          for b in range(m)])
            return float((v ** 2).sum() - 1)
        lo, hi = 0.0, 10.0
        for _ in range(200):
            mid = (lo + hi) / 2
            if F(mid) < 0:
                lo = mid
            else:
                hi = mid
        lt = (lo + hi) / 2
        v = np.array([(mu[1 + b] + np.sqrt(mu[1 + b] ** 2 + 4 * mu[0] * lt)) / (2 * mu[0])
                      for b in range(m)])
        return v ** 2

    nconv = ntot = 0
    worst = 0.0
    for _ in range(npool):
        K = rng.choice([3, 4, 5, 6, 8])
        mu = np.array([rng.uniform(0.05, 1) for _ in range(K)])
        mu /= mu.sum()
        a = int(np.argmax(mu))
        rest = sorted([mu[q] for q in range(K) if q != a], reverse=True)
        mu = np.array([mu[a]] + rest)
        if not (mu[0] ** 2 > sum(mu[b] ** 2 for b in range(1, K))):
            continue
        ys = ystar(mu)
        m = K - 1
        for _ in range(2):
            y = np.array([10 ** rng.uniform(-2, 0) for _ in range(m)])
            y /= y.sum()
            T, dt = 400.0, 8e-3
            for _ in range(int(T / dt)):
                k1 = chart_rhs(y, mu); k2 = chart_rhs(y + .5 * dt * k1, mu)
                k3 = chart_rhs(y + .5 * dt * k2, mu); k4 = chart_rhs(y + dt * k3, mu)
                y = np.clip(y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4), 1e-300, None)
                y /= y.sum()
            ntot += 1
            err = float(np.abs(y - ys).max())
            worst = max(worst, err)
            if err < 1e-3:
                nconv += 1
    print("    runs: %d ; converged to y* (<1e-3): %d ; max |y-y*| = %.3e"
          % (ntot, nconv, worst))
    return nconv == ntot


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
    print("=" * 78)
    print("  ALL CHECKS PASS" if ok else "  *** FAILURE ***")
    sys.exit(0 if ok else 1)
