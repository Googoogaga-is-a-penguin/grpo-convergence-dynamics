#!/usr/bin/env python3
"""R22 / sage-a5 Q2 : the Holder sufficient condition for  lambda~ > 0  on the closed chart.

    python3 experiments/r22_holder.py        # exits 0 iff every check passes

THE TRUE STRUCTURE (sage-a5 used the wrong powers y^4 / y^{7/2})
    lambda~ = <y^2,h>/kappa_G = sum_{b!=a} y_b (mu_a y_b - mu_b sqrt(y_b))
            = mu_a S_2 - sum_{b!=a} mu_b y_b^{3/2},     S_2 = sum y_b^2 .
  => the two powers are  y^2  and  y^{3/2}, NOT y^4 and y^{7/2}.

HOLDER  (p,q) = (4, 4/3) on  sum mu_b y_b^{3/2} = sum mu_b * (y_b^{3/2}) :
    sum_{b!=a} mu_b y_b^{3/2} <= ||mu_{-a}||_4 * ( sum y_b^2 )^{3/4} = ||mu_{-a}||_4 S_2^{3/4}
  hence
    lambda~ / kappa_G >= S_2^{3/4} ( mu_a S_2^{1/4} - ||mu_{-a}||_4 ) ,
  and with the power mean  S_2 >= 1/(K-1) :
    (H4)   mu_a > (K-1)^{1/4} ||mu_{-a}||_4      ==>  lambda~ > 0  on the CLOSED chart.
  On a 2-coordinate face (m=2) the same lines give  mu_a > 2^{1/4}(mu_b^4+mu_c^4)^{1/4}.

Sections
  A  the Holder inequality and the two sufficient conditions (numeric, 1e5 random y)
  B  (H4) => (H);  the K=3 counterexample pool violates (H4)  (so (H4) is strictly stronger)
  C  (H4) => lambda~ > 0 on the closed chart (grid over faces and interior, many pools)
  D  the EXACT envelope on a 2-coordinate face:  M = max_t g(t),
     g(t) = (mu_b t^{3/2} + mu_c (1-t)^{3/2}) / (t^2 + (1-t)^2) ;  Holder is sharp at mu_b=mu_c, t=1/2
  E  sage-a5's exponents do not fit the true structure (a consistency check)
"""

import random
import sys

import numpy as np

KAP = 2.0 / 3.0


# --------------------------------------------------------------------- A
def secA(n=200000, seed=1):
    print("=" * 78)
    print("A.  Holder:  sum mu_b y_b^{3/2} <= ||mu_-a||_4 * S_2^{3/4}")
    rng = random.Random(seed)
    worst = -1e9
    worst_cond = -1e9
    for _ in range(n // 100):
        K = rng.choice([3, 4, 5, 6, 8])
        mu = np.array([rng.uniform(0, 1) for _ in range(K)])
        mu = mu / mu.sum()
        mu = np.array([mu.max()] + [x for x in mu if x != mu.max()])
        for _ in range(100):
            y = np.array([10 ** rng.uniform(-4, 0) for _ in range(K - 1)])
            y /= y.sum()
            S2 = float((y ** 2).sum())
            lhs = float((mu[1:] * y ** 1.5).sum())
            rhs = float(np.linalg.norm(mu[1:], 4) * S2 ** 0.75)
            worst = max(worst, lhs - rhs)
            # the derived lower bound on lambda~
            lam = mu[0] * S2 - lhs
            bound = S2 ** 0.75 * (mu[0] * S2 ** 0.25 - float(np.linalg.norm(mu[1:], 4)))
            worst_cond = max(worst_cond, bound - lam)
    print("    max over %d samples of (LHS - RHS)          = %+.3e  (need <= 0)" % (n, worst))
    print("    max over samples of (Holder bound - lambda~) = %+.3e  (need <= 0)" % worst_cond)
    return worst <= 1e-12 and worst_cond <= 1e-12


# --------------------------------------------------------------------- B
def secB():
    print("-" * 78)
    print("B.  (H4) => (H) ;  and the K=3 counterexample pool violates (H4)")
    rng = random.Random(2)
    bad = 0
    n = 0
    for _ in range(40000):
        K = rng.choice([3, 4, 5, 6, 10])
        mu = np.array([rng.uniform(1e-3, 1) for _ in range(K)])
        mu /= mu.sum()
        a = int(np.argmax(mu))
        rest = np.array([mu[q] for q in range(K) if q != a])
        if mu[a] > (K - 1) ** 0.25 * float(np.linalg.norm(rest, 4)):
            n += 1
            if not (mu[a] ** 2 > float((rest ** 2).sum())):
                bad += 1
    print("    pools with (H4): %d ; of these violating (H): %d  (need 0)" % (n, bad))
    mu = np.array([0.47379, 0.4511, 0.07511])
    h4 = mu[0] > 2 ** 0.25 * (mu[1] ** 4 + mu[2] ** 4) ** 0.25
    h = mu[0] ** 2 > mu[1] ** 2 + mu[2] ** 2
    print("    witness mu=(0.47379,0.4511,0.07511): (H)=%s ; (H4)=%s ;"
          " 2^{1/4}(mu_b^4+mu_c^4)^{1/4} = %.4f > mu_a = %.4f"
          % (h, h4, 2 ** 0.25 * (mu[1] ** 4 + mu[2] ** 4) ** 0.25, mu[0]))
    return bad == 0 and h and (not h4)


# --------------------------------------------------------------------- C
def secC(npool=800, npts=400):
    print("-" * 78)
    print("C.  (H4) => lambda~ > 0 on the closed chart (faces and interior)")
    rng = random.Random(3)
    npools = 0
    worst = 1e9
    for _ in range(npool):
        K = rng.choice([3, 4, 5, 6])
        mu = np.array([rng.uniform(1e-3, 1) for _ in range(K)])
        mu /= mu.sum()
        a = int(np.argmax(mu))
        rest = np.array([mu[q] for q in range(K) if q != a])
        mu = np.concatenate([[mu[a]], rest])
        if not (mu[0] > (K - 1) ** 0.25 * float(np.linalg.norm(mu[1:], 4))):
            continue
        npools += 1
        m = K - 1
        for _ in range(npts):
            k = rng.choice(range(1, m + 1))
            idx = rng.sample(range(m), k)
            y = np.zeros(m)
            v = np.array([10 ** rng.uniform(-6, 0) for _ in range(k)])
            v /= v.sum()
            for j, i in enumerate(idx):
                y[i] = v[j]
            lam = float((mu[1:] * y ** 1.5).sum())
            val = mu[0] * float((y ** 2).sum()) - lam
            worst = min(worst, val)
    print("    (H4) pools: %d ; min over faces+interior of lambda~ = %+.6f  (need > 0)"
          % (npools, worst))
    return npools > 0 and worst > 0


# --------------------------------------------------------------------- D
def secD():
    print("-" * 78)
    print("D.  the EXACT envelope on a 2-coordinate face")
    print("    M(mu_b,mu_c) = max_{t in [0,1]}  (mu_b t^{3/2} + mu_c (1-t)^{3/2}) / (t^2 + (1-t)^2)")
    t = np.linspace(0.0, 1.0, 400001)

    def g(mb, mc):
        return (mb * t ** 1.5 + mc * (1 - t) ** 1.5) / (t ** 2 + (1 - t) ** 2)

    rows = [(1.0, 1.0), (0.4511, 0.07511), (1.0, 0.5), (0.6, 0.4), (1.0, 0.1)]
    ok = True
    for mb, mc in rows:
        v = g(mb, mc)
        i = int(v.argmax())
        M = float(v[i])
        hb = 2 ** 0.25 * (mb ** 4 + mc ** 4) ** 0.25
        flag = M <= hb + 1e-12
        ok &= flag
        print("    mu=(%.4f,%.4f): M = %.6f at t=%.4f ; 2^{1/4}||mu||_4 = %.6f ; M<=Holder: %s"
              % (mb, mc, M, t[i], hb, flag))
    print("    (Holder is an upper bound always; at mu_b=mu_c it is attained at t=1/2:")
    print("     M = sqrt(2) m = 2^{1/4}(2 m^4)^{1/4}.)")
    return ok


# --------------------------------------------------------------------- E
def secE():
    print("-" * 78)
    print("E.  sage-a5's exponents belong to a DIFFERENT (wrong) power structure")
    print("    sage-a5 assumed lambda~ = mu_a sum y^4 - sum mu_b y^{7/2}:")
    print("      then Holder with (p,q)=(8,8/7) gives (K-1)^{3/8}||mu||_8, 2^{3/8}.")
    print("    The TRUE structure has y^2 and y^{3/2}:")
    print("      Holder with (p,q)=(4,4/3) gives (K-1)^{1/4}||mu||_4, 2^{1/4}.")
    mu = np.array([0.47379, 0.4511, 0.07511])
    print("    witness: mu_a = %.5f ; 2^{1/4}||.||_4 = %.5f ; 2^{3/8}||.||_8 = %.5f"
          % (mu[0], 2 ** 0.25 * (mu[1] ** 4 + mu[2] ** 4) ** 0.25,
             2 ** 0.375 * (mu[1] ** 8 + mu[2] ** 8) ** 0.125))
    print("    both >> mu_a, so both criteria exclude the witness -- but only the")
    print("    (4,4/3) one is derived from the true formula (sec. A verifies it).")
    return True


if __name__ == "__main__":
    ok = True
    ok &= secA()
    ok &= secB()
    ok &= secC()
    ok &= secD()
    ok &= secE()
    print("=" * 78)
    print("  ALL CHECKS PASS" if ok else "  *** FAILURE ***")
    sys.exit(0 if ok else 1)
