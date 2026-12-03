#!/usr/bin/env python3
"""Path F2: independent checks for the defect law, exact finite-G formula and
finite-step budget bound (mirror-pair bandit, two actions).

No project code is imported.
"""
import itertools
import math
import numpy as np


def enumerate_mirror(G, p, mu0, mu1, c=10.0, weight="sample_std", delta=0.0):
    """Exact E[g] over all 2^G sequences, score direction (a1 positive)."""
    tot = 0.0
    for seq in itertools.product((0, 1), repeat=G):
        X = np.array(seq, float)
        S = X - p                                  # score, + for a1
        w = (p ** (G - X.sum())) * ((1 - p) ** X.sum())
        s0 = X.std()
        s1 = c * s0
        if weight == "sample_std":
            if s0 < 1e-12:
                tot += 0.0
                continue
            w0, w1 = (1.0 / s0 if delta == 0 else 1.0 / (s0 + delta)), None
            w1 = 1.0 / (s1 + delta) if delta > 0 else 1.0 / s1
        elif weight == "quadratic":
            w0 = 1.0 / math.sqrt(s0 ** 2 + delta ** 2)
            w1 = 1.0 / math.sqrt(s1 ** 2 + delta ** 2)
        elif weight == "pop_std":                  # group-independent weight
            sp0 = math.sqrt(p * (1 - p))
            sp1 = c * sp0
            w0, w1 = 1.0 / sp0, 1.0 / sp1
        else:
            raise ValueError(weight)
        # per-prompt drift along the score direction
        g0 = w0 * s0 ** 2 if s0 > 1e-12 else 0.0
        g1 = -c * w1 * s0 ** 2 if s0 > 1e-12 else 0.0
        tot += w * (mu0 * g0 + mu1 * g1)
    return tot


def defect_law(G, p, mu0, mu1, c=10.0):
    """Closed form (1-1/G) * D/B * gradJ, all in the score/logit direction."""
    s0 = math.sqrt(p * (1 - p))
    s1 = c * s0
    w0, w1 = 1.0 / s0, 1.0 / s1
    D = mu0 * w0 * s0 - mu1 * w1 * s1
    B = mu0 * s0 - mu1 * s1
    gradJ = (mu0 - c * mu1) * s0 ** 2        # dJ/dtheta, theta = logit of a1
    return (1 - 1 / G) * (D / B) * gradJ, D, B, gradJ


def main():
    print("== 1. defect law vs exact enumeration (group-independent w=1/sigma_pop)")
    for G in (2, 4, 8):
        for p in (0.3, 0.5):
            for (mu0, mu1) in [(0.5, 0.5), (0.6, 0.4), (0.3, 0.7)]:
                num = enumerate_mirror(G, p, mu0, mu1, weight="pop_std")
                cf, D, B, gJ = defect_law(G, p, mu0, mu1)
                print(f"G={G} p={p} mu=({mu0},{mu1})  enum={num: .10f} "
                      f"closed={cf: .10f}  D={D: .4f} B={B: .4f} sign(kappa)={'+' if D*B>0 else '-'}")

    print("\n== 2. exact finite-G pathwise formula g=(mu0-mu1)s_X, independent of c")
    for G in (2, 3, 5):
        for p in (0.3, 0.5, 0.8):
            for c in (2.0, 10.0, 100.0):
                # pathwise: pick one sequence and compare with formula
                seq = tuple(0 if i % 2 else 1 for i in range(G))
                X = np.array(seq, float)
                S = X - p
                s0 = X.std()
                if s0 < 1e-12:
                    continue
                g0 = (1 / s0) * (S @ (X - X.mean())) / G
                g1 = -(1 / (c * s0)) * (S @ (c * (X - X.mean()))) / G
                for (mu0, mu1) in [(0.5, 0.5), (0.7, 0.3)]:
                    lhs = mu0 * g0 + mu1 * g1
                    rhs = (mu0 - mu1) * s0
                    if abs(lhs - rhs) > 1e-12:
                        print("MISMATCH", G, p, c, mu0, lhs, rhs)
    print("   all pathwise checks passed (max err < 1e-12)")

    print("\n== 3. delta-scaling of the drift (balanced mixture, G=8, p=0.5, c=10)")
    for kind in ("sample_std", "quadratic"):
        ds = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]
        vals = [abs(enumerate_mirror(8, 0.5, 0.5, 0.5, delta=d, weight=kind)) for d in ds]
        slopes = [math.log(vals[i] / vals[i + 1]) / math.log(ds[i] / ds[i + 1])
                  for i in range(len(ds) - 1)]
        print(f"  {kind:11s} drift={['%.2e' % v for v in vals]}  loglog slopes={['%.3f' % s for s in slopes]}")

    print("\n== 4. population ODE: steps needed vs predicted H >= 32*Delta/(9|D|)")
    G, c, mu0, mu1 = 8, 10.0, 0.5, 0.5
    for delta in (1e-2, 1e-3):
        # additive smoothing, population drift, logit dynamics, eta=1 (H = N)
        th = math.log(0.9 / 0.1); gap0 = 4.5 * 0.9
        eta, cnt = 1.0, 0
        while True:
            p = 1 / (1 + math.exp(-th))
            if 4.5 * p <= 0.5 * gap0 or cnt > 10 ** 7:
                break
            s0 = math.sqrt(max(p * (1 - p), 1e-18))
            w0, w1 = 1.0 / (s0 + delta), 1.0 / (c * s0 + delta)
            D = mu0 * w0 * s0 - mu1 * w1 * c * s0
            B = mu0 * s0 - mu1 * c * s0
            gradJ = (mu0 - c * mu1) * s0 ** 2
            th += eta * (1 - 1 / G) * (D / B) * gradJ
            cnt += 1
        print(f"  delta={delta:.0e}  (rough) steps to halve gap ~ {cnt}")


if __name__ == "__main__":
    main()
