"""Explicit threshold eps1(G,delta) for the sample-std 120-degree pool.

Derivation (see proof/w1.md, Lemma I-C):
  F = E[ghat] = F1 + F2,  F1 = sum over compositions with exactly one non-vertex
  sample, F2 = the rest.  Exact identity:
      d eps/dt = eps (1-eps) L(F),      L(F) = sum_b y_b F_b - F_0.
  F1 = eps (1-eps)^(G-1) V, with V = -sqrt(G-1) sum_b y_b sgn(Delta_qb)(e_b-e_0),
  hence L(F1) = -eps (1-eps)^(G-1) c_G(y) and
      d eps/dt = -c_G(y) eps^2 (1-eps)^G + eps (1-eps) L(F2).
  For eps <= eps0, |L(F2)| <= B_G(eps0) eps^2 with the explicit finite sum
      B_G(eps0) = 2 sum_q mu_q sum_{n: k_n>=2} multinom(n) M(n1,n2)
                   eps0^(k_n-2) max_a |v_q(n)_a|,
      M(n1,n2) = max_{y in [0,1]} y^{n1}(1-y)^{n2}.
  Therefore for eps <= eps1 := min(eps0, c_G^min(delta) (1-eps0)^G / B_G(eps0)):
      d eps/dt <= -[c_G^min (1-eps0)^G - B_G eps1] eps^2 < 0.
"""

import itertools
import math

import numpy as np


def _compositions(G, A):
    for c in itertools.combinations(range(G + A - 1), A - 1):
        prev = -1
        out = []
        for x in c:
            out.append(x - prev - 1)
            prev = x
        out.append(G + A - 2 - prev)
        yield tuple(out)


def _vq(n, G, r):
    A = len(r)
    p = np.array(n, float) / G
    r = np.asarray(r, float)
    m = float(p @ r)
    M = p * r - m * p
    s2 = float(p @ (r - m) ** 2)
    if s2 <= 1e-300:
        return np.zeros(A)
    return M / math.sqrt(s2)


def _max_y_pow(n1, n2):
    if n1 == 0 or n2 == 0:
        return 1.0
    y = n1 / (n1 + n2)
    return y ** n1 * (1 - y) ** n2


def BG(rrs, mus, G, eps0):
    """Explicit k>=2 remainder bound (finite sum over compositions)."""
    A = len(rrs[0])
    val = 0.0
    for q in range(len(rrs)):
        for n in _compositions(G, A):
            k = G - n[0]
            if k < 2:
                continue
            c = math.factorial(G)
            for x in n:
                c //= math.factorial(x)
            v = _vq(n, G, rrs[q])
            z = float(np.max(np.abs(v))) if v.any() else 0.0
            if z == 0.0:
                continue
            val += 2 * float(mus[q]) * c * _max_y_pow(n[1], n[2]) * (eps0 ** (k - 2)) * z
    return val


def cG_min(rrs, mus, G, delta):
    """min over y in [0,1-delta] of c_G(y) (sample std)."""
    A = len(rrs[0])
    best = float('inf')
    for yy in np.linspace(0.0, 1.0 - delta, 20001):
        s = 1 - yy
        c = math.sqrt(G - 1) * sum(
            float(mus[q]) * sum(
                (yy if b == 1 else s) * (1 + (yy if b == 1 else s))
                * float(np.sign(rrs[q][0] - rrs[q][b])) for b in range(1, A))
            for q in range(len(rrs)))
        best = min(best, c)
    return best


def eps1(rrs, mus, G, delta=0.05, eps0_grid=(0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3)):
    """Best explicit threshold over a finite eps0 grid."""
    cmin = cG_min(rrs, mus, G, delta)
    best = 0.0
    arg = None
    for e0 in eps0_grid:
        B = BG(rrs, mus, G, e0)
        e1 = min(e0, cmin * ((1 - e0) ** G) / B)
        if e1 > best:
            best, arg = e1, (e0, B, cmin)
    return best, arg


if __name__ == '__main__':
    RR120 = [[1.0, -1.0, 0.0], [0.0, 1.0, -1.0], [-10.0, 0.0, 10.0]]
    MU = [0.5, 0.3, 0.2]
    for G in [2, 4, 8, 16]:
        e1, arg = eps1(RR120, MU, G)
        print(f'G={G:2d}: eps1={e1:.6e}  (eps0={arg[0]}, B_G={arg[1]:.4f}, c_G_min={arg[2]:.6f})')
