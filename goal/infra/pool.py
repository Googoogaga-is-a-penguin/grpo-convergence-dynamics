"""Blow-up machinery at a vertex, for the 120-degree pool and the one-hot K=3 family.

Conventions (identical to proof/13 and proof/17 of the parent project)
----------------------------------------------------------------------
pi = (1-eps, eps*y_1, ..., eps*y_{A-1}),  y in the simplex,  eps = 1 - pi_a.
Delta_{q,b} = r_q(a) - r_q(b),   s_q(y) = sqrt( sum_b y_b Delta_{q,b}^2 ),
kappa_G = 1 - 1/G,
h_b(y) = kappa_G sum_q mu_q Delta_{q,b} / s_q(y),
Lambda(y) = sum_b (1+y_b) y_b h_b(y),
Phi(y) = y h_1(y) - (1-y) h_2(y)          (A = 3 chart;  zero of the transverse field)
phi(y) = - y (1-y) Phi(y)                  (dy/dtau = phi)
Boundary:  phi(y) ~ - y Phi(0)  (y->0),  phi(y) ~ -(1-y) Phi(1)  (y->1).
Hence repulsion from y=0 requires Phi(0)<0, from y=1 requires Phi(1)>0.
"""
import math
from fractions import Fraction as Fr

import numpy as np

RR120 = [[1.0, -1.0, 0.0], [0.0, 1.0, -1.0], [-10.0, 0.0, 10.0]]
MU120 = [0.5, 0.3, 0.2]
ONEHOT3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
MU1H3 = [0.5, 0.3, 0.2]


def deltas(rrs, a):
    out = []
    for r in rrs:
        out.append([r[a] - r[b] for b in range(len(r))])
    return out


def sq(yv, Dq):
    return math.sqrt(sum(yv[b] * Dq[b + 1] ** 2 for b in range(len(yv))))


def hvec(y, rrs, mus, a, G):
    """y scalar in [0,1] (A=3 chart); returns (h_1, h_2)."""
    yv = [y, 1 - y]
    kap = 1 - 1 / G
    D = deltas(rrs, a)
    A = len(rrs[0])
    out = []
    for b in range(1, A):
        out.append(kap * sum(mus[q] * D[q][b] / sq(yv, D[q]) for q in range(len(rrs))))
    return out


def Lambda(y, rrs, mus, a, G):
    h = hvec(y, rrs, mus, a, G)
    return y * (1 + y) * h[0] + (1 - y) * (2 - y) * h[1]


def phi(y, rrs, mus, a, G):
    h = hvec(y, rrs, mus, a, G)
    return -y * (1 - y) * (y * h[0] - (1 - y) * h[1])


def Phi(y, rrs, mus, a, G):
    h = hvec(y, rrs, mus, a, G)
    return y * h[0] - (1 - y) * h[1]


def find_root(rrs, mus, a, G, lo=1e-9, hi=1 - 1e-9):
    flo = phi(lo, rrs, mus, a, G)
    fhi = phi(hi, rrs, mus, a, G)
    if flo * fhi > 0:
        return None
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        fm = phi(mid, rrs, mus, a, G)
        if flo * fm <= 0:
            hi = mid
        else:
            lo, flo = mid, fm
        if hi - lo < 1e-15:
            break
    return 0.5 * (lo + hi)


def boundary_terms(rrs, mus, a, G):
    """Boundary data of the transverse field.

    At y=0:  phi(y) ~ y * B0,  B0 = kappa_G sum_q mu_q Delta_{q,2}/|Delta_{q,2}|
             = kappa_G sum_q mu_q sgn(Delta_{q,2})  (the edge {0,2} value).
    At y=1:  phi(1)=0 identically; the first-order coefficient is
             B1deg = kappa_G sum_q mu_q Delta_{q,1}/|Delta_{q,1}| (0 for the 120-pool),
             so the repulsion there is quadratic with slope -Phi'(1) > 0.
    """
    kap = 1 - 1 / G
    D = deltas(rrs, a)
    B0 = kap * sum(mus[q] * D[q][2] / abs(D[q][2]) for q in range(len(rrs)))
    B1deg = kap * sum(mus[q] * D[q][1] / abs(D[q][1]) for q in range(len(rrs)))
    # Phi'(1) by analytic formula: h_1'(1) + h_2(1)
    h2_at1 = kap * sum(mus[q] * D[q][2] / abs(D[q][1]) for q in range(len(rrs)))
    h1p = 0.0
    for q in range(len(rrs)):
        d1, d2 = D[q][1], D[q][2]
        h1p += mus[q] * d1 * (d1 * d1 - d2 * d2) / (2 * abs(d1) ** 3)
    h1p = -kap * h1p
    return B0, B1deg, h1p + h2_at1
