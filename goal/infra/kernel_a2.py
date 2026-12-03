"""A = 2 exact kernel (minimal strict witness for W2/W3).

Setting: A = 2 actions, K = 2 prompts, weights mu = (mu1, mu2), rewards
    r_1 = (1, 0),  r_2 = (0, 1),
per-prompt *sample* std normalisation, one independent group of G samples per prompt,
GRPO update theta <- theta + eta * ghat in theta coordinates.

Exact one-step law
------------------
A group with m samples of action 1 (m = 0..G) has p = (1-m/G, m/G) and

    X(m) = sqrt(m (G-m)) / G          (this is  p0 p1 / s  with s = sqrt(p0 p1))

and the prompt contributes  ( X(m), -X(m) )  for prompt 1  and  ( -X(m), X(m) )  for prompt 2.
Hence
    ghat = ( X_1 - X_2 ) * (mu1, -mu2)  summed per prompt:
    ghat_0 = mu1 X_1 - mu2 X_2 ,   ghat_1 = -(mu1 X_1 - mu2 X_2)   [exact]
So with c := mu1 X_1 - mu2 X_2  (a function of the two group compositions only),
    theta_0 -> theta_0 + eta c,   theta_1 -> theta_1 - eta c,
and the exact update of eps := pi_1 is

    eps' = g(eps, c) := eps e^{-2 eta c} / (1 - eps + eps e^{-2 eta c}).

Moments (eta -> 0 generator), explicitly:
    E[deps] = -2 eta eps E[c] + O(eta^2)
    Var[deps] = 4 eta^2 eps^2 Var[c] + O(eta^3)
and with M_j ~ Bin(G, 1-eps) (count of action-0 samples; X depends on m = G - M up to symmetry):
    E[X]   = sum_m P(m) sqrt(m(G-m))/G
    E[X^2] = (G-1) eps (1-eps) / G
    Var[X] = E[X^2] - E[X]^2.

As eps -> 0:
    E[X]   = sqrt(G-1) eps (1 + O(eps))
    E[X^2] = (G-1) eps / G (1 + O(eps))
so
    E[deps]/eta = -2 (mu1 - mu2) sqrt(G-1) eps^2 (1 + O(eps))
    Var[deps]/eta^2 = 4 (mu1^2 + mu2^2) (1 - 1/G) eps^3 (1 + O(eps)).
"""

import math
from fractions import Fraction as Fr
from math import comb, factorial, sqrt


X2 = {}


def Xsq(m, G):
    return m * (G - m) / (G * G)


def Xval(m, G):
    return sqrt(m * (G - m)) / G


def binom_pmf(G, q):
    return [comb(G, m) * q ** m * (1 - q) ** (G - m) for m in range(G + 1)]


def EX(G, eps, exact=False):
    """E[X(m)] for m ~ Bin(G, eps)."""
    return sum(comb(G, m) * eps ** m * (1 - eps) ** (G - m) * Xval(m, G) for m in range(G + 1))


def EX2(G, eps):
    """E[X^2] exactly: (G-1) eps (1-eps)/G."""
    return (G - 1) * eps * (1 - eps) / G


def moments_eps(G, eps, mu1, mu2):
    """eta->0 generator coefficients: E[deps]/eta and Var[deps]/eta^2."""
    e = EX(G, eps)
    v = EX2(G, eps) - e * e
    drift = -2 * (mu1 - mu2) * e
    var = 4 * (mu1 * mu1 + mu2 * mu2) * v
    return drift, var


def exact_update(eps, c, eta):
    a = math.exp(-2 * eta * c)
    return eps * a / (1 - eps + eps * a)


def kernel_table(G, eps, eta, mu1, mu2):
    """Exact one-step transition table over (m1, m2): probability and eps'.

    Returns list of (prob, eps_new, c).
    """
    q = eps
    pmf = binom_pmf(G, q)
    out = []
    for m1 in range(G + 1):
        if pmf[m1] == 0:
            continue
        for m2 in range(G + 1):
            pr = pmf[m1] * pmf[m2]
            if pr == 0:
                continue
            c = mu1 * Xval(m1, G) - mu2 * Xval(m2, G)
            out.append((pr, exact_update(eps, c, eta), c))
    return out


def embedded_jumps(G, mu1, mu2):
    """The three atom types in the eps -> 0 limit (per step):

    - group1 informative (m1 >= 1), group2 empty : prob ~ G eps,   dlog eps = -d1
    - group2 informative (m2 >= 1), group1 empty : prob ~ G eps,   dlog eps = +d2
    - both empty: no move.
    """
    d1 = 2 * mu1 * sqrt(G - 1) / G
    d2 = 2 * mu2 * sqrt(G - 1) / G
    return d1, d2


def tuple_moments_single(G, eps, eta, mu):
    """Literal 2^G enumerator for ONE prompt's group: loops over all 2^G ordered
    action tuples and returns (E[eps'], Var[eps']).  Must agree with the
    composition aggregation (binomial weights) to machine precision."""
    from itertools import product
    m1v = 0.0
    m2v = 0.0
    for tup in product((0, 1), repeat=G):
        pr = 1.0
        for a in tup:
            pr *= eps if a == 1 else (1.0 - eps)
        if pr == 0.0:
            continue
        m = sum(tup)
        c = mu * Xval(m, G)
        en = exact_update(eps, c, eta)
        m1v += pr * en
        m2v += pr * en * en
    return m1v, m2v - m1v * m1v

def _sqrt_factor(n):
    """Write n = s*k^2 with s squarefree; return (s, k)."""
    m = int(n)
    k = 1
    d = 2
    while d * d <= m:
        while m % (d * d) == 0:
            m //= d * d
            k *= d
        d += 1
    return m, k


def tuple_enum_exact(G, eps, eta=0.0, mu=1, kind='sam'):
    """Literal 2^G ordered-tuple enumeration with EXACT rational weights.

    Enumerates all 2^G tuples of one prompt's group (r=(1,0), Delta=1) and returns
      counts[m] : int, #tuples with m ones (== C(G,m))
      prob_m[m] : Fraction, exact probability of the count class
      total     : Fraction (must be exactly 1)
      Eghat0    : dict {squarefree s: Fraction c} with E[ghat_0] = sum c*sqrt(s)
      kernel    : list of (Fraction prob_m, float eps_new, float c_m), the exact
                  transition kernel (probabilities rational; next state by the
                  exact closed-form update)
    """
    from itertools import product
    assert kind == 'sam', 'tuple_enum_exact implemented for sample std'
    eps = eps if isinstance(eps, Fr) else Fr(eps)
    mu = mu if isinstance(mu, Fr) else Fr(mu)
    counts = {}
    for tup in product((0, 1), repeat=G):
        m = sum(tup)
        counts[m] = counts.get(m, 0) + 1
    prob_m = {m: Fr(counts[m]) * eps ** m * (1 - eps) ** (G - m) for m in counts}
    total = sum(prob_m.values())
    Eghat0 = {}
    for m, pr in prob_m.items():
        n = m * (G - m)
        if n == 0:
            continue
        sq, k = _sqrt_factor(n)
        Eghat0[sq] = Eghat0.get(sq, Fr(0)) + pr * mu * Fr(k, G)
    kernel = []
    for m in sorted(prob_m):
        c = float(mu) * math.sqrt(m * (G - m)) / G
        en = exact_update(float(eps), c, eta) if eta else float(eps)
        kernel.append((prob_m[m], en, c))
    return dict(counts=counts, prob_m=prob_m, total=total, Eghat0=Eghat0,
                kernel=kernel, G=G, eps=eps, mu=mu)


def kernel_table_exact(G, eps, eta, mu1, mu2):
    """K=2 mirror transition kernel with EXACT Fraction probabilities."""
    eps = eps if isinstance(eps, Fr) else Fr(eps)
    mu1 = mu1 if isinstance(mu1, Fr) else Fr(mu1)
    mu2 = mu2 if isinstance(mu2, Fr) else Fr(mu2)
    pmf = {m: Fr(comb(G, m)) * eps ** m * (1 - eps) ** (G - m) for m in range(G + 1)}
    out = []
    for m1, p1 in pmf.items():
        if p1 == 0:
            continue
        for m2, p2 in pmf.items():
            if p2 == 0:
                continue
            c = (float(mu1) * math.sqrt(m1 * (G - m1))
                 - float(mu2) * math.sqrt(m2 * (G - m2))) / G
            out.append((p1 * p2, exact_update(float(eps), c, eta), c))
    return out
