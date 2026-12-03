"""Rigorous-ish interval certificates and exact-rational enumeration support.

Uses mpmath.iv (arbitrary-precision interval arithmetic with directed rounding)
for every claimed constant: y*, Lambda_G, c_G, C_G, eps_star, eps1(G,delta).

Also provides an interval enclosure of E[ghat] built from *Fraction*
multinomial probabilities (exact rationals) and interval square roots, used to
certify the identity E[ghat] = kappa_G F_inf and the k>=2 remainder bound.
"""
import itertools
import math
from fractions import Fraction

from mpmath import iv, mp

iv.dps = 50
mp.dps = 60


def _pad_iv(x):
    """Inflation of the rounded value x so that the interval certainly contains
    the exact rational the caller had in mind (4 ulp at the working precision)."""
    d = abs(x) * mp.mpf('1e-12') + mp.mpf('1e-14')
    return iv.mpf([x - d, x + d])


def _q(p, q=1):
    """Interval enclosure of the rational p/q (high precision)."""
    if isinstance(p, Fraction):
        return _pad_iv(mp.mpf(p.numerator) / p.denominator)
    return _pad_iv(mp.mpf(p) / q)


def _q_frac(fr):
    return _pad_iv(mp.mpf(fr.numerator) / fr.denominator)


def multinom_prob_fraction(n, pi):
    """Exact Fraction multinomial probability."""
    G = sum(n)
    c = math.factorial(G)
    for x in n:
        c //= math.factorial(x)
    p = Fraction(c)
    for x, q in zip(n, pi):
        p *= Fraction(q) ** x
    return p


def compositions(G, A):
    for c in itertools.combinations(range(G + A - 1), A - 1):
        prev = -1
        out = []
        for x in c:
            out.append(x - prev - 1)
            prev = x
        out.append(G + A - 2 - prev)
        yield tuple(out)


def Phi_iv(y, rrs, mus, a, G):
    """Interval enclosure of Phi(y) = y h_1 - (1-y) h_2."""
    A = len(rrs[0])
    kap = 1 - Fraction(1, G)
    yv = [y, 1 - y]
    h = []
    for b in range(1, A):
        val = iv.mpf(0)
        for q in range(len(rrs)):
            s2 = iv.mpf(0)
            for c in range(1, A):
                D = rrs[q][a] - rrs[q][c]
                s2 = s2 + yv[c - 1] * _q(D * D)
            s = iv.sqrt(s2)
            val = val + _q_frac(mus[q]) * _q(rrs[q][a] - rrs[q][b]) / s
        h.append(_q_frac(kap) * val)
    return yv[0] * h[0] - yv[1] * h[1]


def y_star_interval(rrs, mus, a, G, iters=260):
    # avoid the singular endpoints where Phi suffers cancellation
    lo, hi = iv.mpf('1e-6'), iv.mpf('0.999')
    flo = Phi_iv(lo, rrs, mus, a, G)
    fhi = Phi_iv(hi, rrs, mus, a, G)
    if not (flo.b < 0 < fhi.a):
        raise RuntimeError('Phi does not bracket a root upward')
    for _ in range(iters):
        mid = (lo + hi) / 2
        fm = Phi_iv(mid, rrs, mus, a, G)
        if fm.b < 0:          # definitively negative at mid
            lo = mid
        elif fm.a > 0:        # definitively positive at mid
            hi = mid
        else:                 # straddles zero: cannot decide; keep [lo,hi]
            break
    return lo, hi


def constants_iv(rrs, mus, a, G, delta=Fraction(5, 100)):
    """Interval enclosures of y*, Lambda_G, c_G, C_G, eps_star at y*."""
    rrs = _fracs(rrs)
    A = len(rrs[0])
    kap = 1 - Fraction(1, G)
    ylo, yhi = y_star_interval(rrs, mus, a, G)
    # evaluate over the whole certified bracket (rigorous hull)
    yiv = iv.mpf([ylo.a, yhi.b])
    yv = [yiv, 1 - yiv]
    # h
    h = []
    for b in range(1, A):
        val = iv.mpf(0)
        for q in range(len(rrs)):
            s2 = iv.mpf(0)
            for c in range(1, A):
                D = rrs[q][a] - rrs[q][c]
                s2 = s2 + yv[c - 1] * _q(D * D)
            val = val + _q_frac(mus[q]) * _q(rrs[q][a] - rrs[q][b]) / iv.sqrt(s2)
        h.append(_q_frac(kap) * val)
    Lam = iv.mpf(0)
    for b in range(1, A):
        Lam = Lam + (1 + yv[b - 1]) * yv[b - 1] * h[b - 1]
    # c_G and C_G
    cG = iv.mpf(0)
    for q in range(len(rrs)):
        for b in range(1, A):
            D = rrs[q][a] - rrs[q][b]
            s = 1 if D > 0 else (-1 if D < 0 else 0)
            if s:
                cG = cG + _q_frac(mus[q]) * yv[b - 1] * (1 + yv[b - 1]) * _q(s)
    cG = iv.sqrt(_q(G - 1)) * cG
    CG = iv.mpf(0)
    for q in range(len(rrs)):
        for b in range(1, A):
            if rrs[q][a] != rrs[q][b]:
                CG = CG + _q_frac(mus[q] ** 2) * yv[b - 1] * (1 + yv[b - 1]) ** 2
    CG = _q_frac(kap) * CG
    est = CG / (cG * cG)
    # c_G^min over y in [0, 1-delta]: for A=3 this is an exact rational quadratic
    #   c_G(y)/sqrt(G-1) = P*y*(1+y) + Q*(1-y)*(2-y),  P=sum mu_q s_{q1}, Q=sum mu_q s_{q2}
    # so its minimum is attained at an endpoint or at the (rational) vertex.
    if A == 3:
        P = Fraction(0)
        Q = Fraction(0)
        for q in range(len(rrs)):
            for b in (1, 2):
                D = rrs[q][a] - rrs[q][b]
                s = 1 if D > 0 else (-1 if D < 0 else 0)
                if b == 1:
                    P += mus[q] * s
                else:
                    Q += mus[q] * s
        a2 = P + Q
        a1 = P - 3 * Q
        a0 = 2 * Q
        ymax = Fraction(1) - delta
        cands = [Fraction(0), ymax]
        if a2 != 0:
            yvx = -a1 / (2 * a2)
            if 0 < yvx < ymax:
                cands.append(yvx)
        vmin = min(a2 * y * y + a1 * y + a0 for y in cands)
        cGmin = iv.sqrt(_q(G - 1)) * _q_frac(vmin)
    else:
        # fallback: conservative endpoint value only (NOT the true minimum).
        # The report only uses A=3 (120-pool and one-hot K=3), where the exact
        # endpoint/vertex minimisation above applies.
        ymin_iv = iv.mpf([float(1 - delta) - 1e-12, float(1 - delta) + 1e-12])
        cGmin = iv.mpf(0)
        for q in range(len(rrs)):
            for b in range(1, A):
                D = rrs[q][a] - rrs[q][b]
                s = 1 if D > 0 else (-1 if D < 0 else 0)
                if s:
                    yy = ymin_iv
                    cGmin = cGmin + _q_frac(mus[q]) * yy * (1 + yy) * _q(s)
        cGmin = iv.sqrt(_q(G - 1)) * cGmin
    return dict(y=(ylo, yhi), Lambda=Lam, cG=cG, CG=CG, eps_star=est, cGmin=cGmin)


def _fracs(rrs):
    return [[Fraction(x) if isinstance(x, float) else x for x in r] for r in rrs]


def BG_iv(rrs, mus, G, eps0):
    """Interval enclosure of the explicit k>=2 remainder bound B_G(eps0)."""
    rrs = _fracs(rrs)
    A = len(rrs[0])
    total = iv.mpf(0)
    for q in range(len(rrs)):
        for n in compositions(G, A):
            k = G - n[0]
            if k < 2:
                continue
            c = math.factorial(G)
            for x in n:
                c //= math.factorial(x)
            # v = M / sqrt(s2), interval
            p = [Fraction(x, G) for x in n]
            r = rrs[q]
            m = sum(p[a] * r[a] for a in range(A))
            M = [p[a] * r[a] - m * p[a] for a in range(A)]
            s2 = sum(p[a] * (r[a] - m) ** 2 for a in range(A))
            if s2 == 0:
                continue
            z = iv.mpf(0)
            for a in range(A):
                va = abs(_q_frac(M[a]) / iv.sqrt(_q_frac(s2)))
                if va.b > z.b:
                    z = va
            n1, n2 = n[1], n[2]
            if n1 == 0 or n2 == 0:
                Mmax = iv.mpf(1)
            else:
                yy = Fraction(n1, n1 + n2)
                Mmax = _q_frac(yy ** n1 * (1 - yy) ** n2)
            total = total + 2 * _q_frac(mus[q]) * _q(c) * Mmax * _q(eps0) ** (k - 2) * z
    return total


def eps1_iv(rrs, mus, G, delta=Fraction(5, 100), eps0=Fraction(2, 100)):
    """Rigorous interval for min{eps0, c_G^min(delta)(1-eps0)^G / B_G(eps0)}."""
    c = constants_iv(rrs, mus, 0, G, delta)
    B = BG_iv(rrs, mus, G, eps0)
    cap = _q_frac(eps0)
    ratio = (c['cGmin'] * (1 - cap) ** G) / B
    if ratio.a >= cap.a:                 # the cap is the active branch
        return cap
    return iv.mpf([ratio.a, min(ratio.b, cap.b)])


def E_ghat_iv(pi_frac, rrs, mus, G, kind='pop'):
    """Interval enclosure of E[ghat] with EXACT Fraction multinomial probabilities
    and interval square roots.  Returns a list of mpmath intervals (length A)."""
    A = len(rrs[0])
    pi = [Fraction(x) for x in pi_frac]
    rrs = _fracs(rrs)
    F = [iv.mpf(0) for _ in range(A)]
    # population std: sigma_q from exact pi
    sig_iv = []
    for q in range(len(rrs)):
        m = sum(pi[a] * rrs[q][a] for a in range(A))
        s2 = sum(pi[a] * (rrs[q][a] - m) ** 2 for a in range(A))
        sig_iv.append(iv.sqrt(_q_frac(s2)))
    for q in range(len(rrs)):
        for n in compositions(G, A):
            P = multinom_prob_fraction(n, pi)
            if P == 0:
                continue
            p = [Fraction(x, G) for x in n]
            m = sum(p[a] * rrs[q][a] for a in range(A))
            M = [p[a] * rrs[q][a] - m * p[a] for a in range(A)]
            if kind == 'pop':
                if sig_iv[q].b == 0:
                    continue
                w = 1 / sig_iv[q]
            else:
                s2 = sum(p[a] * (rrs[q][a] - m) ** 2 for a in range(A))
                if s2 == 0:
                    continue
                w = 1 / iv.sqrt(_q_frac(s2))
            for a in range(A):
                F[a] = F[a] + _q_frac(mus[q] * P) * w * _q_frac(M[a])
    return F


def Finf_iv(pi_frac, rrs, mus, kind='pop'):
    """Interval enclosure of kappa_G * F_inf (population std)."""
    A = len(rrs[0])
    pi = [Fraction(x) for x in pi_frac]
    rrs = _fracs(rrs)
    out = [iv.mpf(0) for _ in range(A)]
    for q in range(len(rrs)):
        m = sum(pi[a] * rrs[q][a] for a in range(A))
        s2 = sum(pi[a] * (rrs[q][a] - m) ** 2 for a in range(A))
        sig = iv.sqrt(_q_frac(s2))
        for a in range(A):
            out[a] = out[a] + _q_frac(mus[q]) * _q_frac(pi[a] * (rrs[q][a] - m)) / sig
    return out
