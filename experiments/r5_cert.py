#!/usr/bin/env python3
"""Round-5 rigorous certificates (exact rationals, outward-rounded sqrt).

    python3 experiments/r5_cert.py        # exits 0 iff every certificate passes

Two independent certificates.

CERT-1   Lemma 13.12 of proof/13, in the *curve* form actually reachable by
         the proof:
             Theta(p, p/100) >= 9/20   for 0 < p <= 1/2 ,
         with Theta = dot(pi_0)/(s sqrt p), pi = (p, 1-p-s, s).
         [The full strip {0 < s <= p/100} additionally needs the 1-D
         monotonicity  d Theta/ds <= 0, which is verified numerically
         (r4_checks) but NOT certified here; the script says so explicitly.]

CERT-2   Instance 13.6' of proof/13 -> theorem.
         With the vertex-e_1 chart  pi = (eps*y, 1-eps, eps*(1-y)) :
             (a)  dot(pi_1) >= 0        on {eps <= 7/10, 0 < y <= 4/7}
             (b)  dot(y)    <= 0        on {eps <= 7/10, 9/20 <= y <= 4/7}
             (c)  Q >= (1/10)||grad J||^2 on {eps <= 7/10, 0 < y <= 4/7}
         Since pi(0) = (0.4,0.3,0.3) has eps = 7/10 and y = 4/7, (a)+(b) say
         the trajectory stays in that region, and (c) then holds for all t.
         No tube propagation, no asymptotic remainder: the normalised
         quantities are regular on the closed chart.

Conventions: F, h, Lambda, Q all carry kappa_G = 1 - 1/G (see r4_checks.py).
"""

import math
import sys
from fractions import Fraction as Fr

DIG = 30
CAP = 2 ** 600


def _r(x):
    return Fr(round(x * CAP), CAP) if x.denominator > CAP else x


def iv(x):
    x = Fr(x)
    return (_r(x), _r(x))


def add(a, b):
    return (_r(a[0] + b[0]), _r(a[1] + b[1]))


def sub(a, b):
    return (_r(a[0] - b[1]), _r(a[1] - b[0]))


def mul(a, b):
    p = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
    return (_r(min(p)), _r(max(p)))


def div(a, b):
    if b[0] <= 0 <= b[1]:
        raise ZeroDivisionError
    p = (a[0] / b[0], a[0] / b[1], a[1] / b[0], a[1] / b[1])
    return (_r(min(p)), _r(max(p)))


def sq(a):
    if a[1] <= 0:
        raise ZeroDivisionError
    out = []
    for q, up in ((max(a[0], Fr(0)), False), (a[1], True)):
        if q <= 0:
            out.append(Fr(0))
            continue
        p_, d_ = q.numerator, q.denominator
        S = 10 ** (DIG + len(str(p_ * d_)))
        s = math.isqrt(p_ * d_ * S * S)
        out.append(Fr(s + 1 if up else s, S * d_))
    return (_r(out[0]), _r(out[1]))


ONE = iv(1)
ZERO = iv(0)


def c(x):
    return (x, x)


def sadd(items):
    out = None
    for t in items:
        out = t if out is None else add(out, t)
    return out if out is not None else ZERO


# ==========================================================================
# instance 13.6'   (vertex e_1 chart)
# ==========================================================================
R136 = [[Fr(-1), Fr(1), Fr(1)], [Fr(3), Fr(-4), Fr(2)], [Fr(-1), Fr(2), Fr(-4)]]
MU136 = [Fr(2285926, 10 ** 7), Fr(28244853, 10 ** 8), Fr(48895887, 10 ** 8)]
KAP = Fr(2, 3)


def chart(EP, Y, vertex=1):
    """intervals for Qhat=Q/eps^{3/2}, Ghat=||gradJ||^2/eps^2, Vhat=dot(pi_1)/eps^{3/2},
       plus  SY := y*sum_q mu_q n_0/s_q - (1-y)*sum_q mu_q n_2/s_q
       (sign of SY = -sign of dot(y))."""
    B = [b for b in range(3) if b != vertex]
    W = {B[0]: Y, B[1]: sub(ONE, Y)}
    P = [ZERO, ZERO, ZERO]
    P[vertex] = sub(ONE, EP)
    for b in B:
        P[b] = mul(EP, W[b])
    rbar = [sadd([c(MU136[q] * R136[q][a]) for q in range(3)]) for a in range(3)]
    J = sadd([mul(P[a], rbar[a]) for a in range(3)])
    n = [[sub(c(R136[q][a]), sadd([mul(P[x], c(R136[q][x])) for x in range(3)]))
          for a in range(3)] for q in range(3)]
    Del = {q: sadd([mul(W[b], c(R136[q][vertex] - R136[q][b])) for b in B])
           for q in range(3)}
    S2 = [div(sadd([mul(P[a], mul(n[q][a], n[q][a])) for a in range(3)]), EP)
          for q in range(3)]
    s = [sq(v) for v in S2]
    dl = {b: sub(rbar[vertex], rbar[b]) for b in B}
    ydel = sadd([mul(W[b], dl[b]) for b in B])
    gV = mul(mul(sub(ONE, EP), EP), ydel)
    EP2 = mul(EP, EP)
    Ghat = mul(mul(sub(ONE, EP), sub(ONE, EP)), mul(ydel, ydel))
    gb = {}
    for b in B:
        gb[b] = mul(mul(EP, W[b]), add(mul(c(Fr(-1)), dl[b]), mul(EP, ydel)))
        Ghat = add(Ghat, div(mul(gb[b], gb[b]), EP2))
    tot = None
    for q in range(3):
        pgn = mul(mul(P[vertex], gV), mul(EP, Del[q]))
        for b in B:
            pgn = add(pgn, mul(mul(P[b], gb[b]), n[q][b]))
        t = div(div(mul(c(MU136[q] * KAP), pgn), EP2), s[q])
        tot = t if tot is None else add(tot, t)
    V = None
    SY = None
    for q in range(3):
        num = sub(mul(sub(ONE, EP), Del[q]),
                  add(mul(mul(W[B[0]], W[B[0]]), n[q][B[0]]),
                      mul(mul(W[B[1]], W[B[1]]), n[q][B[1]])))
        t = div(mul(c(MU136[q] * KAP), mul(sub(ONE, EP), num)), s[q])
        V = t if V is None else add(V, t)
        sy = sub(mul(W[B[0]], n[q][B[0]]), mul(W[B[1]], n[q][B[1]]))
        SY = mul(c(MU136[q]), sy) if SY is None else add(SY, mul(c(MU136[q]), sy))
    return tot, Ghat, V, SY


def float_direct(ee, yy):
    rr = [[float(x) for x in r] for r in R136]
    mus = [float(x) for x in MU136]
    pi = [ee * yy, 1 - ee, ee * (1 - yy)]
    rbar = [sum(mus[q] * rr[q][a] for q in range(3)) for a in range(3)]
    J = sum(pi[a] * rbar[a] for a in range(3))
    Ph = [0.0] * 3
    for q in range(3):
        r_ = sum(pi[a] * rr[q][a] for a in range(3))
        t = [rr[q][a] - r_ for a in range(3)]
        sg = math.sqrt(sum(pi[a] * t[a] ** 2 for a in range(3)))
        for a in range(3):
            Ph[a] += (2 / 3) * mus[q] * t[a] / sg
    F = [pi[a] * Ph[a] for a in range(3)]
    pF = sum(pi[a] * F[a] for a in range(3))
    gJ = [pi[a] * (rbar[a] - J) for a in range(3)]
    return (sum(gJ[a] * F[a] for a in range(3)) / ee ** 1.5,
            sum(g * g for g in gJ) / ee ** 2,
            pi[1] * (F[1] - pF) / ee ** 1.5)


# ---------------------------------------------------------------- covers
def geom(a, b, ratio, first=None):
    out = []
    if a == 0:
        out.append((Fr(0), first))
        x = first
    else:
        x = a
    while x < b:
        y = min(x * ratio, b)
        out.append((x, y))
        x = y
    if not out:
        out.append((a, b))
    return out


def cert2(eps0=Fr(7, 10)):
    print("=" * 78)
    print("CERT-2   instance 13.6'  (vertex e_1 chart, eps <= 7/10, y = pi_0/(pi_0+pi_2))")
    worst = 0.0
    for (ee, yy) in ((0.5, 0.3), (0.1, 0.7), (0.01, 0.5), (1e-4, 0.9),
                     (0.7, 0.6), (1e-6, 1e-3)):
        Q, G, V, SY = chart(c(Fr(ee)), c(Fr(yy)))
        q0, g0, v0 = float_direct(ee, yy)
        for got, want in ((Q, q0), (G, g0), (V, v0)):
            worst = max(worst, abs(float(got[0]) - want) / max(1e-300, abs(want)))
    print("  closed forms vs. direct ODE evaluation, max rel. dev = %.2e" % worst)

    es = geom(Fr(0), eps0, Fr(110, 100), first=Fr(1, 10 ** 7))
    ys = geom(Fr(54, 100), Fr(4, 7), Fr(1002, 1000))
    ys3 = geom(Fr(50, 100), Fr(54, 100), Fr(1002, 1000))
    # one pass: evaluate the chart once per box and test all four conditions
    res = {'a': True, 'b': True, 'b2': True, 'c': True}
    cnt = {k: [0, 0] for k in res}      # [pass, fail]
    bad_ex = {}
    grid = []
    ys3set = set(ys3)
    allY = list(ys) + [Y for Y in ys3 if Y not in ys]
    for E in es:
        for Y in allY:
            try:
                Q, G, V, SY = chart(E, Y)
                ratio = div(Q, G)
            except ZeroDivisionError:
                for k in cnt:
                    cnt[k][1] += 1
                    res[k] = False
                continue
            tests = {'a': V[0] >= 0, 'b': SY[0] <= 0,
                     'c': ratio[0] >= Fr(1, 10)}
            if Y in ys3set:
                tests['b2'] = SY[0] >= 0
            for k, ok in tests.items():
                cnt[k][0 if ok else 1] += 1
                if not ok:
                    res[k] = False
                    bad_ex.setdefault(k, (E, Y))
    names = {'a': '(a) dot(pi_1) >= 0        on {eps<=7/10, 0.54<=y<=4/7}',
             'b': '(b) dot(y)    <= 0        on {eps<=7/10, 0.54<=y<=4/7}',
             'b2': '(b2) dot(y)   >= 0        on {eps<=7/10, 0.50<=y<=0.54}',
             'c': '(c) Q >= (1/10)||gradJ||^2 on {eps<=7/10, 0.54<=y<=4/7}'}
    for k in ('a', 'b', 'b2', 'c'):
        print("  %s" % names[k])
        print("      boxes %d : pass %d , fail %d"
              % (cnt[k][0] + cnt[k][1], cnt[k][0], cnt[k][1]))
        if k in bad_ex:
            E, Y = bad_ex[k]
            print("      first failing box eps[%.2e,%.2e] y[%.2e,%.2e]"
                  % (float(E[0]), float(E[1]), float(Y[0]), float(Y[1])))
    return res['a'] and res['b'] and res['b2'] and res['c']


# ==========================================================================
# CERT-1  (edge strip {0 < pi_2 <= pi_0/100}, theta(p, p/100) >= 9/20)
# ==========================================================================
D1 = [Fr(2), Fr(-1), Fr(-10)]
E1 = [Fr(1), Fr(-2), Fr(10)]
MU1 = [Fr(1, 2), Fr(3, 10), Fr(1, 5)]


def theta_curve(P, SS):
    """enclosure of Theta = dot(pi_0)/(s sqrt p) for pi=(p,1-p-s,s),
       with the 1/s singularity removed by the exact rationalisation
       (1/s) n/sigma = d^2 G / ( sigma |d| u ( n |d| u + alpha d sigma ) ),
       G = (p(1-p) n^2 - alpha^2 sigma^2)/s ,  u = sqrt(p(1-p))."""
    u = sq(mul(P, sub(ONE, P)))
    pi1 = sub(sub(ONE, P), SS)
    Phit = [None, None]
    Ph2 = None
    for q in range(3):
        dq, eq = D1[q], E1[q]
        sig2 = add(mul(mul(P, sub(ONE, P)), c(dq * dq)),
                   add(mul(SS, c(eq * eq)), mul(mul(P, SS), c(-2 * dq * eq))))
        sig2 = sub(sig2, mul(mul(SS, SS), c(eq * eq)))
        sig = sq(sig2)
        for j, al in enumerate([sub(ONE, P), mul(c(Fr(-1)), P)]):
            n = sub(mul(al, c(dq)), mul(SS, c(eq)))
            pu = mul(P, sub(ONE, P))
            num = sub(mul(pu, mul(n, n)), mul(mul(al, al), sig2))
            G = div(num, SS)
            cc = mul(mul(n, c(abs(dq))), u)
            cd = mul(mul(al, c(dq)), sig)
            den = mul(mul(sig, mul(c(abs(dq)), u)), add(cc, cd))
            t = div(mul(mul(c(MU1[q]), c(dq * dq)), mul(G, c(KAP))), den)
            Phit[j] = t if Phit[j] is None else add(Phit[j], t)
        n2 = sub(c(eq), add(mul(P, c(dq)), mul(SS, c(eq))))
        t2 = div(mul(c(MU1[q] * KAP), n2), sig)
        Ph2 = t2 if Ph2 is None else add(Ph2, t2)
    inner = sub(mul(mul(P, sub(ONE, P)), Phit[0]), mul(mul(pi1, pi1), Phit[1]))
    return div(sub(mul(P, inner), mul(mul(P, SS), Ph2)), sq(P))


def cert1(target=Fr(9, 20)):
    print("=" * 78)
    print("CERT-1   Theta(p, p/100) >= 9/20   for 0 < p <= 1/2")
    print("         (curve certificate; the full strip {0<s<=p/100} needs dTheta/ds<=0,")
    print("          which is verified numerically but NOT certified here)")

    def ref(pp, ss):
        pi = [pp, 1 - pp - ss, ss]
        rr = [[1.0, -1.0, 0.0], [0.0, 1.0, -1.0], [-10.0, 0.0, 10.0]]
        mus = [0.5, 0.3, 0.2]
        Ph = [0.0] * 3
        for q in range(3):
            rb = sum(pi[a] * rr[q][a] for a in range(3))
            t = [rr[q][a] - rb for a in range(3)]
            sg = math.sqrt(sum(pi[a] * t[a] ** 2 for a in range(3)))
            for a in range(3):
                Ph[a] += (2 / 3) * mus[q] * t[a] / sg
        m2 = sum(pi[a] ** 2 * Ph[a] for a in range(3))
        return pi[0] * (pi[0] * Ph[0] - m2) / (ss * math.sqrt(pp))

    worst = 0.0
    for (pp, ss) in ((0.4, 0.004), (0.1, 0.001), (0.5, 0.005), (0.01, 1e-4)):
        worst = max(worst, abs(float(theta_curve(c(Fr(pp)), c(Fr(ss)))[0]) - ref(pp, ss)))
    print("         closed form vs. direct evaluation, max abs dev = %.2e" % worst)
    ps = geom(Fr(0), Fr(1, 2), Fr(105, 100), first=Fr(1, 10 ** 8))
    ok = bad = 0
    arg = None
    for P in ps:
        S = mul(P, c(Fr(1, 100)))
        try:
            z = theta_curve(P, S)
        except ZeroDivisionError:
            bad += 1
            continue
        if z[0] >= target:
            ok += 1
        else:
            bad += 1
            if arg is None or z[0] < arg[0]:
                arg = (z[0], P)
    print("         curve boxes %d : pass %d , fail %d" % (ok + bad, ok, bad))
    if arg:
        print("         worst p in [%.3e,%.3e]  lower %.5f"
              % (float(arg[1][0]), float(arg[1][1]), float(arg[0])))
    return bad == 0


if __name__ == "__main__":
    a = cert2()
    b = cert1()
    print("=" * 78)
    print("SUMMARY   CERT-2 (instance 13.6') %s   CERT-1 (Lemma 13.12 curve) %s"
          % ("PASS" if a else "FAIL", "PASS" if b else "FAIL"))
    sys.exit(0 if (a and b) else 1)
