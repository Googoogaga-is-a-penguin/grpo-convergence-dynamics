#!/usr/bin/env python3
"""R19 exploration 6: numbers for the two certificates.

(1) Theta(u) = Lambda_{e_1}(u)/(1-u)  in the RATIONALISED, well-conditioned form
        Theta = kappa * sum_q mu_q * poly_q(u) / ( s_q (T_q + R_q s_q) )
    poly_q := (T_q^2 - R_q^2 s_q^2)/(1-u)   (exact polynomial division)
    R_q = T_q(1)/s_q(1) = 2 sgn(Delta_{q,0})   -- CONSTANT on the ball
    and sum_q mu_q R_q = 0 (the degenerate-edge condition).
(2) The final scalar Lambda_cert := (ghat0*s11 - s10*ghat1)(al0*ghat1 - al1*ghat0).
"""

import random
import sys

MU = [0.5, 0.3, 0.2]
D0 = [[-2.0, -1.0], [1.0, 2.0], [10.0, -10.0]]
ETA = 1.0 / 200
SGN0 = [-1.0, 1.0, 1.0]        # sgn Delta_{q,0} on the ball


def theta_rat(u, D):
    v = 1 - u
    if u <= 0.0 or u >= 1.0:
        # endpoints: straight limit (no 0/0 in the rationalised form there)
        tot = 0.0
        for q in range(3):
            d0, d2 = D[q]
            T = u * (1 + u) * d0 + v * (1 + v) * d2
            s = (u * d0 * d0 + v * d2 * d2) ** 0.5
            tot += MU[q] * T / s
        return (2.0 / 3.0) * tot / (1 - u) if u < 1 else -0.75
    tot = 0.0
    for q in range(3):
        d0, d2 = D[q]
        T = u * (1 + u) * d0 + v * (1 + v) * d2
        s2 = u * d0 * d0 + v * d2 * d2
        s = s2 ** 0.5
        R = 2 * SGN0[q]
        poly = (T * T - R * R * s2) / (1 - u)
        tot += MU[q] * poly / (s * (T + R * s))
    return (2.0 / 3.0) * tot


def lam_cert(D):
    U = [MU[q] * D[q][0] for q in range(3)]
    W = [MU[q] * D[q][1] for q in range(3)]
    c = [U[1] * W[2] - U[2] * W[1], U[2] * W[0] - U[0] * W[2], U[0] * W[1] - U[1] * W[0]]
    d = [D[q][0] - D[q][1] for q in range(3)]
    t00 = c[0] * D[0][1]
    t01 = c[0] * (D[0][0] - D[0][1])
    t10 = c[1] * D[1][1]
    t11 = c[1] * (D[1][0] - D[1][1])
    t20 = c[2] * D[2][1]
    t21 = c[2] * (D[2][0] - D[2][1])
    s10, s11 = t00 + t10, t01 + t11                # t_1 + t_2
    s30, s31 = t20 - t10, t21 - t11                # t_3 - t_2
    al0, al1 = (t00 - t10) * s11, (t01 - t11) * s11   # tilde A_1 = (t_1-t_2)*s11
    be0, be1 = (t20 + t10) * s31, (t21 + t11) * s31   # tilde A_3 = (t_3+t_2)*s31
    B1 = c[0] ** 2 * d[0] ** 2 - c[1] ** 2 * d[1] ** 2
    B3 = c[2] ** 2 * d[2] ** 2 - c[1] ** 2 * d[1] ** 2
    gh0 = al0 * B3 - be0 * B1
    gh1 = al1 * B3 - be1 * B1
    Lam = (gh0 * s11 - s10 * gh1) * (al0 * gh1 - al1 * gh0)
    return Lam, dict(c=c, B1=B1, B3=B3, s10=s10, s11=s11, al=(al0, al1), gh=(gh0, gh1),
                     s30=s30, s31=s31)


def main():
    print("=" * 78)
    print("(1) Theta(u) = Lambda_{e_1}/(1-u), rationalised form, base pool")
    Db = [row[:] for row in D0]
    print("    %6s %14s %14s %14s" % ("u", "Theta_rat", "Lam_0/(1-u) direct", "diff"))
    for uu in (0.0, 0.15, 0.3, 0.41, 0.6, 0.8, 0.9, 0.99, 1.0):
        v = 1 - uu
        direct = 0.0
        for q in range(3):
            d0, d2 = Db[q]
            T = uu * (1 + uu) * d0 + v * (1 + v) * d2
            s = (uu * d0 * d0 + v * d2 * d2) ** 0.5
            direct += MU[q] * T / s
        direct = (2.0 / 3.0) * direct
        tt = theta_rat(uu, Db)
        ref = direct / (1 - uu) if uu < 1 else float('nan')
        print("    %6.2f %14.9f %14.9f %14.2e" % (uu, tt, ref, tt - ref))
    print("-" * 78)
    print("(2) Lambda_cert and the sign pieces, base pool")
    Lam, aux = lam_cert(Db)
    print("    c      = %s" % ["%.6f" % x for x in aux['c']])
    print("    B1 = %.6f   B3 = %.6f   s11 = %.6f" % (aux['B1'], aux['B3'], aux['s11']))
    print("    tildeA1 = %s   ghat = %s" % (["%.6f" % x for x in aux['al']],
                                            ["%.6f" % x for x in aux['gh']]))
    print("    Lambda_cert = %.6e" % Lam)
    print("-" * 78)
    print("(3) sweeps over the ball")
    rng = random.Random(11)
    worst_th = -1e9
    worst_lam = 1e300
    worst_c = -1e9
    worst_B1 = -1e9
    worst_s11 = 1e300
    n = 3000
    for tr in range(n):
        D = [[D0[q][b] + rng.uniform(-2 * ETA, 2 * ETA) for b in range(2)] for q in range(3)]
        for i in range(61):
            uu = i / 60.0
            if uu >= 1:
                continue
            worst_th = max(worst_th, theta_rat(uu, D))
        Lam, aux = lam_cert(D)
        worst_lam = min(worst_lam, Lam)
        worst_c = max(worst_c, max(aux['c']))
        worst_B1 = max(worst_B1, aux['B1'])
        worst_s11 = min(worst_s11, aux['s11'])
    print("    max Theta over ball x u   = %+.9f   (need <= -c0)" % worst_th)
    print("    min Lambda_cert over ball = %.6e   (need > 0)" % worst_lam)
    print("    max c_q (need < 0)        = %.6f" % worst_c)
    print("    max B1  (need < 0)        = %.6f" % worst_B1)
    print("    min s11 (need > 0)        = %.6f" % worst_s11)
    return 0


if __name__ == "__main__":
    sys.exit(main())
