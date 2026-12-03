import io

p = '/home/ithea/projects/rl/grpo/experiments/r25_t3_cert.py'
s = io.open(p, encoding='utf-8').read()

old = s[s.index("    # ---- 6) Lambda(y*) and the rate constant : interval Newton"):s.index("    return ok and eps1 > 0")]

new = '''    # ---- 6) Lambda(y*) and the rate constant : interval Newton, with the three certificates
    from decimal import Decimal, getcontext
    getcontext().prec = 45

    def dec(q):
        return Decimal(q.numerator) / Decimal(q.denominator)

    yv2 = sp.symbols('yv2', positive=True)
    Phi2 = MU_F[0] * (2 * yv2 - 1) - MU_F[1] * sp.sqrt(yv2) + MU_F[2] * sp.sqrt(1 - yv2)
    dPhi2 = 2 * MU_F[0] - MU_F[1] / (2 * sp.sqrt(yv2)) - MU_F[2] / (2 * sp.sqrt(1 - yv2))
    lam2 = (MU_F[0] * (yv2 * yv2 + (1 - yv2) ** 2) - MU_F[1] * yv2 ** sp.Rational(3, 2)
            - MU_F[2] * (1 - yv2) ** sp.Rational(3, 2))
    print("  6. Lambda(y*) by interval Newton")
    # (i) a sign change on the initial bracket
    p_lo = iv_expr(Phi2, {yv2: Iv(Fr(60, 100))})
    p_hi = iv_expr(Phi2, {yv2: Iv(Fr(62, 100))})
    print("     Phi(0.60) in [%s, %s] ; Phi(0.62) in [%s, %s]  (sign change: %s)"
          % (dec(p_lo.lo), dec(p_lo.hi), dec(p_hi.lo), dec(p_hi.hi),
             p_lo.hi < 0 < p_hi.lo))
    ok &= (p_lo.hi < 0 and p_hi.lo > 0)
    # (ii) the derivative does not vanish on the bracket  => the Newton step is well defined
    dY = iv_expr(dPhi2, {yv2: Iv(Fr(60, 100), Fr(62, 100))})
    ok &= (dY.lo > 0)
    print("     Phi'(bracket) in [%s, %s]  (strictly positive: %s)"
          % (dec(dY.lo), dec(dY.hi), dY.lo > 0))
    Y = Iv(Fr(60, 100), Fr(62, 100))
    for _ in range(120):
        mid = (Y.lo + Y.hi) / 2
        N = Iv(mid) - iv_expr(Phi2, {yv2: Iv(mid)}) / iv_expr(dPhi2, {yv2: Y})
        lo = max(N.lo, Y.lo)
        hi = min(N.hi, Y.hi)
        if lo > hi:
            raise RuntimeError("interval Newton emptied the bracket")
        Y = Iv(lo, hi)
        if Y.hi - Y.lo < Fr(1, 10 ** 30):
            break
    # (iii) the certificate closes only if 0 is in Phi(Y)
    PY = iv_expr(Phi2, {yv2: Y})
    print("     0 in Phi(Y): %s   (Phi(Y) in [%s, %s])"
          % (PY.lo <= 0 <= PY.hi, dec(PY.lo), dec(PY.hi)))
    ok &= (PY.lo <= 0 <= PY.hi)
    LamY = 2 * iv_expr(lam2, {yv2: Y})          # Lambda = 3*kappa_G*lambda~ = 2*lambda~
    RR = Iv(Fr(4)) / (LamY * LamY)
    print("     y* in [%s,\\n            %s]" % (dec(Y.lo), dec(Y.hi)))
    print("     width(y*) = %.3e" % float(Y.hi - Y.lo))
    print("     Lambda in [%s, %s]  (width %.3e)"
          % (dec(LamY.lo), dec(LamY.hi), float(LamY.hi - LamY.lo)))
    print("     4/Lambda^2 in [%s, %s]  (width %.3e)"
          % (dec(RR.lo), dec(RR.hi), float(RR.hi - RR.lo)))
    print("=" * 78)
    eps1_thm = SMf ** 2                       # the theorem uses the box bound, not the fixed point
    print("  sup M_Theta = %.6f ;  g0 = %.3f ;  s_max = %.6f (s_max^2 = %.6f)" % (float(M_up), float(G0), SMf, eps1_thm))
    print("  fixed-point eps_1 = %.6f (only used to choose s_max) ; theorem eps_1 = s_max^2 = %.6f"
          % (float(eps1), eps1_thm))
    print("  Lambda(y*) in [%s, %s]" % (dec(LamY.lo), dec(LamY.hi)))
    print("  => for every pi(0) with 1-pi_a(0) < %.6f :  pi(t)->e_a , 1-pi_a ~ 4/(Lambda^2 t^2), 4/Lambda^2 in [%s, %s]"
          % (eps1_thm, dec(RR.lo), dec(RR.hi)))
'''
s = s.replace(old, new, 1)
io.open(p, 'w', encoding='utf-8').write(s)
print("section 6 rewritten; lam_star removed:", "lam_star" not in s)
