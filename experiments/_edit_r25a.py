import io

p = '/home/ithea/projects/rl/grpo/experiments/r25_t3_cert.py'
s = io.open(p, encoding='utf-8').read()
i = s.index("    # ---- 2) interval certificate")
j = s.index("    print(\"  4. eps_1 = kappa_G inf|Phi| / sup M_Theta = %.6f\" % eps1)")

new = '''    # ---- 2) inf |Phi| on {|y-y*| >= delta}, delta = 1/10, INCLUDING the corners
    #      rigorous: cover the (slightly enlarged) rational set D' = {|y-ys| >= 1/10 - 1e-9}
    #      by rational boxes and take the distance of each enclosure from 0.
    #      (the analytic reduction of the inf to the two endpoints is in the write-up:
    #       Phi' is unimodal with inflection at (y/(1-y))^{3/2} = mu_1/mu_2, and the two
    #       intervals lie on opposite sides of it.)
    yv = sp.symbols('y')
    Phi_y = MU[0] * (2 * yv - 1) - MU[1] * sp.sqrt(yv) + MU[2] * sp.sqrt(1 - yv)
    ys = YSTAR
    margin = Fr(1, 10 ** 9)
    a = ys - (Fr(1, 10) - margin)
    b = ys + (Fr(1, 10) - margin)
    print("  2. inf|Phi| on {|y-y*|>=1/10} (corners included), interval certificate")
    print("     D' = [0,%.10f] u [%.10f,1]  (superset of the true set)" % (float(a), float(b)))
    N = 3000
    infl = None
    arg = None
    nbox = 0
    for (L, R) in ((Fr(0), a), (b, Fr(1))):
        for i2 in range(N):
            lo = L + (R - L) * Fr(i2, N)
            hi = L + (R - L) * Fr(i2 + 1, N)
            v = iv_expr(Phi_y, {yv: Iv(lo, hi)})
            nbox += 1
            if v.lo > 0:
                d = v.lo
            elif v.hi < 0:
                d = -v.hi
            else:
                d = Fr(0)
            if infl is None or d < infl:
                infl, arg = d, (float(lo), float(hi))
    print("     boxes: %d ;  inf|Phi| >= %.8f  (box [%.6f,%.6f])"
          % (nbox, float(infl), arg[0], arg[1]))
    print("     endpoints: |Phi(0)|=%.4f |Phi(1)|=%.4f"
          % (abs(float(MU[0] * (-1) - 0 + MU[2])), abs(float(MU[0] - MU[1]))))

    # ---- 3) M_Theta on the SELF-CONSISTENT range: fixed point  s_max = sqrt(eps_1)
    #      eps_1 depends on M_Theta(s_max) and s_max depends on eps_1, so iterate
    #          s <- sqrt( kappa_G inf|Phi| / M_Theta(s) )
    #      from s = 0.3, always rounding s UP and adding a safety factor, and stop when
    #      the new s is below the old one.  The final box [0, s_max] then covers
    #      eps <= s_max^2 >= eps_1 (checked below).
    KINF = float(KAP) * float(infl)     # kappa_G * inf|Phi|

    def M_of(SMf):
        SMq = Fr(SMf).limit_denominator(10 ** 6)
        worst = None
        argw = None
        nb = 0
        for i3 in range(200):
            y0 = Fr(i3, 200)
            y1 = Fr(i3 + 1, 200)
            v = iv_expr(cf, {s: Iv(Fr(0), SMq), y: Iv(y0, y1)})
            nb += 1
            hi = max(abs(v.lo), abs(v.hi))
            if worst is None or hi > worst:
                worst, argw = hi, (y0, y1)
        return float(worst), argw, nb

    print("  3. fixed point  s_max = sqrt(eps_1),  eps_1 = kappa_G inf|Phi| / M_Theta(s_max)")
    SMf = 0.3
    hist = []
    for it in range(8):
        Mv, argw, nb = M_of(SMf)
        e1 = KINF / Mv
        sn = e1 ** 0.5
        hist.append((SMf, Mv, e1, sn))
        print("     iter %d: s <= %.6f  M_Theta <= %.6f  eps_1 = %.6f  sqrt(eps_1) = %.6f  %s"
              % (it, SMf, Mv, e1, sn, "DONE" if sn <= SMf else ""))
        if sn <= SMf:
            break
        SMf = sn * 1.002          # round up + safety factor
    # final certified box: a clean decimal above the last iterate
    SMf = float(Fr(SMf).limit_denominator(1000)) + 0.001
    Mv, argw, nb = M_of(SMf)
    M = Fr(Mv).limit_denominator(10 ** 6)
    print("     final box: s in [0, %.4f] (eps <= %.6f), %d y-boxes x 1 s-box"
          % (SMf, SMf ** 2, nb))
    print("     sup |(Theta-Theta_0)/eps| <= %.6f   (worst y-box [%s,%s])"
          % (float(M), argw[0], argw[1]))

'''
s = s[:i] + new + s[j:]
io.open(p, 'w', encoding='utf-8').write(s)
print("rewrote sections 2-3")
