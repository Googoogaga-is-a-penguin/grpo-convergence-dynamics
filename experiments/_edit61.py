import io

p = '/home/ithea/projects/rl/grpo/experiments/r27_k4.py'
s = io.open(p, encoding='utf-8').read()

old_start = s.index('    print("S1b the Holder line')
old_end = s.index('    # ------------------------------------------------------------ S2')
new = '''    print("S1c  Lemma A / Lemma B residuals  +  the rational proof of sup g(S) <= sqrt(1.05)")
    # (A) Lemma A:  sup_y Psi(y) <= m^{1/4},  Psi = [sum y^{2/3}(1+y)^{4/3}]^{3/4}/(1+S2)
    rng = RNG(7)
    for m in (2, 3, 4, 5, 6):
        best = 0.0
        for _ in range(20000):
            y = rng.dirichlet(m)
            v = (sum(y[c] ** (2 / 3) * (1 + y[c]) ** (4 / 3) for c in range(m))) ** 0.75 \\
                / (1 + sum(x * x for x in y))
            best = max(best, v)
        print("    A: m=%d  sup Psi / m^(1/4) = %.12f  (<=1: %s)"
              % (m, best / m ** 0.25, best <= m ** 0.25 + 1e-9))
        ok &= (best <= m ** 0.25 + 1e-9)
    # (B) Lemma B:  R(mu^2/|mu|^2) = |mu_-a|_2
    for name, mu_s in POOLS:
        mu = res[name]['mu']
        m = res[name]['m']
        nrm = sum(mu[c] * mu[c] for c in range(1, m + 1))
        if nrm <= 0:
            continue
        yv = [0.0] + [mu[c] * mu[c] / nrm for c in range(1, m + 1)]
        num = sum(mu[c] * (yv[c] ** 0.5) * (1 + yv[c]) for c in range(1, m + 1))
        S2 = sum(yv[c] * yv[c] for c in range(1, m + 1))
        Rv = num / (1 + S2)
        print("    B: %-11s  R(mu^2/|mu|^2) - |mu_-a|_2 = %+.3e" % (name, Rv - nrm ** 0.5))
        ok &= abs(Rv - nrm ** 0.5) < 1e-12
    # (C) rational proof:  h(t) = 1/20 + t^2/10 + 21 t^4/20 - t^3 >= 0 on [0,1]
    #     h'(t)=0  <=>  21 t^2 - 15 t + 1 = 0  <=>  t = (15 -+ sqrt(141))/42
    P = 10 ** 40
    s_lo = Fr(_math.isqrt(141 * P * P), P)
    s_hi = Fr(_math.isqrt(141 * P * P) + 1, P)
    t1 = ((Fr(15) - s_hi) / 42, (Fr(15) - s_lo) / 42)
    t2 = ((Fr(15) + s_lo) / 42, (Fr(15) + s_hi) / 42)

    def hlo(a, b):
        return Fr(1, 20) + Fr(1, 10) * a * a + Fr(21, 20) * (a ** 4) - (b ** 3)

    print("    C: sqrt(141) in [%.20f, %.20f]" % (float(s_lo), float(s_hi)))
    print("       t1 in [%.20f, %.20f] ; t2 in [%.20f, %.20f]"
          % (float(t1[0]), float(t1[1]), float(t2[0]), float(t2[1])))
    print("       h(0)=1/20=0.05 exact ; h(1)=1/5=0.2 exact ; h(t1) >= %.20f ; h(t2) >= %.20f"
          % (float(hlo(*t1)), float(hlo(*t2))))
    ok &= (hlo(*t1) > 0 and hlo(*t2) > 0)

'''
s = s[:old_start] + new + s[old_end:]
io.open(p, 'w', encoding='utf-8').write(s)
print("S1c inserted; S1b removed")
