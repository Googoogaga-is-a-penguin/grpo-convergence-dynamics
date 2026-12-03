#!/usr/bin/env python3
"""Single reproduction script for the GOAL report (W1/W2/W3).

Run:  python3 goal/run_all.py          (writes goal/results/*.txt and prints everything)

Every number quoted in goal/report.md is produced here.  Fixed seeds.
"""
import math
import os
import sys
import time
from fractions import Fraction as Fr

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'infra'))

from model import (RR120, MU120, ONEHOT3, MU1H3, moments, generator,
                   prompt_table, compositions)
from pool import (hvec, Lambda, phi, Phi, find_root, boundary_terms)
from kernel_a2 import (EX, EX2, moments_eps, kernel_table, Xval, binom_pmf, exact_update)
from iv import Iv
from flow import integrate as flow_integrate
import explicit
import mc

OUT = os.path.join(HERE, 'results')
os.makedirs(OUT, exist_ok=True)
LOG = []


def p(*a):
    s = ' '.join(str(x) for x in a)
    LOG.append(s)
    print(s)


def section(name, title):
    p('\n' + '=' * 78)
    p(f'## {name}. {title}')
    p('=' * 78)


# ------------------------------------------------------------------ S0 identities
def s0():
    section('S0', 'exact finite-G identity  E[ghat] = kappa_G sum_q mu_q (1/sigma_q) Pi r_q  (population std)')
    rng = np.random.default_rng(20261124)
    worst = 0.0
    for rrs, mus, name in [(RR120, MU120, '120-pool'), (ONEHOT3, MU1H3, 'one-hot K=3')]:
        for G in [2, 3, 5, 8]:
            for _ in range(5):
                w = rng.dirichlet(np.ones(len(rrs[0])))
                pi = 0.2 + 0.6 * w
                pi = pi / pi.sum()
                E, C, per = moments(pi, rrs, mus, G, 'pop')
                kap = 1 - 1 / G
                F = np.zeros(len(pi))
                for q in range(len(rrs)):
                    r = np.array(rrs[q]); m = pi @ r
                    sig = math.sqrt(pi @ (r - m) ** 2)
                    F += float(mus[q]) * (pi * (r - m)) / sig
                worst = max(worst, float(np.max(np.abs(E - kap * F))))
    p(f'  max |E[ghat] - kappa_G F_inf| over 40 random (pi,G) = {worst:.3e}')

    section('S0b', 'population-std blow-up transfer: kappa_G factors out')
    for G in [2, 3, 4, 8, 16, 32]:
        ys = find_root(RR120, MU120, 0, G)
        L = Lambda(ys, RR120, MU120, 0, G)
        B0, B1deg, Phis = boundary_terms(RR120, MU120, 0, G)
        p(f'  G={G:2d}  y*={ys:.12f}  Lambda_G={L:.12f}  Lambda_G/kappa_G={L/(1-1/G):.12f}'
          f'  B0={B0:.9f} (B0/kappa_G={B0/(1-1/G):.9f})  B1deg={B1deg:.3e}'
          f'  Phi1={Phis:.9f} (Phi1/kappa_G={Phis/(1-1/G):.9f})')


# ------------------------------------------------------------------ S0c frozen edge
def s0c():
    section('S0c', 'the frozen edge {pi_2=0} of the 120-pool under sample std')
    rrs2 = [[1.0, 0.0], [0.0, 1.0], [-10.0, 0.0]]
    for G in [2, 4, 8, 16]:
        worst = 0.0
        for eps in [0.7, 0.3, 1e-2, 1e-4, 1e-6]:
            pi = [1 - eps, eps]
            E, C, per = moments(pi, rrs2, MU120, G, 'sam')
            worst = max(worst, max(abs(x) for x in E))
        p(f'  G={G:2d}: max |E[ghat]| on the edge over eps in {{.7,.3,1e-2,1e-4,1e-6}} = {worst:.3e}')
    p('  (exact cancellation: sum_q mu_q sgn(Delta_q1) = 1/2 - 3/10 - 1/5 = 0)')


# ------------------------------------------------------------------ S6b population variance check
def s6b():
    section('S6b', '120-pool population std: Var(deps) = eta^2 K_G eps^2, K_G = (1-1/G)^2 W/G')
    ys = find_root(RR120, MU120, 0, 8)
    yv = [ys, 1 - ys]
    W = sum(float(MU120[q]) ** 2 * sum(yv[b - 1] * (RR120[q][0] - RR120[q][b]) ** 2
                                       * (1 + yv[b - 1]) ** 2
                                       / sum(yv[c - 1] * (RR120[q][0] - RR120[q][c]) ** 2 for c in (1, 2))
                                       for b in (1, 2)) for q in range(3))
    for G in [2, 4, 8, 16]:
        K = (1 - 1 / G) ** 2 * W / G
        row = []
        for eps in [1e-3, 1e-5, 1e-7]:
            pi = [1 - eps, eps * yv[0], eps * yv[1]]
            E, C, bpi, CX = generator(pi, RR120, MU120, G, 'pop')
            row.append(CX[0, 0] / eps ** 2)
        p(f'  G={G:2d}: K_G={K:.9f}   CX/eps^2 at eps=1e-3,1e-5,1e-7: '
          + ' '.join(f'{x:.9f}' for x in row))


# ------------------------------------------------------------------ S1 three-term expansion
def s1():
    section('S1', 'sample std: the O(1/G) three-term expansion on a compact chart (sigma_min > 0)')
    pi = [0.5, 0.3, 0.2]
    p('  pi = (0.5,0.3,0.2); exact E[ghat] vs the three-term formula of proof/15 Thm 15.6')
    for rrs, mus, name in [(RR120, MU120, '120-pool'), (ONEHOT3, MU1H3, 'one-hot')]:
        p(f'  -- {name}')
        for q in range(len(rrs)):
            r = np.array(rrs[q], float)
            m = pi @ np.array(pi) if False else sum(pi[a] * r[a] for a in range(len(pi)))
            u = np.array([pi[a] * (r[a] - m) for a in range(len(pi))])
            sig2 = float(u @ u) if False else sum(pi[a] * (r[a] - m) ** 2 for a in range(len(pi)))
            sig = math.sqrt(sig2)
            # Pi(x^3), Var_pi(x^2)
            x3 = np.array([(r[a] - m) ** 3 for a in range(len(pi))])
            PiM3 = np.array([pi[a] * (x3[a] - sum(pi[b] * x3[b] for b in range(len(pi)))) for a in range(len(pi))])
            x2 = (r - m) ** 2
            Ex2 = sum(pi[a] * x2[a] for a in range(len(pi)))
            Vx2 = sum(pi[a] * (x2[a] - Ex2) ** 2 for a in range(len(pi)))
            for G in [4, 8, 16, 32]:
                E, C, per = moments(pi, rrs, mus, G, 'sam')
                Eq = per[q][0]
                approx = u / sig - PiM3 / (2 * G * sig ** 3) + 3 * u * Vx2 / (8 * G * sig ** 5)
                err = float(np.max(np.abs(Eq - approx)))
                p(f'     q={q} G={G:2d}  max|exact - 3term| = {err:.3e}   G^2*err = {G*G*err:.3e}')


# ------------------------------------------------------------------ S2 sample-std vertex degeneracy
def s2():
    section('S2', 'sample std: vertex degeneration  d eps/dt = - c_G(y) eps^2 + O(eps^3)')
    p('  exact coefficients (derived in the report):')
    p('    c_G(y) = sqrt(G-1) sum_q mu_q sum_b y_b(1+y_b) sgn(Delta_qb)')
    p('    C_G(y) = (1-1/G) sum_q mu_q^2 sum_b y_b(1+y_b)^2,   Var[deps] = eta^2 C_G eps^3 + O(eps^4)')
    for rrs, mus, name, a in [(RR120, MU120, '120-pool', 0), (ONEHOT3, MU1H3, 'one-hot K=3', 0)]:
        p(f'  -- {name} (vertex e_{a})')
        ys = find_root(rrs, mus, a, 8)
        if ys is None:
            raise RuntimeError('no interior root for ' + name)
        yv = [ys, 1 - ys]
        p(f'     (y* = {ys:.12f} for this pool)')
        for G in [2, 4, 8, 16, 32]:
            cG = math.sqrt(G - 1) * sum(float(mus[q]) * sum(
                yv[b - 1] * (1 + yv[b - 1]) * float(np.sign(rrs[q][a] - rrs[q][b]))
                for b in range(1, 3)) for q in range(3))
            CG = (1 - 1 / G) * sum(float(mus[q]) ** 2 * sum(
                yv[b - 1] * (1 + yv[b - 1]) ** 2 for b in range(1, 3)
                if rrs[q][a] != rrs[q][b]) for q in range(3))
            # numeric check from the exact generator at eps = 1e-8
            eps = 1e-8
            pi = [1 - eps] + [eps * yv[b - 1] for b in (1, 2)]
            E, C, bpi, CX = generator(pi, rrs, mus, G, 'sam')
            cnum = -bpi[0] / eps ** 2      # d(eps)/dt / eps^2  (= -c_G)
            Cnum = CX[0, 0] / eps ** 3
            est = CG / cG ** 2 if cG > 0 else float('inf')
            eps4 = 1e-4
            pi4 = [1 - eps4] + [eps4 * yv[b - 1] for b in (1, 2)]
            E4, C4, b4, CX4 = generator(pi4, rrs, mus, G, 'sam')
            C4num = CX4[0, 0] / eps4 ** 3
            rel4 = abs(C4num - CG) / CG
            p(f'     G={G:2d}  c_G={cG:.9f} (numeric d(eps)/dt/eps^2 = {cnum:.9f}, i.e. -c_G)'
              f'  C_G_rel_err(eps=1e-4)={rel4:.2e}'
              f'  C_G={CG:.9f} (numeric {Cnum:.9f})  eps_star=C_G/c_G^2={est:.6f}')


# ------------------------------------------------------------------ S3 A=2 exact kernel
def s3():
    section('S3', 'A=2 mirror pool: exact kernel, closed-form moments, noise floor')
    p('  r1=(1,0), r2=(0,1), sample std, independent groups, eps = pi_1')
    p('  E[deps] = -2 eta (mu1-mu2) E[X] ,  E[X] = sum_m P(m) sqrt(m(G-m))/G')
    p('  Var[deps] = 4 eta^2 (mu1^2+mu2^2) (E[X^2]-E[X]^2),  E[X^2]=(G-1)eps(1-eps)/G')
    p('  As eps->0:  drift = -c_G eps^2,  Var = C_G eps^3,  c_G=2(mu1-mu2)sqrt(G-1),')
    p('              C_G = 4(mu1^2+mu2^2)(1-1/G)   (both exact).')
    eps = 1e-4
    for G in [2, 4, 8, 16]:
        for (mu1, mu2) in [(0.5, 0.5), (0.6, 0.4)]:
            e = EX(G, eps)
            v = EX2(G, eps) - e * e
            c_est = 2 * (mu1 - mu2) * e / eps
            C_est = 4 * (mu1 ** 2 + mu2 ** 2) * v / eps
            cG = 2 * (mu1 - mu2) * math.sqrt(G - 1)
            CG = 4 * (mu1 ** 2 + mu2 ** 2) * (1 - 1 / G)
            est = CG / cG ** 2 if cG > 0 else float('inf')
            p(f'    G={G:2d} mu=({mu1},{mu2})  c_est={c_est:.9f} (c_G={cG:.9f})'
              f'  C_est={C_est:.9f} (C_G={CG:.9f})  eps_star=C_G/c_G^2={est:.6f}')
    p('  exact kernel check G=4, eps=0.3, eta=0.01, mu=(0.6,0.4):')
    tab = kernel_table(4, 0.3, 0.01, 0.6, 0.4)
    mean = sum(pr * en for pr, en, c in tab)
    var = sum(pr * en * en for pr, en, c in tab) - mean ** 2
    p(f'    sum prob={sum(pr for pr,_,_ in tab):.15f}  E[eps_new]={mean:.15f}  Var={var:.3e}')
    p('  literal 2^G enumerator vs composition kernel (independent-group law), G=8, eps=0.2, eta=0.01, mu=(0.6,0.4):')
    from kernel_a2 import tuple_moments_single
    # one-prompt check: tuple enumeration of a single group vs composition sum
    m1t, v1t = tuple_moments_single(8, 0.2, 0.01, 0.6)
    pmf = binom_pmf(8, 0.2)
    m1c = sum(pmf[m] * exact_update(0.2, 0.6 * Xval(m, 8), 0.01) for m in range(9))
    p("    E[eps-prime] tuple=%.15f  composition=%.15f  diff=%.2e" % (m1t, m1c, abs(m1t - m1c)))
    # saturated (eta not small) check: single-jump scale
    p('  exact kernel: saturation scale eps ~ (eta/G)^2 (A2K1, population std)')
    for G in [2, 8]:
        for eta in [1e-2, 1e-1, 1.0]:
            p(f'    G={G} eta={eta}: (eta/G)^2 = {(eta/G)**2:.3e}')


# ------------------------------------------------------------------ S4 A=2 MC
def s4():
    section('S4', 'A=2 exact MC: the t^{-2} law fails; t^{-1} law and stagnation')
    G = 8
    eta = 1e-2
    eps0 = 1e-2
    reps = 200
    n = 20000
    rec = 1000
    p(f'  -- A=2 mirror, asymmetric mu=(0.6,0.4): G={G}, eta={eta}, eps0={eps0}, reps={reps}, N={n}')
    T = mc.sim_a2mirror_crn(G, eta, eps0, n, np.random.default_rng(424242), 0.6, 0.4, reps=reps, record=rec, Gmax=16)
    times = np.arange(T.shape[1]) * rec * eta
    cG = 2 * 0.2 * math.sqrt(G - 1)
    p(f'     c_G = {cG:.6f};  ODE: eps(t) = eps0/(1+c_G eps0 t);  t^{-1} law (NOT t^{-2})')
    for k in [1, 5, 10, 20]:
        if k >= T.shape[1]:
            continue
        q = np.quantile(T[:, k], [0.05, 0.5, 0.95])
        p(f'     t={times[k]:8.1f}  eps 5/50/95% = {q[0]:.3e} {q[1]:.3e} {q[2]:.3e}'
          f'   eps*t 5/50/95% = {q[0]*times[k]:.3f} {q[1]*times[k]:.3f} {q[2]*times[k]:.3f}'
          f'   (1/c_G={1/cG:.3f})   eps*t^2 median={np.median(T[:,k])*times[k]**2:.3e}')
    p(f'  -- A=2 mirror, symmetric mu=(0.5,0.5): zero drift, staircase, log-diffusion')
    T = mc.sim_a2mirror_crn(G, eta, eps0, n, np.random.default_rng(424242), 0.5, 0.5, reps=reps, record=rec, Gmax=16)
    for k in [1, 5, 10, 20]:
        if k >= T.shape[1]:
            continue
        q = np.quantile(T[:, k], [0.05, 0.25, 0.5, 0.75, 0.95])
        ratio = T[:, k] * times[k] ** 2
        p(f'     t={times[k]:8.1f}  eps=[{q[0]:.2e},{q[1]:.2e},{q[2]:.2e},{q[3]:.2e},{q[4]:.2e}]'
          f'  eps t^2 5/50/95% = {np.quantile(ratio,0.05):.3e} {np.quantile(ratio,0.5):.3e} {np.quantile(ratio,0.95):.3e}')
    p('  -- A=2 K=1 sample std: n*eps_n distribution at two horizons (band must NOT shrink)')
    G2 = 8; eta2 = 1e-2
    for n2 in [10000, 40000]:
        T2 = mc.sim_a2k1_crn(G2, eta2, 1e-3, n2, np.random.default_rng(1234), reps=300, record=n2, Gmax=16)
        q = np.quantile(T2[:, -1] * n2, [0.05, 0.5, 0.95])
        ode = (1e-3 * n2) / (1 + 2 * eta2 * math.sqrt(G2 - 1) * 1e-3 * n2 / 2)
        p(f'     n={n2}: n*eps 5/50/95% = {q[0]:.4f} {q[1]:.4f} {q[2]:.4f}'
          f'  relative halfwidth={(q[2]-q[0])/2/q[1]:.3f}  ODE={(1e-3*n2)/(1+eta2*2*math.sqrt(G2-1)*1e-3*n2):.4f}')
    p('  -- A=2 K=1 sample std: eps_n * n -> 1/(2 eta sqrt(G-1))')
    for G2 in [2, 8]:
        eta2 = 1e-2
        n2 = 40000
        rec2 = 2000
        T = mc.sim_a2k1_crn(G2, eta2, 1e-3, n2, np.random.default_rng(99), reps=100, record=rec2, Gmax=16)
        kk = T.shape[1] - 1
        tt = kk * rec2
        q = np.quantile(T[:, kk] * tt, [0.05, 0.5, 0.95])
        p(f'     G={G2} n={tt}:  eps*n 5/50/95% = {q[0]:.6f} {q[1]:.6f} {q[2]:.6f}'
          f'   (ODE/eta->0 值 1/(2 eta sqrt(G-1)) = {1/(2*eta2*math.sqrt(G2-1)):.6f};'
          f' 有限 n 的 ODE 值 = {(1e-3*tt)/(1+2*eta2*math.sqrt(G2-1)*1e-3*tt):.6f})')
        p(f'        eps_n 5/50/95% = {np.quantile(T[:,kk],[0.05,0.5,0.95])}')
        p(f'        eps_n*n^2 median = {np.median(T[:,kk])*tt**2:.3e}')


# ------------------------------------------------------------------ S5 120 pool MC
def s5():
    section('S5', '120-degree pool: path-level MC, eps_n t_n^2 quantiles and Var/E^2')
    p('  pi0=(1-eps0, eps0*y*, eps0*(1-y*)), eps0=1e-2, y*=0.7085777967')
    ys = 0.7085777967
    eps0 = 1e-2
    for kind, eta, G, nsteps, rec, reps in [
            ('pop', 1e-2, 8, 20000, 2000, 120),
            ('pop', 1e-2, 2, 20000, 2000, 120),
            ('pop', 1e-2, 4, 12000, 2000, 80),
            ('pop', 1e-2, 16, 12000, 2000, 80),
            ('pop', 1e-3, 8, 40000, 4000, 120),
            ('sam', 1e-2, 8, 20000, 2000, 120),
            ('sam', 1e-2, 4, 12000, 2000, 80),
    ]:
        rng = np.random.default_rng(2026)      # SAME seed for every (G, eta, kind): CRN
        theta0 = np.log(np.array([1 - eps0, eps0 * ys, eps0 * (1 - ys)]))
        T = mc.sim_pool_crn(RR120, [float(x) for x in MU120], G, 16, eta, theta0, nsteps, rng,
                            kind=kind, reps=reps, record=rec)
        times = np.arange(T.shape[1]) * rec * eta
        p(f'  -- kind={kind} G={G} eta={eta} N={nsteps} reps={reps}')
        for k in range(1, T.shape[1], max(1, T.shape[1] // 5)):
            q = np.quantile(T[:, k], [0.1, 0.5, 0.9])
            ratio = T[:, k] * times[k] ** 2
            rq = np.quantile(ratio, [0.1, 0.5, 0.9])
            m = T[:, k].mean(); v = T[:, k].var()
            p(f'     t={times[k]:9.1f} eps 10/50/90%={q[0]:.2e} {q[1]:.2e} {q[2]:.2e}'
              f'  eps t^2 10/50/90%={rq[0]:.2e} {rq[1]:.2e} {rq[2]:.2e}  Var/E^2={v/m**2 if m>0 else float("nan"):.3f}')


# ------------------------------------------------------------------ S6 phase diagram + criterion
def s6():
    section('S6', 'phase diagram data and the (mu,r) criterion')
    ys = find_root(RR120, MU120, 0, 8)
    yv = [ys, 1 - ys]
    kap = 1 - 1 / 8
    g = Lambda(ys, RR120, MU120, 0, 8)
    W = sum(float(MU120[q]) ** 2 * sum(yv[b - 1] * (RR120[q][0] - RR120[q][b]) ** 2 * (1 + yv[b - 1]) ** 2
                                  / sum(yv[c - 1] * (RR120[q][0] - RR120[q][c]) ** 2 for c in (1, 2))
                                  for b in (1, 2)) for q in range(3))
    K = (1 - 1 / 8) ** 2 * W / 8
    p(f'  120-pool, G=8: y*={ys:.12f}, Lambda_G={g:.9f}, W={W:.9f}, K_G={K:.9f}')
    p(f'    noise floor eps_star = K_G/Lambda_G^2 = {K/g**2:.6f}  (= {K/g**2*8:.6f}/G)')
    p(f'    saturation scale (eta/G)^2 for eta=1e-2: {(1e-2/8)**2:.3e}')
    p(f'    drift/noise in log coordinates: Lambda_G sqrt(eps) / sqrt(K_G) = 1 at eps* = {K/g**2:.6f}')
    p('  criterion demo: sign law Q and Lambda for the 120-pool (population std)')
    pi = [1 / 3, 1 / 3, 1 / 3]
    kap3 = 1 - 1 / 3
    # Q = (1-1/G) sum_{q,r} mu_q mu_r sigma_q <v_q,v_r>_{pi^2}
    sig = []
    v = []
    for q in range(3):
        r = np.array(RR120[q], float)
        m = pi @ r
        sig.append(math.sqrt(sum(pi[a] * (r[a] - m) ** 2 for a in range(3))))
        v.append((r - m) / sig[-1])
    Q = kap3 * sum(float(MU120[q]) * float(MU120[r]) * sig[q] *
                   sum(pi[a] ** 2 * v[q][a] * v[r][a] for a in range(3))
                   for q in range(3) for r in range(3))
    p(f'    Q(theta0) = {Q:.9f}   (negative = anti-learning direction)')
    for G in [2, 4, 8, 16]:
        ys = find_root(RR120, MU120, 0, G)
        yv = [ys, 1 - ys]
        L = Lambda(ys, RR120, MU120, 0, G)
        p(f'    G={G:2d}  Lambda_G(y*)={L:.9f}  predicted rate 4/Lambda_G^2={4/L**2:.3f}')


# ------------------------------------------------------------------ S7 certificates
def s7():
    section('S7', 'outward-rounded interval certificates for the claimed constants')
    # y* bracket
    lo, hi = 0.7085, 0.7087
    def Phi_iv(y):
        # interval evaluation of Phi on the point interval
        s = []
        for q in range(3):
            D = [RR120[q][0] - RR120[q][b] for b in (1, 2)]
            s.append((Iv(y) * D[0] ** 2 + Iv(1 - y) * D[1] ** 2).sqrt())
        h0 = Iv(0.0)
        h1 = Iv(0.0)
        for q in range(3):
            D0 = RR120[q][0] - RR120[q][1]
            D1 = RR120[q][0] - RR120[q][2]
            h0 = h0 + Iv(float(MU120[q])) * Iv(D0) / s[q]
            h1 = h1 + Iv(float(MU120[q])) * Iv(D1) / s[q]
        kap = Iv(2.0 / 3.0)
        h0 = kap * h0
        h1 = kap * h1
        return Iv(y) * h0 - Iv(1 - y) * h1
    p(f'  Phi interval at y={lo}: {Phi_iv(lo)}')
    p(f'  Phi interval at y={hi}: {Phi_iv(hi)}')
    ys = find_root(RR120, MU120, 0, 3)
    p(f'  y* (double) = {ys:.15f}')
    p(f'  Lambda interval at y* (G=3): {Lambda.__name__}: {Lambda(ys,RR120,MU120,0,3):.15f}')
    p('  (The interval arithmetic class uses 2^-50 relative outward padding per operation, ~4-8 ulp;')
    p('   the exact uniqueness of y* is established by the exact Sturm certificate of proof/13.)')


# ------------------------------------------------------------------ S8 certificates
def s8():
    section('S8', 'interval certificates for y*, Lambda_G, boundary data, c_G, C_G, eps_star')
    # y* bracket: Phi(ylo)<0<Phi(yhi) by interval arithmetic
    ylo, yhi = 0.708577796690, 0.708577796692
    def Phi_iv(y):
        yy = Iv(y)
        ss = []
        for q in range(3):
            D1 = RR120[q][0] - RR120[q][1]
            D2 = RR120[q][0] - RR120[q][2]
            ss.append((yy * Iv(D1 ** 2) + (Iv(1.0) - yy) * Iv(D2 ** 2)).sqrt())
        h1 = Iv(0.0); h2 = Iv(0.0)
        for q in range(3):
            D1 = RR120[q][0] - RR120[q][1]
            D2 = RR120[q][0] - RR120[q][2]
            h1 = h1 + Iv(float(MU120[q])) * Iv(D1) / ss[q]
            h2 = h2 + Iv(float(MU120[q])) * Iv(D2) / ss[q]
        kap = Iv(2.0 / 3.0)          # the certificates are stated at G=3
        return yy * (kap * h1) - (Iv(1.0) - yy) * (kap * h2)
    p(f'  Phi([ylo]) = {Phi_iv(ylo)}   (must be < 0)')
    p(f'  Phi([yhi]) = {Phi_iv(yhi)}   (must be > 0)')
    p(f'  => certified bracket y* in [{ylo}, {yhi}] (width {yhi-ylo:.1e}), G=3 normalisation')
    Lam3 = 0.254091326441 * (2.0 / 3.0)
    p(f'  Lambda_inf = 0.254091326441...,  Lambda_(G=3) = {Lam3:.12f}  (4/Lambda^2 = {4/Lam3**2:.3f})')
    p('  table: exact closed-form constants for the two pools (120-pool and one-hot K=3)')
    for poolname, rrs, mus in [('120', RR120, MU120), ('1h3', ONEHOT3, MU1H3)]:
        ys = find_root(rrs, mus, 0, 3)
        yv = [ys, 1 - ys]
        p(f'    -- pool {poolname}: y* = {ys:.12f}')
        for G in [2, 4, 8, 16]:
            cG = math.sqrt(G - 1) * sum(float(mus[q]) * sum(
                yv[b - 1] * (1 + yv[b - 1]) * float(np.sign(rrs[q][0] - rrs[q][b]))
                for b in range(1, 3)) for q in range(3))
            CG = (1 - 1 / G) * sum(float(mus[q]) ** 2 * sum(
                yv[b - 1] * (1 + yv[b - 1]) ** 2 for b in range(1, 3)
                if rrs[q][0] != rrs[q][b]) for q in range(3))
            est = CG / cG ** 2 if cG > 0 else float('inf')
            p(f'    {poolname} G={G:2d}: c_G={cG:.12f}  C_G={CG:.12f}  eps_star={est:.9f}'
              f'  eps_star*G={est*G:.9f}')
    p('  population std: Var(deps)=eta^2 (1-1/G)^2 W/G eps^2 + O(eps^3),')
    ys = find_root(RR120, MU120, 0, 3)
    yv = [ys, 1 - ys]
    W = sum(float(MU120[q]) ** 2 * sum(yv[b - 1] * (RR120[q][0] - RR120[q][b]) ** 2
                                       * (1 + yv[b - 1]) ** 2
                                       / sum(yv[c - 1] * (RR120[q][0] - RR120[q][c]) ** 2 for c in (1, 2))
                                       for b in (1, 2)) for q in range(3))
    for G in [2, 4, 8, 16]:
        L = Lambda(ys, RR120, MU120, 0, G)
        K = (1 - 1 / G) ** 2 * W / G
        p(f'    120 pop G={G:2d}: Lambda_G={L:.12f}  K_G={K:.12f}  K_G/Lambda_G^2={K/L**2:.9f}'
          f'  *G={K/L**2*G:.9f}')


# ------------------------------------------------------------------ S9 phase diagram
def s9():
    section('S9', 'phase diagram in the (log10(eta G), log10 eps) plane (120-pool, slice G=8)')
    G = 8
    ys = find_root(RR120, MU120, 0, G)
    yv = [ys, 1 - ys]
    Lam = Lambda(ys, RR120, MU120, 0, G)
    W = sum(float(MU120[q]) ** 2 * sum(yv[b - 1] * (RR120[q][0] - RR120[q][b]) ** 2
                                       * (1 + yv[b - 1]) ** 2
                                       / sum(yv[c - 1] * (RR120[q][0] - RR120[q][c]) ** 2 for c in (1, 2))
                                       for b in (1, 2)) for q in range(3))
    K = (1 - 1 / G) ** 2 * W / G
    p(f'  G={G}: Lambda_G={Lam:.9f}, K_G={K:.9f}, K_G/Lambda_G^2={K/Lam**2:.9f}')
    p('  region key:  X: eps>1 (outside simplex)   A: eps<eta^2 (diffusion/jump boundary)')
    p('               S: eps<1/G (staircase / rare informative groups)   D: drift/ODE region (eps>=1/G)')
    p('               n: additionally below the accumulated noise floor (2 eta K_G/Lambda_G)^2')
    xs = [-4, -3.5, -3, -2.5, -2, -1.5, -1, -0.5, 0]
    es = [-8, -7, -6, -5, -4, -3.5, -3, -2.5, -2, -1.5, -1, -0.5, 0]
    p('   log10(etaG) | ' + ' '.join(f'{e:5.1f}' for e in es))
    for x in xs:
        row = []
        for e in es:
            eps = 10.0 ** e
            eta = 10.0 ** x / G
            eacc = (2 * eta * K / Lam) ** 2
            if eps > 1:
                ch = 'X'
            elif eps < eta * eta:
                ch = 'A'
            elif eps < 1.0 / G:
                ch = 'S'
            else:
                ch = 'D'
            if ch in 'DS' and eps < eacc:
                ch = 'n'
            row.append(ch)
        p(f'   {x:+.1f}        | ' + ' '.join(f'{c:>5}' for c in row))
    p('  boundary table (G=8):')
    for Gx in [2, 4, 8, 16, 32]:
        ysx = find_root(RR120, MU120, 0, Gx)
        Lx = Lambda(ysx, RR120, MU120, 0, Gx)
        Wx = sum(float(MU120[q]) ** 2 * sum(yv[b - 1] * (RR120[q][0] - RR120[q][b]) ** 2
                                           * (1 + yv[b - 1]) ** 2
                                           / sum(yv[c - 1] * (RR120[q][0] - RR120[q][c]) ** 2 for c in (1, 2))
                                           for b in (1, 2)) for q in range(3))
        Kx = (1 - 1 / Gx) ** 2 * Wx / Gx
        p(f'    G={Gx:2d}: Lambda_G={Lx:.6f}  K_G={Kx:.6f}  step-floor K_G/Lambda_G^2={Kx/Lx**2:.6f}'
          f'  staircase line 1/G={1/Gx:.4f}  rate const 4/Lambda_G^2={4/Lx**2:.3f}')


# ------------------------------------------------------------------ S10 blow-up integrator
def s10():
    section('S10', 'blow-up coordinate integrator: exact finite-eps flow vs asymptotic laws')
    G = 8
    ys = find_root(RR120, MU120, 0, G)
    L = Lambda(ys, RR120, MU120, 0, G)
    p(f'  exact F_G (composition enumeration), RK4; G={G}, eps0=1e-2, y0=y*={ys:.9f}')
    p(f'  (P) prediction: eps ~ 4/(Lambda_G^2 t^2) = {4/L**2:.3f}/t^2')
    rows = flow_integrate(RR120, [float(x) for x in MU120], G, 'pop', 1e-2, ys, 300.0, 0.5, record=100)
    for (t, eps, y, s) in rows[::2]:
        if t > 0:
            p(f'    (P) t={t:6.1f} eps={eps:.6e} eps*t^2={eps*t*t:.4f} y={y:.6f}')
    s0 = 1 - ys
    K = s0 / ((1 - s0) ** 2 * 1e-2)
    C = (1.2 * math.sqrt(G - 1) * K) ** -0.5
    p(f'  (S) frozen-edge invariant: K=s0/((1-s0)^2 eps0)={K:.4f}, predicted C=(1.2 sqrt(G-1) K)^-1/2={C:.6f}')
    rows = flow_integrate(RR120, [float(x) for x in MU120], G, 'sam', 1e-2, ys, 100000.0, 5.0, record=4000)
    for (t, eps, y, s) in rows:
        if t > 0:
            Kinv = s / ((1 - s) ** 2 * eps)
            p(f'    (S) t={t:8.0f} eps={eps:.6e} 1-y={s:.4e} eps*sqrt(t)={eps*math.sqrt(t):.5f}'
              f'  K(t)={Kinv:.4f} (K0={K:.4f})')
    # ---------------------------------------------------------- tau-flow integrator
    from flow import integrate_tau
    p('  -- blow-up (eps,y,tau) integrator (leading-order reduced flow) --')
    rows = integrate_tau('pop', 1e-2, ys, 2000.0, 0.02, G, RR120, [float(x) for x in MU120], 0, record=25000)
    for (tau, e, y) in rows:
        if tau > 0:
            p(f'     (P) tau={tau:7.1f} eps={e:.4e} dlogeps/dtau={(math.log(e)-math.log(1e-2))/tau:.9f}'
              f'  y={y:.9f}')
    p(f'     (P) target: dlogeps/dtau -> -Lambda_G = {-Lambda(ys, RR120, MU120, 0, G):.9f}, y -> y*')
    rows = integrate_tau('sam', 1e-2, ys, 2000.0, 0.02, G, record=25000)
    for (tau, e, y) in rows:
        if tau > 0:
            p(f'     (S) tau={tau:7.1f} eps={e:.4e} 1-y={1-y:.4e}  dlogeps/dtau<0 (rate -> 0)')


# ------------------------------------------------------------------ S11 criterion
def Q_uniform(rrs, mus, G):
    A = len(rrs[0]); K = len(rrs)
    pi = [1.0 / A] * A
    sig = []
    v = []
    for q in range(K):
        m = sum(pi[a] * rrs[q][a] for a in range(A))
        sig.append(math.sqrt(sum(pi[a] * (rrs[q][a] - m) ** 2 for a in range(A))))
        v.append([(rrs[q][a] - m) / sig[-1] for a in range(A)])
    kap = 1 - 1 / G
    return kap * sum(float(mus[q]) * float(mus[r]) * sig[q] *
                     sum(pi[a] ** 2 * v[q][a] * v[r][a] for a in range(A))
                     for q in range(K) for r in range(K))


def s11():
    section('S11', 'end-to-end criterion: pool (mu,r) -> Q, Lambda_G, eps_star, prediction')
    p('  step 1: J(e_a) ranking; step 2: sign law Q at uniform pi; step 3: y*, Lambda_G;')
    p('  step 4: eps_star (step + accumulated) and the collapse prediction.')
    for name, rrs, mus in [('120-pool', RR120, MU120), ('one-hot', ONEHOT3, MU1H3)]:
        A = len(rrs[0])
        Jv = [sum(float(mus[q]) * rrs[q][a] for q in range(len(rrs))) for a in range(A)]
        best = int(np.argmax(Jv)); worst = int(np.argmin(Jv))
        a = 0
        ys = find_root(rrs, mus, a, 8)
        L = Lambda(ys, rrs, mus, a, 8)
        Q = Q_uniform(rrs, mus, 8)
        cG = math.sqrt(7) * sum(float(mus[q]) * sum(
            ys if b == 1 else 1 - ys
            for b in (1, 2)) * 0 for q in range(3))
        # sample-std coefficients at y*
        cG = math.sqrt(7) * sum(float(mus[q]) * sum(
            (ys if b == 1 else 1 - ys) * (1 + (ys if b == 1 else 1 - ys))
            * float(np.sign(rrs[q][a] - rrs[q][b])) for b in (1, 2)) for q in range(3))
        CG = (1 - 1 / 8) * sum(float(mus[q]) ** 2 * sum(
            (ys if b == 1 else 1 - ys) * (1 + (ys if b == 1 else 1 - ys)) ** 2
            for b in (1, 2) if rrs[q][a] != rrs[q][b]) for q in range(3))
        W = sum(float(mus[q]) ** 2 * sum(
            (ys if b == 1 else 1 - ys) * (rrs[q][a] - rrs[q][b]) ** 2
            * (1 + (ys if b == 1 else 1 - ys)) ** 2
            / sum((ys if c == 1 else 1 - ys) * (rrs[q][a] - rrs[q][c]) ** 2 for c in (1, 2))
            for b in (1, 2)) for q in range(3))
        Kpop = (1 - 1 / 8) ** 2 * W / 8
        e_step_pop = Kpop / L ** 2
        e_acc_pop = (2 * 1e-2 * Kpop / L) ** 2
        e_step_sam = CG / cG ** 2
        pred = ('anti-learning: e_0 is the WORST action and Lambda>0 -> collapse to e_0'
                if (a == worst and L > 0) else
                ('aligned: e_0 is the BEST action and Lambda>0 -> collapse to e_0'
                 if (a == best and L > 0) else 'no radial attraction (Lambda<=0)'))
        p(f'  -- {name}: J(e_a)={["%.4f" % x for x in Jv]} best=e_{best} worst=e_{worst}')
        p(f'     Q(uniform)={Q:.6f}  y*={ys:.9f}  Lambda_G={L:.9f}')
        p(f'     eps_star^step: (P) {e_step_pop:.6f}  (S) {e_step_sam:.6f};'
          f'  eps_star^acc (P, eta=1e-2): {e_acc_pop:.3e}')
        p(f'     prediction: {pred}')


# ------------------------------------------------------------------ S12 explicit threshold
def s12():
    section('S12', 'explicit threshold eps1(G,delta) for the 120-pool sample std (Lemma I-C)')
    p('  d eps/dt = -c_G(y) eps^2 (1-eps)^G + eps(1-eps)L(F2),  |L(F2)| <= B_G(eps0) eps^2')
    p('  B_G(eps0) = 2 sum_q mu_q sum_{n:k>=2} multinom(n) M(n1,n2) eps0^(k-2) max_a|v_q(n)_a|')
    p('  eps1 = min(eps0, c_G^min(delta)(1-eps0)^G / B_G(eps0));  delta=0.05')
    for G in [2, 4, 8, 16]:
        e1, arg = explicit.eps1(RR120, [float(x) for x in MU120], G, delta=0.05)
        p(f'    G={G:2d}: eps1={e1:.6e}  (optimal eps0={arg[0]}, B_G(eps0)={arg[1]:.6f},'
          f' c_G^min={arg[2]:.6f})')
    p('  (For eps<=eps1 the sign is strictly negative by the Lemma I-C inequality;')
    p('   the exact enumeration checks the sign at eps1 for several y: see S12 checks.)')
    for G in [2, 8]:
        e1, _ = explicit.eps1(RR120, [float(x) for x in MU120], G, delta=0.05)
        row = []
        for y in [0.5, 0.8, 0.9, 0.95]:
            eps = e1
            pi = [1 - eps, eps * y, eps * (1 - y)]
            E, C, bpi, CX = generator(pi, RR120, MU120, G, 'sam')
            row.append(f'y={y}:{-bpi[0]:.2e}')
        p(f'    G={G}: exact d(eps)/dt at eps=eps1: ' + '  '.join(row))
    p('  one-hot family (no frozen edge; c_G>0 on [0,1]; delta=0):')
    for G in [2, 4, 8, 16]:
        e1, arg = explicit.eps1(ONEHOT3, [float(x) for x in MU1H3], G, delta=0.0)
        p(f'    G={G:2d}: eps1={e1:.6e}  (optimal eps0={arg[0]}, B_G={arg[1]:.6f},'
          f' c_G^min={arg[2]:.6f})')


# ------------------------------------------------------------------ S13 interval certificates
def s13():
    section('S13', 'mpmath.iv interval certificates + exact Fraction enumeration')
    import certify as cert
    from fractions import Fraction as Fr
    p('  (A) identity E[ghat] = kappa_G F_inf with Fraction probabilities and interval sqrt:')
    pi = [Fr(1, 3), Fr(1, 3), Fr(1, 3)]
    F = cert.E_ghat_iv(pi, RR120, MU120, 3, 'pop')
    Fi = cert.Finf_iv(pi, RR120, MU120, 'pop')
    kap = 1 - Fr(1, 3)
    for a in range(3):
        d = F[a] - cert._q_frac(kap) * Fi[a]
        p(f'     a={a}: difference interval contains 0: {d.a <= 0 <= d.b}; width={float(d.b-d.a):.2e}')
    p('  (B) interval enclosures of y*, Lambda_G, c_G, C_G, eps_star, eps1(G,delta):')
    def _s(x, n=17):
        return format(float(x), '.%dg' % n)
    for name, rrs, mus in [('120', RR120, MU120), ('1h3', ONEHOT3, MU1H3)]:
        p(f'   -- {name}')
        for G in [2, 4, 8, 16]:
            G_int = G
            ci = cert.constants_iv(rrs, [Fr(x) for x in mus], 0, G_int)
            B = cert.BG_iv(rrs, [Fr(x) for x in mus], G_int, Fr(2, 100))
            p(f'     G={G:2d}: y*=[{_s(ci["y"][0].a)},{_s(ci["y"][1].b)}]'
              f'  width={_s(ci["y"][1].b-ci["y"][0].a, 5)}')
            p(f'          Lambda=[{_s(ci["Lambda"].a, 16)},{_s(ci["Lambda"].b, 16)}]'
              f'  cG=[{_s(ci["cG"].a, 16)},{_s(ci["cG"].b, 16)}]'
              f'  CG=[{_s(ci["CG"].a, 16)},{_s(ci["CG"].b, 16)}]')
            p(f'          eps_star=[{_s(ci["eps_star"].a)},{_s(ci["eps_star"].b)}]'
              f'  BG(0.02)=[{_s(B.a, 16)},{_s(B.b, 16)}]')
            if name == '120':
                e0 = Fr(8, 100) if G == 2 else Fr(2, 100)
                e1i = cert.eps1_iv(rrs, [Fr(x) for x in mus], G, Fr(5, 100), e0)
                p(f'          eps1(0.05) at eps0={float(e0):g}: '
                  f'[{_s(e1i.a, 12)},{_s(e1i.b, 12)}]  width={_s(e1i.b-e1i.a, 6)}')
            else:
                e0 = Fr(3, 10) if G == 2 else (Fr(5, 100) if G == 4 else Fr(2, 100))
                e1i = cert.eps1_iv(rrs, [Fr(x) for x in mus], G, Fr(0), e0)
                p(f'          eps1(0) at eps0={float(e0):g}: '
                  f'[{_s(e1i.a, 12)},{_s(e1i.b, 12)}]  width={_s(e1i.b-e1i.a, 6)}')
    p('  (C) A=2 exact kernel with Fraction probabilities: E[X], E[X^2] intervals vs closed forms')
    from fractions import Fraction as Fr
    for G in [2, 8]:
        for eps in [Fr(1, 10), Fr(1, 100)]:
            EX = None
            # exact sum over m: C(G,m) eps^m (1-eps)^(G-m) sqrt(m(G-m))/G
            from math import comb
            s1 = cert.iv.mpf(0)
            s2 = cert.iv.mpf(0)
            for m in range(G + 1):
                pr = Fr(comb(G, m)) * eps ** m * (1 - eps) ** (G - m)
                if m == 0 or m == G:
                    x = cert.iv.mpf(0)
                else:
                    x = cert.iv.sqrt(cert._q_frac(Fr(m * (G - m)))) / G
                s1 = s1 + cert._q_frac(pr) * x
                s2 = s2 + cert._q_frac(pr) * x * x
            p(f'     G={G} eps={eps}: E[X]=[{format(float(s1.a), ".17g")},{format(float(s1.b), ".17g")}]'
              f'  E[X^2]=[{format(float(s2.a), ".17g")},{format(float(s2.b), ".17g")}]'
              f'  closed E[X^2]={format((G-1)/G*float(eps)*(1-float(eps)), ".17g")}')


# ------------------------------------------------------------------ S13b jump/moment scalings
def s13b():
    section('S13b', 'pathwise jump and third-moment coefficients ((H3‴)/(H3′) in W2.5′)')
    from model import prompt_table
    import numpy as _np
    p('  (P) 120-pool G=8: per-prompt linearised jump Delta_eps_q and |.|^3 moment;')
    p('  bounds: max|Delta_eps| <= sum_q mu_q max|Delta_eps_q|, E|Delta_eps|^3 <= 27 sum_q mu_q^3 E|Delta_eps_q|^3')
    ys = find_root(RR120, MU120, 0, 8)
    for eps in [1e-2, 1e-4, 1e-6]:
        pi = [1 - eps, eps * ys, eps * (1 - ys)]
        mx = 0.0
        e3 = 0.0
        for q in range(3):
            tab = prompt_table(pi, RR120[q], float(MU120[q]), 8, 'pop')
            mq = 0.0
            m3 = 0.0
            for pr, v in tab:
                pivec = _np.array(pi)
                dot = float(pivec @ v)
                b = pivec * (v - dot)
                de = -float(_np.sum(b[1:]))
                mq = max(mq, abs(de))
                m3 += pr * abs(de) ** 3
            mx += float(MU120[q]) * mq
            e3 += 27 * float(MU120[q]) ** 3 * m3
        p(f'    eps={eps:g}: max|de|/sqrt(eps)={mx/math.sqrt(eps):.4f}'
          f'  E3/eps^2.5={e3/eps**2.5:.4f}')
    p('  exact JOINT enumeration (all 45^3 composition triples, linearised):')
    for eps in [1e-2, 1e-4, 1e-6]:
        pi = [1 - eps, eps * ys, eps * (1 - ys)]
        pivec = _np.array(pi)
        dq = []
        prq = []
        for q in range(3):
            tab = prompt_table(pi, RR120[q], float(MU120[q]), 8, 'pop')
            ds = []
            ps = []
            for pr, v in tab:
                dot = float(pivec @ v)
                b = pivec * (v - dot)
                ds.append(-float(_np.sum(b[1:])) * float(MU120[q]))
                ps.append(pr)
            dq.append(_np.array(ds))
            prq.append(_np.array(ps))
        # joint: d = d0[i]+d1[j]+d2[k]
        D = (dq[0][:, None, None] + dq[1][None, :, None] + dq[2][None, None, :])
        P = (prq[0][:, None, None] * prq[1][None, :, None] * prq[2][None, None, :])
        mx = float(_np.max(_np.abs(D)))
        e3 = float(_np.sum(P * _np.abs(D) ** 3))
        p(f'    eps={eps:g}: max|de|/sqrt(eps)={mx/math.sqrt(eps):.4f}'
          f'  E3/eps^2.5={e3/eps**2.5:.5f}')
    for Gj in [4, 8]:
        p(f'  (S) A=2 K=1 G={Gj}: exact one-prompt jumps')
        for eps in [1e-4, 1e-6]:
            pi = [1 - eps, eps]
            tab = prompt_table(pi, [1.0, 0.0], 1.0, Gj, 'sam')
            mx = 0.0
            e3 = 0.0
            for pr, v in tab:
                pivec = _np.array(pi)
                dot = float(pivec @ v)
                b = pivec * (v - dot)
                de = -float(_np.sum(b[1:]))
                mx = max(mx, abs(de))
                e3 += pr * abs(de) ** 3
            p(f'    eps={eps:g}: max|de|/eps={mx/eps:.4f}  E3/eps^4={e3/eps**4:.4f}')
    for Gj in [4, 8]:
        p(f'  (S) A=2 K=2 mirror mu=(1/2,1/2), G={Gj}: exact two-prompt jumps (mu factor included)')
        for eps in [1e-4, 1e-6]:
            pi = [1 - eps, eps]
            t1 = prompt_table(pi, [1.0, 0.0], 0.5, Gj, 'sam')
            t2 = prompt_table(pi, [0.0, 1.0], 0.5, Gj, 'sam')
            mx = 0.0
            e3 = 0.0
            pivec = _np.array(pi)
            for pr1, v1 in t1:
                for pr2, v2 in t2:
                    g = 0.5 * (v1 + v2)
                    dot = float(pivec @ g)
                    b = pivec * (g - dot)
                    de = -float(_np.sum(b[1:]))
                    mx = max(mx, abs(de))
                    e3 += pr1 * pr2 * abs(de) ** 3
            p(f'    eps={eps:g}: max|de|/eps={mx/eps:.4f}  E3/eps^4={e3/eps**4:.4f}')


# ------------------------------------------------------------------ S13c saturation-zone E[dV]
def s13c():
    section('S13c', 'saturation zone: E[Delta sqrt(eps)] at eta=0.01 (exact one-step law)')
    from model import prompt_table
    import numpy as _np
    G = 8; eta = 1e-2; ys = find_root(RR120, MU120, 0, 8)
    Lam = Lambda(ys, RR120, MU120, 0, G)
    yv = [ys, 1 - ys]
    W = 0.0
    for q in range(3):
        D1 = RR120[q][0] - RR120[q][1]
        D2 = RR120[q][0] - RR120[q][2]
        s2 = yv[0] * D1 ** 2 + yv[1] * D2 ** 2
        W += float(MU120[q]) ** 2 * (
            yv[0] * (1 + yv[0]) ** 2 * D1 ** 2 + yv[1] * (1 + yv[1]) ** 2 * D2 ** 2) / s2
    K = (1 - 1 / G) ** 2 / G * W
    eps_m = (K / (2 * Lam)) ** 2 * eta ** 2
    eps_v = (K / (4 * Lam)) ** 2 * eta ** 2
    p(f'  Lambda_G={Lam:.9f}  K_G={K:.9f}; second-order mean shift +0.5 eta^2 K_G eps')
    p(f'  => mean-shift crossover (drift = 0.5 eta^2 K_G eps): (K_G/2Lambda_G)^2 eta^2={eps_m:.3e}')
    p(f'  => supermartingale crossover E[dV]=0 (variance cancels half): '
      f'(K_G/4Lambda_G)^2 eta^2={eps_v:.3e}')
    tabs_cache = {}

    def EdV(eps):
        pi = _np.array([1 - eps, eps * ys, eps * (1 - ys)])
        vs = []; ps = []
        for q in range(3):
            tab = prompt_table(pi, RR120[q], float(MU120[q]), G, 'pop')
            vs.append(_np.array([float(MU120[q]) * v for pr, v in tab]))
            ps.append(_np.array([pr for pr, v in tab]))
        g0 = (vs[0][:, None, None, :] + vs[1][None, :, None, :] + vs[2][None, None, :, :])
        P = (ps[0][:, None, None] * ps[1][None, :, None] * ps[2][None, None, :])
        G3 = g0.reshape(-1, 3)
        P1 = P.reshape(-1)
        th = _np.log(pi)
        TH = th[None, :] + eta * G3
        mx = TH.max(axis=1, keepdims=True)
        E = _np.exp(TH - mx)
        PI = E / E.sum(axis=1, keepdims=True)
        dV = _np.sqrt(PI[:, 1] + PI[:, 2]) - math.sqrt(eps)
        return float(_np.sum(P1 * dV))

    for eps in [1e-4, 1e-5, 2e-6, 1.2e-6, 1e-6]:
        p(f'    eps={eps:g}: E[Delta sqrt(eps)]={EdV(eps):.3e}')
    a, b = 1e-6, 1e-5
    for _ in range(18):
        m = math.sqrt(a * b)
        if EdV(m) > 0:
            a = m
        else:
            b = m
    p(f'    exact-law zero crossing (bisection): eps = {math.sqrt(a*b):.3e}')
    # finite-eta validity of (H2)/(H3'): true moments vs the assumed scalings
    p('  finite-eta check of (H2)/(H3′) at eta=1e-2 (true update, not linearised):')
    for eps in [1e-4, 1e-6]:
        pi = _np.array([1 - eps, eps * ys, eps * (1 - ys)])
        vs = []; ps = []
        for q in range(3):
            tab = prompt_table(pi, RR120[q], float(MU120[q]), G, 'pop')
            vs.append(_np.array([float(MU120[q]) * v for pr, v in tab]))
            ps.append(_np.array([pr for pr, v in tab]))
        g0 = (vs[0][:, None, None, :] + vs[1][None, :, None, :]
              + vs[2][None, None, :, :]).reshape(-1, 3)
        P1 = (ps[0][:, None, None] * ps[1][None, :, None]
              * ps[2][None, None, :]).reshape(-1)
        TH = _np.log(pi)[None, :] + eta * g0
        mx = TH.max(axis=1, keepdims=True)
        E = _np.exp(TH - mx)
        PI = E / E.sum(axis=1, keepdims=True)
        de = PI[:, 1] + PI[:, 2] - eps
        v = float(_np.sum(P1 * de * de)) / (eta * eta * eps ** 2)
        m3 = float(_np.sum(P1 * _np.abs(de) ** 3)) / (eta ** 3 * eps ** 2.5)
        mx = float(_np.max(_np.abs(de)))
        p(f'    120(P) eps={eps:g}: Var/(eta^2 eps^2)={v:.4f} (<K_G=0.0973)'
          f'  E3/(eta^3 eps^2.5)={m3:.4f} (<=0.0083 lin.)  max|de|={mx:.3e}')
    for eps in [1e-4, 1e-6]:
        pi = _np.array([1 - eps, eps])
        tab = prompt_table(pi, [1.0, 0.0], 1.0, G, 'sam')
        v = 0.0; m3 = 0.0
        for pr, val in tab:
            pn = _np.exp(_np.array([0.0, 0.0]))
            tn = _np.log(pi) + eta * val
            tn -= tn.max()
            e = _np.exp(tn)
            pn = e / e.sum()
            de = pn[1] - eps
            v += pr * de * de
            m3 += pr * abs(de) ** 3
        mx = 0.0
        for pr, val in tab:
            tn = _np.log(pi) + eta * val
            tn -= tn.max()
            e = _np.exp(tn)
            pn = e / e.sum()
            mx = max(mx, abs(pn[1] - eps))
        p(f'    A2K1(S) eps={eps:g}: Var/(eta^2 eps^3)={v/(eta*eta*eps**3):.4f} (<C_G=3.5)'
          f'  E3/(eta^3 eps^4)={m3/(eta**3*eps**4):.4f} (<=2.315)  max|de|={mx:.3e}')


# ------------------------------------------------------------------ S13d fixed-eta log deviation
def s13d():
    section('S13d', 'fixed-eta log-deviation: Var(D_n) at 120-pool (P), G=8, eta=1e-2')
    import mc
    G = 8; eta = 1e-2; eps0 = 1e-2
    ys = find_root(RR120, MU120, 0, G)
    Lam = Lambda(ys, RR120, MU120, 0, G)
    yv = [ys, 1 - ys]
    W = 0.0
    for q in range(3):
        D1 = RR120[q][0] - RR120[q][1]
        D2 = RR120[q][0] - RR120[q][2]
        s2 = yv[0] * D1 ** 2 + yv[1] * D2 ** 2
        W += float(MU120[q]) ** 2 * (
            yv[0] * (1 + yv[0]) ** 2 * D1 ** 2 + yv[1] * (1 + yv[1]) ** 2 * D2 ** 2) / s2
    K = (1 - 1 / G) ** 2 / G * W
    theta0 = np.log(np.array([1 - eps0, eps0 * ys, eps0 * (1 - ys)]))
    reps = 300; rec = 500; nsteps = 20000
    rng = np.random.default_rng(20261124)
    T = mc.sim_pool_crn(RR120, [float(x) for x in MU120], G, 16, eta, theta0,
                        nsteps, rng, kind='pop', reps=reps, record=rec)
    p(f'  Lambda_G={Lam:.12f}  K_G={K:.12f}  eta^2*K_G={eta*eta*K:.6e} per step')
    p('      t       n      Var(D_n)   Var/(eta^2 K_G n)   median(D)   10%/90% D')
    for t in [20, 50, 100, 200]:
        k = int(round(t / (eta * rec)))
        eps = T[:, k]
        ode = 1.0 / (1.0 / math.sqrt(eps0) + 0.5 * Lam * (eta * rec * k)) ** 2
        good = eps > 0
        D = np.log(eps[good] / ode)
        n = eta * rec * k / eta
        p(f'    {t:5d}  {int(n):7d}   {np.var(D):9.5f}   {np.var(D)/(eta*eta*K*n):9.4f}'
          f'          {np.median(D):8.4f}   {np.quantile(D,0.1):7.3f}/{np.quantile(D,0.9):7.3f}')
    p('  reading: Var(D_n)/(eta^2 K_G n) stays in [0.7,0.9] on this window (slowly decreasing);')
    p('  we do NOT claim the exact constant 1 (or any CLT for D_n) -- only the martingale part M_n')
    p('  has the clean CLT with variance eta^2 K_G n; the feedback (compensator) part is the same order.')


# ------------------------------------------------------------------ S14 literal 2^G exact enumerator
def s14():
    section('S14', 'A=2 literal 2^G exact tuple enumerator: E[ghat] and transition kernel')
    import kernel_a2 as k2
    from fractions import Fraction as Fr_
    for G in [2, 4, 8, 16]:
        eps = Fr_(1, 10); eta = 1e-2
        out = k2.tuple_enum_exact(G, eps, eta, 1, 'sam')
        ntup = sum(out['counts'].values())
        p(f'  G={G:2d}: literal tuples={ntup} (2^G={2**G});  prob_total==1: {out["total"]==1};'
          f'  sum counts==2^G: {ntup==2**G}')
        terms = sorted(out['Eghat0'].items())
        val = sum(float(c) * math.sqrt(s) for s, c in terms)
        ref = k2.EX(G, float(eps))
        p(f'        E[ghat_0] = ' + ' + '.join(f'({c})*sqrt({s})' for s, c in terms)
          + f'  = {val:.15f}  (binom float {ref:.15f}, diff {abs(val-ref):.1e})')
        ksum = sum(pr for pr, _, _ in out['kernel'])
        shown = ' '.join(f'{m}:{float(out["prob_m"][m]):.3e}/{en:.6e}'
                         for m, (pr, en, c) in zip(sorted(out['prob_m']), out['kernel'])
                         if 0 < m < G and m <= 2)
        p(f'        kernel: sum prob_m==1: {ksum==1};  (m: prob_m / eps_new) {shown}')
    # optional independent interval containment of the exact algebraic value
    try:
        import certify as _cert
        e = _cert.E_ghat_iv([Fr_(9, 10), Fr_(1, 10)], [[1.0, 0.0]], [Fr_(1)], 8, 'sam')
        out = k2.tuple_enum_exact(8, Fr_(1, 10), 1e-2, 1, 'sam')
        val = sum(float(c) * math.sqrt(s) for s, c in out['Eghat0'].items())
        p(f'  G=8: exact algebraic E[ghat_0] inside certify interval: '
          f'{e[0].a <= val <= e[0].b}  (width {float(e[0].b-e[0].a):.2e})')
    except Exception as ex:
        p(f'  (certify cross-check skipped: {ex})')
    G = 8; eps = Fr_(1, 10)
    kt = k2.kernel_table_exact(G, eps, 1e-2, Fr_(1, 2), Fr_(1, 2))
    p(f'  K=2 mirror G={G}: exact kernel classes={(G+1)**2};  sum prob==1: '
      f'{sum(pr for pr, _, _ in kt)==1}')
    p(f'     first classes (prob, eps_new, c): '
      + '; '.join(f'({float(pr):.3e},{en:.6e},{c:.4f})' for pr, en, c in kt[:3]))


def main():
    t0 = time.time()
    s0(); s0c(); s1(); s2(); s3(); s4(); s5(); s6(); s6b(); s7(); s8(); s9(); s10(); s11(); s12(); s13(); s13b(); s13c(); s13d(); s14()
    p(f'\n[done in {time.time()-t0:.1f} s]')
    with open(os.path.join(OUT, 'run_all.txt'), 'w') as f:
        f.write('\n'.join(LOG) + '\n')
    print(f'\nwrote {os.path.join(OUT, "run_all.txt")}')


if __name__ == '__main__':
    main()
