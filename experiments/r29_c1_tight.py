#!/usr/bin/env python3
"""R29 / Route C Part 1: Tightening Arbitrary-K One-Hot Basin Constants & B&B Certificates.

    python3 grpo/experiments/r29_c1_tight.py
"""

import heapq
import math
import random
import time
from fractions import Fraction as Fr

import sympy as sp
from mpmath import iv, mp

iv.dps = 50
mp.dps = 60


def banner(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# ---------------------------------------------------------------------------
# S1: Sympy exact algebraic identity for factored g*(eps, y)
# ---------------------------------------------------------------------------
def run_s1():
    banner("S1: Sympy Exact Algebraic Identity for Factored g*(eps, y)")
    for K in [3, 4, 5]:
        m = K - 1
        eps = sp.Symbol("eps", positive=True)
        mu = sp.symbols(f"mu0:{K}", positive=True)
        y = sp.symbols(f"y1:{K}", positive=True)

        u = [sp.sqrt(1 - eps * y[b]) for b in range(m)]
        U = [sp.sqrt(y[b]) / u[b] for b in range(m)]
        T = sum(mu[b + 1] * U[b] for b in range(m))
        S2 = sum(y[b] ** 2 for b in range(m))
        A0 = mu[0] / sp.sqrt(1 - eps) - T
        B = sum(mu[b + 1] * y[b] * U[b] for b in range(m)) - (mu[0] * sp.sqrt(1 - eps) + eps * T) * S2
        g_orig = (1 - eps) ** 2 * A0 - (1 - eps) * B

        g_factored = mu[0] * (1 + S2) * (1 - eps) ** sp.Rational(3, 2) - (1 - eps) * sum(
            mu[b + 1] * sp.sqrt(y[b]) * ((1 + y[b]) - eps * (1 + S2)) / u[b] for b in range(m)
        )
        diff = sp.simplify(sp.expand(g_orig - g_factored))
        assert diff == 0, f"K={K} identity diff={diff}"
        print(f"  K={K}: g_orig - g_factored == 0 [PASS]")


# ---------------------------------------------------------------------------
# S2: Numerical check of Lemma 22.1 lower bound across 10,000 random trials
# ---------------------------------------------------------------------------
def g_star_val(y, eps, mu):
    m = len(y)
    S2 = sum(v * v for v in y)
    term_a = mu[0] * (1.0 - eps) ** 1.5 * (1.0 + S2)
    term_c = (1.0 - eps) * sum(
        mu[b + 1] * math.sqrt(y[b]) * ((1.0 + y[b]) - eps * (1.0 + S2)) / math.sqrt(1.0 - eps * y[b])
        for b in range(m)
    )
    return term_a - term_c


def R_val(y, mu):
    S2 = sum(v * v for v in y)
    return sum(mu[b + 1] * math.sqrt(y[b]) * (1.0 + y[b]) for b in range(len(y))) / (1.0 + S2)


def run_s2():
    banner("S2: Lemma 22.1 One-Sided Lower Bound Verification (10,000 Trials)")
    rng = random.Random(12345)
    min_gap_f = 1e9
    min_gap_g = 1e9
    for _ in range(10000):
        K = rng.choice([3, 4, 5, 6, 8])
        raw_mu = [rng.random() for _ in range(K)]
        sm = sum(raw_mu)
        mu = [x / sm for x in raw_mu]
        raw_y = [rng.random() for _ in range(K - 1)]
        sy = sum(raw_y)
        y = [x / sy for x in raw_y]
        eps = rng.uniform(0.0, 0.95)
        S2 = sum(v * v for v in y)
        rhs_f = math.sqrt(1.0 - eps) * (1.0 - 0.5 * eps)
        for yc in y:
            fc = ((1.0 - eps) / math.sqrt(1.0 - eps * yc)) * (1.0 - eps * (1.0 + S2) / (1.0 + yc))
            min_gap_f = min(min_gap_f, rhs_f - fc)
        lhs_g = g_star_val(y, eps, mu) / (1.0 + S2)
        rhs_g = math.sqrt(1.0 - eps) * (mu[0] * (1.0 - eps) - R_val(y, mu) * (1.0 - 0.5 * eps))
        min_gap_g = min(min_gap_g, lhs_g - rhs_g)

    assert min_gap_f >= -1e-15 and min_gap_g >= -1e-15
    print(f"  10,000 random trials min(sqrt(1-eps)(1-eps/2) - f_c) = {min_gap_f:.3e} >= 0 [PASS]")
    print(f"  10,000 random trials min(g*/(1+S2) - lower_bound)    = {min_gap_g:.3e} >= 0 [PASS]")


# ---------------------------------------------------------------------------
# S4 helpers: mpmath.iv Branch-and-Bound for M_Lambda(mu)
# ---------------------------------------------------------------------------
def _frac_iv(fr):
    x = mp.mpf(fr.numerator) / fr.denominator
    d = abs(x) * mp.mpf("1e-45") + mp.mpf("1e-48")
    return iv.mpf([x - d, x + d])


def box_R_upper_bound(intervals_indep, mu_iv):
    """Certified interval upper bound on R(y) = sum_{c=1}^{m} mu_c sqrt(y_c)(1+y_c) / (1 + sum y_c^2)
    over box prod_{i=1}^{m-1} [l_i, u_i] intersected with simplex sum_{i=1}^{m-1} y_i <= 1.
    Returns (valid_box, R_ub_mpf, R_mid_mpf).
    """
    m = len(mu_iv) - 1
    # Check simplex feasibility
    sum_lo = sum(iv_i.a for iv_i in intervals_indep)
    sum_hi = sum(iv_i.b for iv_i in intervals_indep)
    if sum_lo > mp.mpf(1):
        return False, None, None

    y_m_lo = max(mp.mpf(0), mp.mpf(1) - sum_hi)
    y_m_hi = min(mp.mpf(1), mp.mpf(1) - sum_lo)
    if y_m_lo > y_m_hi:
        return False, None, None

    # Clamp each independent coordinate if sum_lo of others limits it
    ys_lo = [iv_i.a for iv_i in intervals_indep] + [y_m_lo]
    ys_hi = [min(iv_i.b, mp.mpf(1) - (sum_lo - iv_i.a)) for iv_i in intervals_indep] + [y_m_hi]

    # Monotonicity bound: numerator increases in each y_c, denominator increases in each y_c >= 0
    num_hi = iv.mpf(0)
    den_lo = iv.mpf(1)
    for c in range(m):
        y_hi_iv = iv.mpf([ys_hi[c], ys_hi[c]])
        y_lo_iv = iv.mpf([ys_lo[c], ys_lo[c]])
        num_hi += mu_iv[c + 1] * iv.sqrt(y_hi_iv) * (1 + y_hi_iv)
        den_lo += y_lo_iv * y_lo_iv
    R_ub = (num_hi / den_lo).b

    # Centered 1st-order interval enclosure on interior boxes (all ys_lo > 0) for O(h^2) tightness
    if all(v > 0 for v in ys_lo):
        # Compute midpoint on the simplex or box center
        y_box = [iv.mpf([ys_lo[c], ys_hi[c]]) for c in range(m)]
        # Dependent coordinate y_m = 1 - sum_{i<m-1} y_i
        y_ind_mids = [0.5 * (ys_lo[i] + ys_hi[i]) for i in range(m - 1)]
        if sum(y_ind_mids) <= mp.mpf(1):
            y_m_mid = mp.mpf(1) - sum(y_ind_mids)
            if ys_lo[m - 1] <= y_m_mid <= ys_hi[m - 1]:
                y_c_all = y_ind_mids + [y_m_mid]
                # Evaluate R at center using iv
                y_c_iv = [iv.mpf([v, v]) for v in y_c_all]
                num_c = sum(mu_iv[c + 1] * iv.sqrt(y_c_iv[c]) * (1 + y_c_iv[c]) for c in range(m))
                den_c = iv.mpf(1) + sum(y_c_iv[c] * y_c_iv[c] for c in range(m))
                R_c_iv = num_c / den_c

                # Interval enclosure of partials wrt independent coords y_i (i < m-1), where y_{m-1} = 1 - sum y_i
                num_box = sum(mu_iv[c + 1] * iv.sqrt(y_box[c]) * (1 + y_box[c]) for c in range(m))
                den_box = iv.mpf(1) + sum(y_box[c] * y_box[c] for c in range(m))
                R_box_iv = num_box / den_box
                # f'_c(y_c) = mu_{c+1} * (1/(2 sqrt(y_c)) + (3/2) sqrt(y_c))
                fp = [mu_iv[c + 1] * (iv.mpf("0.5") / iv.sqrt(y_box[c]) + iv.mpf("1.5") * iv.sqrt(y_box[c])) for c in range(m)]
                R_cent = R_c_iv
                for i in range(m - 1):
                    d_num = fp[i] - fp[m - 1]
                    d_den = 2 * (y_box[i] - y_box[m - 1])
                    dR_dyi = (d_num - R_box_iv * d_den) / den_box
                    half_w = iv.mpf([mp.mpf(0), 0.5 * (ys_hi[i] - ys_lo[i])])
                    # symmetric [-half_w, +half_w]
                    rad = 0.5 * (ys_hi[i] - ys_lo[i])
                    R_cent = R_cent + dR_dyi * iv.mpf([-rad, rad])
                if R_cent.b < R_ub:
                    R_ub = R_cent.b

    # Midpoint evaluation (projected onto simplex) for lower bound on max
    y_mids = [0.5 * (ys_lo[i] + ys_hi[i]) for i in range(m - 1)]
    s_ind = sum(y_mids)
    if s_ind > 1:
        y_mids = [v / s_ind for v in y_mids]
        s_ind = sum(y_mids)
    y_mids.append(max(mp.mpf(0), mp.mpf(1) - s_ind))
    num_mid = sum(mu_iv[c + 1] * iv.sqrt(iv.mpf(y_mids[c])) * (1 + iv.mpf(y_mids[c])) for c in range(m))
    den_mid = iv.mpf(1) + sum(iv.mpf(y_mids[c]) ** 2 for c in range(m))
    R_mid_lb = (num_mid / den_mid).a
    return True, R_ub, R_mid_lb


def certify_M_Lambda_bb(mu_fracs, target_gap=mp.mpf("1e-4"), max_nodes=30000):
    t0 = time.time()
    mu_iv = [_frac_iv(fr) for fr in mu_fracs]
    m = len(mu_fracs) - 1
    dim = m - 1  # number of independent coordinates

    root = tuple(iv.mpf([0, 1]) for _ in range(dim))
    valid, ub, lb = box_R_upper_bound(root, mu_iv)
    assert valid
    best_lb = lb
    # Max-heap via negative ub
    heap = [(-float(ub), ub, root)]
    nodes = 1

    while heap and nodes < max_nodes:
        _, top_ub, box = heap[0]
        if top_ub - best_lb <= target_gap:
            break
        heapq.heappop(heap)
        if top_ub <= best_lb:
            continue
        # Bisect widest coordinate
        widths = [box[i].b - box[i].a for i in range(dim)]
        split_i = max(range(dim), key=lambda i: widths[i])
        mid = 0.5 * (box[split_i].a + box[split_i].b)
        left_box = tuple(iv.mpf([box[i].a, mid]) if i == split_i else box[i] for i in range(dim))
        right_box = tuple(iv.mpf([mid, box[i].b]) if i == split_i else box[i] for i in range(dim))
        for child in (left_box, right_box):
            nodes += 1
            v, c_ub, c_lb = box_R_upper_bound(child, mu_iv)
            if not v:
                continue
            if c_lb > best_lb:
                best_lb = c_lb
            if c_ub > best_lb:
                heapq.heappush(heap, (-float(c_ub), c_ub, child))

    global_ub = max((item[1] for item in heap), default=best_lb)
    dt = time.time() - t0
    return best_lb, global_ub, nodes, dt


# ---------------------------------------------------------------------------
# S3 & S4: Basin Table, ODE Verification, and B&B Certificates
# ---------------------------------------------------------------------------
POOLS = [
    ("K3_witness", [Fr(1, 2), Fr(3, 10), Fr(1, 5)], 0.01399),
    ("K4_wide", [Fr(1, 2), Fr(1, 5), Fr(3, 20), Fr(3, 20)], 0.01917),
    ("K4_sym", [Fr(2, 5), Fr(1, 5), Fr(1, 5), Fr(1, 5)], 0.00390),
    ("K5_wide", [Fr(2, 5), Fr(4, 25), Fr(3, 20), Fr(3, 20), Fr(7, 50)], 0.00749),
    ("K5_sym", [Fr(19, 50)] + [Fr(31, 200)] * 4, 0.00497),
]


def ystar_num(mu):
    m = len(mu) - 1
    ma, mb = mu[0], mu[1:]
    y = [1.0 / m] * m
    for _ in range(400):
        w = [ma * y[b] - mb[b] * math.sqrt(y[b]) for b in range(m)]
        lam = sum(y[b] * w[b] for b in range(m))
        # Multiplicative / damped update toward w_b = lam
        F = [w[b] - lam for b in range(m)]
        if max(abs(v) for v in F) < 1e-14:
            break
        # Fixed point iteration using explicit 1D Newton on each coordinate
        y_new = []
        for b in range(m):
            # Solve ma*y_b - mb_b*sqrt(y_b) = lam => sqrt(y_b) = (mb_b + sqrt(mb_b^2 + 4*ma*lam))/(2*ma)
            disc = mb[b] ** 2 + 4.0 * ma * lam
            if disc <= 0:
                y_new.append(y[b] * 0.5)
            else:
                sy = (mb[b] + math.sqrt(disc)) / (2.0 * ma)
                y_new.append(max(1e-15, sy * sy))
        s = sum(y_new)
        y = [0.5 * y[b] + 0.5 * (y_new[b] / s) for b in range(m)]
    return y


def chart_ode_rhs(eps, y, mu, kap=2.0 / 3.0):
    m = len(y)
    u = [math.sqrt(1.0 - eps * v) for v in y]
    U = [math.sqrt(y[b]) / u[b] for b in range(m)]
    T = sum(mu[b + 1] * U[b] for b in range(m))
    hatb = [kap * (mu[b + 1] / (math.sqrt(y[b]) * u[b]) - mu[0] * math.sqrt(1.0 - eps) - eps * T) for b in range(m)]
    hata = kap * (mu[0] / math.sqrt(1.0 - eps) - T)
    sa = (1.0 - eps) ** 2 * hata + eps * sum(y[b] ** 2 * hatb[b] for b in range(m))
    g = kap * g_star_val(y, eps, mu)
    deps_dt = -(eps ** 1.5) * g
    dy_dt = [math.sqrt(eps) * y[b] * (y[b] * hatb[b] - sa + g) for b in range(m)]
    return deps_dt, dy_dt


def run_s3_s4():
    banner("S3 & S4: Tight Open-Cap Basin Table, B&B Certificates & ODE Tests")

    M_SQRT_105 = math.sqrt(1.05)
    bb_targets = {
        "K3_witness": mp.mpf("1e-6"),
        "K4_wide": mp.mpf("1e-4"),
        "K4_sym": mp.mpf("1e-4"),
    }

    print(f"{'Pool':<12} {'eps1_old':>10} {'eps_crit_a':>12} {'M_Lam_UB':>12} "
          f"{'eps_crit_C':>12} {'vol_gain_a':>12} {'B&B gap':>11} {'time':>7}")
    print("-" * 96)

    cert_results = {}
    for name, mu_fr, eps1_old in POOLS:
        K = len(mu_fr)
        mu_flt = [float(x) for x in mu_fr]
        l2_rem = math.sqrt(sum(x * x for x in mu_flt[1:]))
        M_a = M_SQRT_105 * l2_rem
        eps_crit_a = (mu_flt[0] - M_a) / (mu_flt[0] - 0.5 * M_a)
        vol_gain_a = (eps_crit_a / eps1_old) ** (K - 1)

        if name in bb_targets:
            lb, ub, nodes, dt = certify_M_Lambda_bb(mu_fr, target_gap=bb_targets[name])
            gap = ub - lb
            assert gap <= bb_targets[name] * mp.mpf("1.05"), f"{name} B&B gap {gap} too big"
            mu0_mp = mp.mpf(mu_fr[0].numerator) / mu_fr[0].denominator
            assert ub < mu0_mp, f"{name} failed (H_Lambda) certification!"
            eps_crit_c = float((mu0_mp - ub) / (mu0_mp - 0.5 * ub))
            cert_results[name] = (float(lb), float(ub), eps_crit_c, nodes, dt)
            print(f"{name:<12} {eps1_old:10.5f} {eps_crit_a:12.6f} {float(ub):12.6f} "
                  f"{eps_crit_c:12.6f} {vol_gain_a:12.1f}x {float(gap):11.2e} {dt:6.2f}s")
        else:
            print(f"{name:<12} {eps1_old:10.5f} {eps_crit_a:12.6f} {'--':>12} "
                  f"{'--':>12} {vol_gain_a:12.1f}x {'--':>11} {'--':>7}")

    # ODE sanity check starting at eps_0 = 0.98 * eps_crit_a on each pool
    print("\nODE trajectory checks starting at eps_0 = 0.98 * eps_crit^(a):")
    for name, mu_fr, _ in POOLS:
        mu_flt = [float(x) for x in mu_fr]
        K = len(mu_flt)
        l2_rem = math.sqrt(sum(x * x for x in mu_flt[1:]))
        M_a = M_SQRT_105 * l2_rem
        eps_crit_a = (mu_flt[0] - M_a) / (mu_flt[0] - 0.5 * M_a)
        eps = 0.98 * eps_crit_a
        # Non-uniform interior y_0
        raw_y = [1.0 / (b + 1.5) for b in range(K - 1)]
        sy = sum(raw_y)
        y = [v / sy for v in raw_y]

        kap = 2.0 / 3.0
        dt = 0.25
        eps_prev = eps
        T_end = 1500.0 if name in ("K3_witness", "K4_wide") else 6000.0
        nsteps = int(T_end / dt)
        for _ in range(nsteps):
            k1_e, k1_y = chart_ode_rhs(eps, y, mu_flt, kap)
            e2 = max(1e-15, eps + 0.5 * dt * k1_e)
            y2 = [max(1e-15, y[i] + 0.5 * dt * k1_y[i]) for i in range(K - 1)]
            s2 = sum(y2); y2 = [v / s2 for v in y2]
            k2_e, k2_y = chart_ode_rhs(e2, y2, mu_flt, kap)

            e3 = max(1e-15, eps + 0.5 * dt * k2_e)
            y3 = [max(1e-15, y[i] + 0.5 * dt * k2_y[i]) for i in range(K - 1)]
            s3 = sum(y3); y3 = [v / s3 for v in y3]
            k3_e, k3_y = chart_ode_rhs(e3, y3, mu_flt, kap)

            e4 = max(1e-15, eps + dt * k3_e)
            y4 = [max(1e-15, y[i] + dt * k3_y[i]) for i in range(K - 1)]
            s4 = sum(y4); y4 = [v / s4 for v in y4]
            k4_e, k4_y = chart_ode_rhs(e4, y4, mu_flt, kap)

            eps = eps + (dt / 6.0) * (k1_e + 2 * k2_e + 2 * k3_e + k4_e)
            y = [y[i] + (dt / 6.0) * (k1_y[i] + 2 * k2_y[i] + 2 * k3_y[i] + k4_y[i]) for i in range(K - 1)]
            sy = sum(y); y = [v / sy for v in y]
            assert eps < eps_prev, f"{name}: eps increased ({eps} >= {eps_prev})!"
            eps_prev = eps

        yst = ystar_num(mu_flt)
        Lam_st = kap * (mu_flt[0] * (1.0 + sum(v * v for v in yst)) -
                        sum(mu_flt[b + 1] * math.sqrt(yst[b]) * (1.0 + yst[b]) for b in range(K - 1)))
        rate_th = 4.0 / (Lam_st ** 2)
        rate_emp = eps * (T_end ** 2)
        ratio = rate_emp / rate_th
        print(f"  {name:<12}: eps_0={0.98*eps_crit_a:.4f} -> eps({T_end:.0f})={eps:.3e} (strictly monotone), "
              f"t^2*eps={rate_emp:.4f} vs 4/Lam^2={rate_th:.4f} (ratio={ratio:.4f})")
        assert eps < 1e-4 and abs(ratio - 1.0) < 0.08


# ---------------------------------------------------------------------------
# S5: [C] Interval Certificate for K=3 Counterexample (review-r21 Sec 5 #4)
# ---------------------------------------------------------------------------
def run_s5():
    banner("S5: [C] Certificate for K=3 Counterexample mu=(426/1000, 374/1000, 200/1000)")
    mu_fr = [Fr(426, 1000), Fr(374, 1000), Fr(200, 1000)]
    mu_iv = [_frac_iv(x) for x in mu_fr]

    # Exact check of (H): mu_0^2 > mu_1^2 + mu_2^2
    h_lhs = mu_fr[0] ** 2
    h_rhs = mu_fr[1] ** 2 + mu_fr[2] ** 2
    h_margin = h_lhs - h_rhs
    assert h_margin > 0
    print(f"  (H) exact rational check: mu_0^2 = {h_lhs} ({float(h_lhs):.6f}) > "
          f"mu_1^2 + mu_2^2 = {h_rhs} ({float(h_rhs):.6f}), margin = {h_margin} ({float(h_margin):.6f}) [PASS]")

    # Certify Lambda < 0 on box y_1 in [7033/10000 - 1e-5, 7033/10000 + 1e-5]
    kap = _frac_iv(Fr(2, 3))
    y_center = Fr(7033, 10000)
    rad = Fr(1, 100000)
    y1_box = iv.mpf([mp.mpf((y_center - rad).numerator) / (y_center - rad).denominator,
                     mp.mpf((y_center + rad).numerator) / (y_center + rad).denominator])
    y2_box = iv.mpf(1) - y1_box
    S2_box = y1_box * y1_box + y2_box * y2_box
    Lam_box = kap * (
        mu_iv[0] * (1 + S2_box)
        - mu_iv[1] * iv.sqrt(y1_box) * (1 + y1_box)
        - mu_iv[2] * iv.sqrt(y2_box) * (1 + y2_box)
    )
    assert Lam_box.b < 0
    print(f"  Box y_1 in [0.70329, 0.70331]: Lambda(y) in [{float(Lam_box.a):.10e}, {float(Lam_box.b):.10e}] < 0 [C PASS]")

    # Also point-value enclosure at exact y = (7033/10000, 2967/10000)
    y1_pt = _frac_iv(y_center)
    y2_pt = iv.mpf(1) - y1_pt
    S2_pt = y1_pt * y1_pt + y2_pt * y2_pt
    Lam_pt = kap * (
        mu_iv[0] * (1 + S2_pt)
        - mu_iv[1] * iv.sqrt(y1_pt) * (1 + y1_pt)
        - mu_iv[2] * iv.sqrt(y2_pt) * (1 + y2_pt)
    )
    assert Lam_pt.b < 0
    print(f"  Point y_1 = 7033/10000: Lambda(y) in [{float(Lam_pt.a):.12e}, {float(Lam_pt.b):.12e}] < 0 [C PASS]")


if __name__ == "__main__":
    run_s1()
    run_s2()
    run_s3_s4()
    run_s5()
    print("\nALL R29 CHECKS PASSED (exit 0).")
